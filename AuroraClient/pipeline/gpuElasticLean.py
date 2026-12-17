"""
Memory-lean pieces of GPU elastic registration (FireANTs 1.5.0), used by gpuElastic.py.

Why this module exists
----------------------
On a 16 GB GPU, FireANTs SyN with its plain PyTorch code ("torch path", no fused
CUDA kernels) ran out of memory well before full resolution on a typical micro-CT
pair (320 x 293 x 661 = 62 M voxels). The benchmark of 2026-11-27
(~/Documents/fireants_fullres_bench_20261127/RESULTS.md) found two memory peaks:

  1. the optimization: the local cross-correlation (CC) keeps about 15 full-volume
     intermediates for the backward pass (box sums of I, J, I^2, J^2, IJ, variances,
     cross term, NCC map);
  2. the warp export: SyN's ``save_as_ants_transforms`` composes fwd o inverse(rev),
     and FireANTs computes inverse(rev) with a second, iterative optimization on the
     same grid while the two optimized warps, their gradients and their Adam moments
     are all still on the GPU.

This module removes both peaks without changing the mathematics:

  * ``SlabLocalNormalizedCrossCorrelationLoss``: FireANTs' CC (same formula, kernel,
    padding, smoothing constants, clamp and reduction; masked mode included),
    evaluated in slabs along the first spatial axis with a halo of
    (kernel_size - 1) // 2 rows, each slab under ``torch.utils.checkpoint``. Only
    slab-sized intermediates exist at any time; they are recomputed slab by slab in
    the backward pass.
  * ``LeanInverseConsistencyOperator`` + ``lean_compositive_warp_inverse``: the same
    inverse-consistency objective FireANTs' ``compositive_warp_inverse`` optimizes
    (two MSE terms of warp compositions), built slab by slab with checkpointing.
  * ``compose_syn_warp``: SyN's ``get_warp_parameters`` (fwd o inverse(rev), both
    smoothed by smooth_warp_sigma) after releasing the finished optimization state
    and parking the forward warp in pinned host RAM. ``device="cpu"`` runs the same
    composition on the CPU (the exact fallback when even that does not fit).
  * ``fused_kernels_disabled``: switches every FireANTs use of the fused CUDA kernels
    to plain PyTorch for one run (interpolator, Adam update, FFT blur/downsampling),
    and back afterwards.

Equivalence (benchmark, float32 on the GPU unless noted)
  * Slab CC vs FireANTs CC, one evaluation: float64 loss/gradient identical to
    ~1e-16 (same math); float32 differences come from convolution summation order
    only (gradient rel. 2.6e-4 of its maximum, the same for every slab size).
  * Lean vs FireANTs warp composition on the same optimized warps: max 0.003 voxel.
  * End to end (slab CC vs FireANTs CC, 0.80 grid): equal level losses (<= 7e-7) and
    full-resolution NCC (0.7947 vs 0.7946); the warps are NOT bit-identical (mean
    0.0004, max 1.7 voxel at a few structure edges) because ~220 non-convex Adam
    iterations amplify last-bit differences. The same code path repeated is
    deterministic to 0.013 voxel. gpuElastic therefore always uses the slab CC on
    the torch path, so every subject of a batch runs one code path.

Crash-safe protocol: nothing here writes project data. Warps are written by
gpuElastic into its temp run folder; the view copies them into the subject inside
its own SubjectTransaction.
"""

from __future__ import annotations

import contextlib
import gc
import math
import sys
from typing import Optional

# FireANTs 1.5.0 imports POSIX-only fcntl; make it importable on Windows (fireantsCompat.py).
from .fireantsCompat import install_fireants_windows_shim

install_fireants_windows_shim()

# Slab size (voxels per slab, core rows only). 4 M voxels keeps one slab's CC
# intermediates around 0.3 GB in float32 and costs ~1 extra forward pass of compute.
DEFAULT_SLAB_VOXELS = 4_000_000


# ---------------------------------------------------------------------------
# Fused-kernel switch (one run)
# ---------------------------------------------------------------------------

def fused_kernels_active() -> bool:
    """True when FireANTs in this process is currently routed to the fused kernels."""
    try:
        from fireants.interpolator import fireants_interpolator
        return bool(fireants_interpolator.use_ffo)
    except Exception:  # noqa: BLE001 - FireANTs missing: nothing is fused
        return False


# ---------------------------------------------------------------------------
# Fused LNCC gradient scale (FireANTs PR #117, not merged as of 2026-12-01)
# ---------------------------------------------------------------------------
# FireANTs' fused LNCC (fusedcc.FusedNCC3d / FusedNCC3dGaussian) returns the right loss
# value but its backward returns the gradient of that value times numel / k^3 (rectangular
# window, reduction "mean"; the forward's window sums carry k^3 and the mean's 1/numel is
# commented out) or times 1 / k^3 (Gaussian window). With FireANTs' Adam (eps 1e-8) the scale
# is not neutral: the true per-voxel gradient of a mean over millions of voxels sits near eps,
# so the fused path took larger, noisier steps than the PyTorch CC (rougher warps).
# PR #117 (rohitrango/FireANTs, V. Boussot) scales grad_output once at the top of each
# backward by k^dims and, for a mean, by 1 / numel. Aurora applies the same rescaling by
# wrapping the two 3-D backwards (no rebuild of fireants_fused_ops). The patch checks the
# installed source first and does nothing when upstream already scales grad_output.

_FUSED_GRAD_ORIGINAL = {}   # fusedcc Function class -> its original backward


def _fused_grad_fix_status():
    """(needed, reason): whether the installed FireANTs still has the unscaled fused backward."""
    try:
        import inspect

        from fireants.losses import fusedcc
    except Exception as exc:  # noqa: BLE001 - fused ops not installed
        return False, f"fused LNCC not importable ({exc})"
    try:
        src3 = inspect.getsource(fusedcc.FusedNCC3d.backward)
    except Exception:  # noqa: BLE001
        src3 = ""
    if "grad_output = grad_output * kernel_size**3" in src3 or "grad_output * kernel_size ** 3" in src3:
        return False, "upstream FireANTs already scales the fused LNCC gradient (PR #117 merged)"
    return True, "fused LNCC gradient rescaled as in FireANTs PR #117"


@contextlib.contextmanager
def fused_cc_gradient_fix():
    """
    Within the block, FusedNCC3d / FusedNCC3dGaussian return the gradient of the loss they
    return (PR #117 scaling: x k^3, and / numel for a rectangular-window mean). Scoped to the
    fused GPU elastic run, so GPU Rigid and anything else keep FireANTs' own behaviour.
    Yields {"applied": bool, "reason": str} for the provenance. Does nothing when upstream
    already has the fix or the fused ops are not installed.
    """
    needed, reason = _fused_grad_fix_status()
    if not needed:
        yield {"applied": False, "reason": reason}
        return
    from fireants.losses import fusedcc

    mean_enum = fusedcc.ffo.Reduction.MEAN

    def wrap(fn, gaussian):
        orig = fn.backward

        def backward(ctx, grad_output):
            input_img = ctx.saved_tensors[1]
            k3 = float(ctx.kernel_size) ** 3
            if gaussian:
                scale = k3   # the Gaussian backward already divides a mean by numel
            else:
                scale = k3 / (float(input_img.numel()) if ctx.reduction == mean_enum else 1.0)
            return orig(ctx, grad_output * scale)

        _FUSED_GRAD_ORIGINAL[fn] = orig
        fn.backward = staticmethod(backward)

    nested = bool(_FUSED_GRAD_ORIGINAL)   # already inside the fix (e.g. a double pass): keep it
    if not nested:
        wrap(fusedcc.FusedNCC3d, gaussian=False)
        wrap(fusedcc.FusedNCC3dGaussian, gaussian=True)
    try:
        yield {"applied": True, "reason": reason, "upstream": "rohitrango/FireANTs PR #117"}
    finally:
        if not nested:
            for fn, orig in list(_FUSED_GRAD_ORIGINAL.items()):
                fn.backward = staticmethod(orig)
            _FUSED_GRAD_ORIGINAL.clear()


def patch_fused_cc_gradient_scale():
    """Bench helper (fused_smooth2 scripts): apply the fix for the rest of the process."""
    cm = fused_cc_gradient_fix()
    status = cm.__enter__()
    return status


# ---------------------------------------------------------------------------
# RAM swap, level 1: Adam moments in pinned host RAM (2026-12-01)
# ---------------------------------------------------------------------------
# FireANTs' SyN keeps, per warp (forward and reverse), the Adam moments exp_avg and
# exp_avg_sq on the GPU for the whole run: 24 B/voxel per warp, 48 B/voxel for SyN, about a
# third of the optimization's peak. They are only read inside the optimizer step. At the
# pyramid levels whose grid is at least ``swap_min_voxels`` (normally only the finest, sized by
# the planner), SwapWarpAdam keeps them in *pinned* host RAM and streams them through the GPU
# slab by slab inside the step (slab i+1 copied in on a side CUDA stream while slab i is
# updated; results copied back asynchronously). Each slab runs FireANTs' own elementwise
# update, so every voxel sees the same float operations as the whole-volume step: the
# optimizer state and the warp are bit-identical to the in-VRAM run (unit check, bench
# ~/Documents/fireants_fullres_bench_20261127/ram_swap/pinned_adam.py). The gradient norm,
# compositive update and warp smoothing stay unchanged on the GPU. Measured at 62 M voxels
# (skulls, level 3): peak optimization VRAM fused 8.79 -> 6.02 GB, lean 10.17 -> 7.40 GB;
# optimization time +16-75 % (FireANTs' own offload=True: 3.4x slower, pageable copies).

RAM_SWAP_SLAB_BYTES = 256 * 1024 ** 2   # per moment tensor per slab (level 1, as measured)
# Level 2: smaller slabs. The slab buffers (moments in flight, next slab prefetched, the
# non-fused Adam update's temporaries) scale with the slab: at 256 MB they were ~45 B/voxel
# of a 32 M-voxel step (lean, allocator snapshot 2026-12-01).
RAM_SWAP_SLAB_BYTES_LEVEL2 = 64 * 1024 ** 2

# ---------------------------------------------------------------------------
# RAM swap, level 2: GPU memory of the step and the backward pass (2026-12-01)
# ---------------------------------------------------------------------------
# Measured peak at the finest level after level 1 (fused, 31.7 M voxels, allocator snapshot,
# bench ram_swap/peak_snapshot_probe.py): 104 B/voxel in the optimizer step's warp smoothing,
# 92 in the backward gradient smoothing, 90 in the CC forward. Level 2 removes, with the same
# float operations (unit checks in the bench, slab_smoothing_check.py: bitwise equal):
#   - FireANTs' separable smoothing (permute + copy, three full-size 1-D conv passes, copy
#     back: two to three full warp-sized buffers) -> slab_separable_smoothing_: each 1-D pass
#     only mixes voxels along its own axis, so it runs slab by slab along another axis and is
#     written back in place (slab-sized buffers), in the optimizer step and the gradient hook;
#   - each warp's gradient is freed right after its own step instead of at the next
#     iteration's zero_grad (FireANTs' zero_grad sets it to None anyway);
#   - SyN.optimize (_syn_optimize_low_memory): the warped images are released after the
#     backward pass, and at scale 1 the fixed image is used directly instead of its
#     same-size trilinear "downsampled" copy (bitwise the same tensor, checked).

SMOOTHING_SLAB_BYTES = 64 * 1024 ** 2


def slab_separable_smoothing_(w, kernels, slab_bytes=SMOOTHING_SLAB_BYTES):
    """
    In place: FireANTs' separable_filtering of a warp-layout tensor w [B, H, W, D, C] (or
    [B, H, W, C] in 2-D), the same 1-D depthwise convolutions in the same order (H, W, D), each
    computed slab by slab along another axis and copied back. Bitwise equal to
    separable_filtering(w.permute(vtoimg).contiguous(), kernels).permute(imgtov) (bench check).
    Returns w.
    """
    import torch.nn.functional as F

    dims = w.dim() - 2
    C = w.shape[-1]
    conv = F.conv3d if dims == 3 else F.conv2d
    to_img = (0, dims + 1) + tuple(range(1, dims + 1))
    to_vec = (0,) + tuple(range(2, dims + 2)) + (1,)
    for d in range(dims):
        k = kernels[d].to(w)
        if k.numel() == 1 and k[0] == 1:
            continue
        e = 1 if d != 0 else 2          # slab axis of w (a spatial axis other than d)
        shape = [1] * (dims + 2)
        shape[d + 2] = -1
        weight = k.reshape(shape).repeat([C, 1] + [1] * dims)
        n_e = w.shape[e]
        per = w.numel() // n_e * w.element_size()
        step = max(1, int(slab_bytes // max(1, per)))
        for s0 in range(0, n_e, step):
            sl = w.narrow(e, s0, min(step, n_e - s0))
            y = conv(sl.permute(*to_img).contiguous(), weight, groups=C, padding="same")
            sl.copy_(y.permute(*to_vec))
            del y
    return w


def _grad_smoothing_hook_in_place(grad, gaussians):
    """FireANTs' utils.grad_smoothing_hook, in place in slabs (same result, slab_separable_smoothing_)."""
    return slab_separable_smoothing_(grad, gaussians)


def _syn_optimize_low_memory(self):
    """
    FireANTs 1.5.0 SyNRegistration.optimize (registration/syn.py), unchanged except the two
    memory changes marked "Aurora level 2" (same values). Installed by ram_swap_optimizer for
    swap level >= 2 only.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F
    from fireants.interpolator import fireants_interpolator
    from fireants.losses.cc import gaussian_1d, separable_filtering
    from fireants.utils.globals import MIN_IMG_SIZE

    fixed_arrays = self.fixed_images()
    moving_arrays = self.moving_images()
    fixed_t2p = self.fixed_images.get_torch2phy().to(self.dtype)
    moving_p2t = self.moving_images.get_phy2torch().to(self.dtype)
    fixed_size = fixed_arrays.shape[2:]
    init_grid = torch.eye(self.dims, self.dims + 1).to(self.fixed_images.device, self.dtype).unsqueeze(0).repeat(
        self.fixed_images.size(), 1, 1)
    affine_map_init = (torch.matmul(moving_p2t, torch.matmul(self.affine, fixed_t2p))[:, :-1]).contiguous().to(
        self.dtype)
    if self.smooth_warp_sigma > 0:
        warp_gaussian = [gaussian_1d(s, truncated=2) for s in
                         (torch.zeros(self.dims, device=fixed_arrays.device, dtype=self.dtype) + self.smooth_warp_sigma)]
    for scale, iters in zip(self.scales, self.iterations):
        self.convergence_monitor.reset()
        if hasattr(self.loss_fn, 'set_current_scale_and_iterations'):
            self.loss_fn.set_current_scale_and_iterations(scale, iters)
        size_down = [max(int(s / scale), MIN_IMG_SIZE) for s in fixed_size]
        if self.blur and scale > 1:
            sigmas = 0.5 * torch.tensor([sz / szdown for sz, szdown in zip(fixed_size, size_down)],
                                        device=fixed_arrays.device, dtype=fixed_arrays.dtype)
            gaussians = [gaussian_1d(s, truncated=2) for s in sigmas]
            fixed_image_down = self._downsample_image_and_mask(
                fixed_arrays, size=size_down, mode=self.fixed_images.interpolate_mode, gaussians=gaussians,
                align_corners=True)
            moving_image_blur = self._smooth_image_not_mask(moving_arrays, gaussians)
        elif list(size_down) == list(fixed_size):
            # Aurora level 2: a same-size trilinear interpolation (align_corners) is an exact copy.
            fixed_image_down = fixed_arrays
            moving_image_blur = moving_arrays
        else:
            fixed_image_down = F.interpolate(fixed_arrays, size=size_down, mode=self.fixed_images.interpolate_mode,
                                             align_corners=True)
            moving_image_blur = moving_arrays
        self.fwd_warp.set_size(size_down)
        self.rev_warp.set_size(size_down)
        scale_factor = 1 if self.reduction == 'mean' else np.prod(fixed_image_down.shape)
        for i in range(iters):
            self.fwd_warp.set_zero_grad()
            self.rev_warp.set_zero_grad()
            fwd_warp_field = self.fwd_warp.get_warp()
            rev_warp_field = self.rev_warp.get_warp()
            if self.smooth_warp_sigma > 0:
                fwd_warp_field = separable_filtering(fwd_warp_field.permute(*self.fwd_warp.permute_vtoimg),
                                                     warp_gaussian).permute(*self.fwd_warp.permute_imgtov)
                rev_warp_field = separable_filtering(rev_warp_field.permute(*self.rev_warp.permute_vtoimg),
                                                     warp_gaussian).permute(*self.rev_warp.permute_imgtov)
            moved_image_warp = fireants_interpolator(moving_image_blur, affine=affine_map_init,
                                                     grid=fwd_warp_field.contiguous(), mode='bilinear',
                                                     align_corners=True, is_displacement=True)
            fixed_image_warp = fireants_interpolator(fixed_image_down, affine=None, grid=rev_warp_field.contiguous(),
                                                     mode='bilinear', align_corners=True, is_displacement=True)
            loss = self.loss_fn(moved_image_warp, fixed_image_warp)
            if self.warp_reg is not None:
                moved_coords = fwd_warp_field + F.affine_grid(affine_map_init, fixed_image_down.shape,
                                                              align_corners=True)
                fixed_coords = rev_warp_field + F.affine_grid(init_grid, fixed_image_down.shape, align_corners=True)
                loss = loss + self.warp_reg(moved_coords) + self.warp_reg(fixed_coords)
                del moved_coords, fixed_coords
            if self.displacement_reg is not None:
                loss = loss + self.displacement_reg(fwd_warp_field) + self.displacement_reg(rev_warp_field)
            loss.backward()
            # Aurora level 2: the warped images and smoothed fields are not needed by the steps.
            del moved_image_warp, fixed_image_warp, fwd_warp_field, rev_warp_field
            loss = loss.detach()
            self.fwd_warp.step(loss)
            self.rev_warp.step(loss)
            if self.convergence_monitor.converged(loss.item()):
                break
        del fixed_image_down, moving_image_blur


def _swap_warp_adam_class():
    """SwapWarpAdam, built lazily (FireANTs is imported only inside the GPU engine)."""
    import torch
    from fireants.registration.optimizers.adam import WarpAdam

    class SwapWarpAdam(WarpAdam):
        def __init__(self, warp, lr, swap_min_voxels=0, level=1, **kw):
            kw.pop("offload", None)
            # Level 2: the update's smoothing in place in slabs, the gradient freed after this
            # warp's step (FireANTs frees it at the next iteration's zero_grad), the composer's
            # identity grid built inside the step instead of kept (lean tier: 12 B/voxel per
            # warp; F.affine_grid of the same inputs, the same tensor), and smaller moment slabs.
            # Set before WarpAdam.__init__, which calls initialize_grid.
            # On a CPU tensor (the warp export's CPU fallback, gpuElastic._export_syn_warp, which
            # builds its inverse optimizer inside the same swap context) this is FireANTs'
            # WarpAdam unchanged: no swap, no CUDA stream, no level-2 changes (fix 2026-12-01:
            # creating the CUDA stream for a CPU warp crashed the fallback).
            self.on_gpu = warp.device.type == "cuda"
            self.level = int(level) if self.on_gpu else 0
            self.slab_bytes = RAM_SWAP_SLAB_BYTES if self.level < 2 else RAM_SWAP_SLAB_BYTES_LEVEL2
            super().__init__(warp, lr, offload=False, **kw)
            self.swap_min_voxels = int(swap_min_voxels)
            self.swapped = False
            self.copy_stream = torch.cuda.Stream(device=self.device) if self.on_gpu else None
            self._maybe_swap()

        def _maybe_swap(self):
            want = self.on_gpu and self.warp[0, ..., 0].numel() >= self.swap_min_voxels
            if want and not self.swapped:
                self.exp_avg = self.exp_avg.to("cpu").pin_memory()
                self.exp_avg_sq = self.exp_avg_sq.to("cpu").pin_memory()
                self.swapped = True
                torch.cuda.empty_cache()
            elif not want and self.swapped:
                self.exp_avg = self.exp_avg.to(self.device)
                self.exp_avg_sq = self.exp_avg_sq.to(self.device)
                self.swapped = False

        def initialize_grid(self, size, grid_copy=None):
            self._grid_size = list(size)
            if self.level >= 2 and grid_copy is None and not self.multiply_jacobian_flag():
                self.grid = None   # built in step() when the (non-fused) composer needs it
            else:
                super().initialize_grid(size, grid_copy=grid_copy)

        def multiply_jacobian_flag(self):
            return bool(getattr(self, "multiply_jacobian", False))

        def _composer_grid(self):
            import torch.nn.functional as F
            from fireants.interpolator import fireants_interpolator
            if self.grid is not None or fireants_interpolator.use_ffo:
                return self.grid
            return F.affine_grid(self.affine_init, [self.batch_size, 1, *self._grid_size], align_corners=True).detach()

        def set_data_and_size(self, warp, size, grid_copy=None):
            # Moments are interpolated to the new level on the GPU (the previous, coarser level
            # fitted), then swapped out again if the new level needs it.
            if self.swapped:
                self.exp_avg = self.exp_avg.to(self.device)
                self.exp_avg_sq = self.exp_avg_sq.to(self.device)
                self.swapped = False
            super().set_data_and_size(warp, size, grid_copy=grid_copy)
            self.exp_avg = self.exp_avg.contiguous()
            self.exp_avg_sq = self.exp_avg_sq.contiguous()
            self._maybe_swap()

        def _moments_and_adam(self, grad, bc1, bc2):
            if not self.swapped:
                self.exp_avg.mul_(self.beta1).add_(grad, alpha=1 - self.beta1)
                self.exp_avg_sq.mul_(self.beta2).addcmul_(grad, grad.conj(), value=1 - self.beta2)
                self.adam_update_kernel(grad, self.exp_avg, self.exp_avg_sq, bc1, bc2, self.eps)
                return
            H = grad.shape[1]
            per_row = grad[:, 0].numel() * grad.element_size()
            rows = max(1, int(self.slab_bytes // max(1, per_row)))
            main = torch.cuda.current_stream(self.device)
            cs = self.copy_stream
            slabs = [(h, min(H, h + rows)) for h in range(0, H, rows)]

            def load(h0, h1):
                with torch.cuda.stream(cs):
                    m = self.exp_avg[:, h0:h1].to(self.device, non_blocking=True)
                    v = self.exp_avg_sq[:, h0:h1].to(self.device, non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record(cs)
                return m, v, ev

            nxt = load(*slabs[0])
            for i, (h0, h1) in enumerate(slabs):
                m, v, ev = nxt
                if i + 1 < len(slabs):
                    nxt = load(*slabs[i + 1])
                main.wait_event(ev)
                g = grad[:, h0:h1]
                m.mul_(self.beta1).add_(g, alpha=1 - self.beta1)
                v.mul_(self.beta2).addcmul_(g, g.conj(), value=1 - self.beta2)
                self.adam_update_kernel(g, m, v, bc1, bc2, self.eps)
                done = torch.cuda.Event()
                done.record(main)
                with torch.cuda.stream(cs):
                    cs.wait_event(done)
                    self.exp_avg[:, h0:h1].copy_(m, non_blocking=True)
                    self.exp_avg_sq[:, h0:h1].copy_(v, non_blocking=True)
                    m.record_stream(cs)
                    v.record_stream(cs)
            main.wait_stream(cs)

        def step(self, loss=None):
            # FireANTs WarpAdam.step (optimizers/adam.py, FireANTs 1.5) with the moments update
            # routed through _moments_and_adam; the tail is unchanged.
            from fireants.interpolator import fireants_interpolator
            grad = self.warp.grad.data
            if self.multiply_jacobian:
                grad = self.augment_jacobian(grad)
            if self.weight_decay > 0:
                grad.add_(self.warp.data, alpha=self.weight_decay)
            self.step_t += 1
            bc1 = 1 - self.beta1 ** self.step_t
            bc2 = 1 - self.beta2 ** self.step_t
            self._moments_and_adam(grad, bc1, bc2)
            if self.freeform:
                grad.mul_(-self.lr)
                self.warp.data.add_(grad)
                if self.smoothing_gaussians is not None:
                    if self.level >= 2:
                        slab_separable_smoothing_(self.warp.data, self.smoothing_gaussians)
                    else:
                        self.warp.data = self.smoothing_wrapper(self.warp.data, self.smoothing_gaussians,
                                                                self.padding_smoothing)
            else:
                gradmax = self.eps + grad.norm(p=2, dim=-1, keepdim=True).flatten(1).max(1).values
                gradmax = gradmax.reshape(-1, *([1]) * (self.n_dims + 1))
                if not self.scaledown:
                    gradmax = torch.clamp(gradmax, min=1)
                grad.div_(gradmax).mul_(self.half_resolution)
                grad.mul_(-self.lr)
                grid = self._composer_grid()
                grad.add_(fireants_interpolator.warp_composer(self.warp.data, affine=self.affine_init, v=grad,
                                                               grid=grid, align_corners=True))
                del grid
                if self.smoothing_gaussians is not None:
                    if self.level >= 2:
                        slab_separable_smoothing_(grad, self.smoothing_gaussians)
                    else:
                        grad = self.smoothing_wrapper(grad, self.smoothing_gaussians, self.padding_smoothing)
                self.warp.data.copy_(grad)
            if self.level >= 2:
                del grad
                self.warp.grad = None

        def cleanup(self):
            super().cleanup()

    return SwapWarpAdam


@contextlib.contextmanager
def ram_swap_optimizer(level: int, swap_min_voxels: int):
    """
    Within the block, FireANTs' compositive warps (SyN / Greedy, deformation_type
    "compositive") build their optimizer as SwapWarpAdam (level >= 1), swapping the Adam
    moments to pinned RAM at pyramid levels of at least ``swap_min_voxels`` voxels.
    Level >= 2 also: in-place slab smoothing in the step and the gradient hook, gradients freed
    after each step, and SyN's optimize loop without its idle copies (_syn_optimize_low_memory)
    at every pyramid level (same values; cheap at coarse levels).
    level 0: no change. Yields {"level", "swap_min_voxels", "applied"}.
    """
    level = int(level)
    if level < 1:
        yield {"level": 0, "swap_min_voxels": None, "applied": False}
        return
    import fireants.registration.deformation.compositive as fcomp
    from fireants.registration.syn import SyNRegistration

    cls = _swap_warp_adam_class()
    original = fcomp.WarpAdam
    original_hook = fcomp.grad_smoothing_hook
    original_optimize = SyNRegistration.optimize
    fcomp.WarpAdam = lambda warp, lr, **kw: cls(warp, lr, swap_min_voxels=swap_min_voxels, level=level, **kw)
    if level >= 2:
        fcomp.grad_smoothing_hook = _grad_smoothing_hook_in_place
        SyNRegistration.optimize = _syn_optimize_low_memory
    try:
        yield {"level": level, "swap_min_voxels": int(swap_min_voxels), "applied": True}
    finally:
        fcomp.WarpAdam = original
        fcomp.grad_smoothing_hook = original_hook
        SyNRegistration.optimize = original_optimize


@contextlib.contextmanager
def gaussian_image_pyramid():
    """
    Build FireANTs' image pyramid with the Gaussian blur + interpolation path even when the
    fused kernels are active (the fused mode of Aurora, 2026-11-30).

    With fireants_fused_ops installed, FireANTs downsamples the images of the coarse levels
    by cropping their Fourier spectrum (utils.imageutils.downsample_fft), a sharp frequency
    cut that rings. In the ablation of 2026-11-30 (skulls 134/135 -> 100, level 3;
    ~/Documents/fireants_fullres_bench_20261127/fused_smooth) that was the main reason the
    fused path gave rougher deformations: SD log|J| 0.124 with it vs 0.088 without it at the
    pilot grid (0.154 vs 0.097 at full resolution), with equal or better Dice/NCC and the
    same speed. The fused CC, grid sampler and Adam update stay fused; only
    ``imageutils.ffo`` is hidden for the block, which makes ``downsample`` take its
    Gaussian path (sigma = 0.5 x the downsampling factor, as on the default path).
    """
    import logging

    try:
        from fireants.utils import imageutils as fa_imageutils
    except Exception:  # noqa: BLE001 - FireANTs missing: nothing to switch
        yield
        return
    logger = logging.getLogger("fireants.utils.imageutils")
    prev_level = logger.level
    logger.setLevel(logging.ERROR)   # "fused_ops not found, will default to standard downsampling"
    saved = fa_imageutils.ffo
    fa_imageutils.ffo = None
    try:
        yield
    finally:
        fa_imageutils.ffo = saved
        logger.setLevel(prev_level)


@contextlib.contextmanager
def fused_kernels_disabled(disable: bool = True):
    """
    Route FireANTs to plain PyTorch for the duration of the block.

    FireANTs 1.5.0 binds the fused kernels in three places when
    ``fireants_fused_ops`` imports (pipeline/fusedOpsCheck.py explains why the import
    alone matters): the interpolator dispatch (``fireants_interpolator.use_ffo``),
    the Adam update kernel bound at import (``optimizers.adam.adam_update_fused``,
    read when an optimizer is constructed) and the FFT blur / downsampling
    (``utils.imageutils.ffo``). All three are switched here and restored on exit,
    so a later run in the same engine process can use the kernels again.
    ``disable=False`` is a no-op (lets callers write one ``with`` statement).

    Not thread-safe across concurrent FireANTs runs in one process (the switch is
    module state); the elastic view runs subjects one at a time.
    """
    if not disable:
        yield
        return
    import logging

    # FireANTs warns "fireants_fused_ops is not found" on every downsampling while the
    # kernels are switched off; expected here, so silenced for the block.
    imageutils_logger = logging.getLogger("fireants.utils.imageutils")
    prev_level = imageutils_logger.level
    imageutils_logger.setLevel(logging.ERROR)
    saved = {}
    try:
        from fireants.interpolator import fireants_interpolator
        saved["use_ffo"] = fireants_interpolator._use_ffo
        fireants_interpolator._use_ffo = False   # setter prints; set the field directly
    except Exception:  # noqa: BLE001
        fireants_interpolator = None
    try:
        from fireants.registration.optimizers import adam as fa_adam
        saved["adam"] = fa_adam.adam_update_fused
        fa_adam.adam_update_fused = fa_adam.adam_update_fused_baseline
    except Exception:  # noqa: BLE001
        fa_adam = None
    try:
        from fireants.utils import imageutils as fa_imageutils
        saved["ffo"] = fa_imageutils.ffo
        fa_imageutils.ffo = None
    except Exception:  # noqa: BLE001
        fa_imageutils = None
    try:
        yield
    finally:
        if fireants_interpolator is not None and "use_ffo" in saved:
            fireants_interpolator._use_ffo = saved["use_ffo"]
        if fa_adam is not None and "adam" in saved:
            fa_adam.adam_update_fused = saved["adam"]
        if fa_imageutils is not None and "ffo" in saved:
            fa_imageutils.ffo = saved["ffo"]
        imageutils_logger.setLevel(prev_level)


# ---------------------------------------------------------------------------
# Slab-checkpointed local normalized cross-correlation
# ---------------------------------------------------------------------------

def _slab_bounds(n_rows: int, rows: int, halo: int):
    """(core start, core end, slab start, slab end) along the slab axis."""
    for z0 in range(0, n_rows, rows):
        z1 = min(n_rows, z0 + rows)
        yield z0, z1, max(0, z0 - halo), min(n_rows, z1 + halo)


def make_slab_cc_loss(kernel_size: int = 5, masked: bool = False, slab_voxels: int = DEFAULT_SLAB_VOXELS,
                      smooth_nr: float = 1e-5):
    """
    ``SlabLocalNormalizedCrossCorrelationLoss`` with FireANTs' defaults (rectangular, mean).
    ``smooth_nr``: the numerator stabilizer (FireANTs default 1e-5); the elastic engine passes
    gpuElastic.CC_SMOOTH_NR = 0 since 2026-12-03 so flat windows are not rewarded.
    """
    return SlabLocalNormalizedCrossCorrelationLoss(
        3, kernel_size=int(kernel_size), kernel_type="rectangular", reduction="mean",
        masked=bool(masked), slab_voxels=slab_voxels, smooth_nr=float(smooth_nr),
    )


def _build_slab_cc_class():
    """Define the class lazily so importing this module does not import FireANTs."""
    import torch
    from torch.utils.checkpoint import checkpoint

    from fireants.losses.cc import LocalNormalizedCrossCorrelationLoss, separable_filtering
    from fireants.losses.maskedutils import get_tensors_and_mask

    class _Slab(LocalNormalizedCrossCorrelationLoss):
        """
        FireANTs ``LocalNormalizedCrossCorrelationLoss`` evaluated in checkpointed slabs.

        Subclass, so kernel handling, per-level kernel sizes and the scale hooks
        FireANTs calls (set_scales / set_iterations / set_current_scale_and_iterations)
        are inherited unchanged. Masked mode follows fireants.losses.maskedutils:
        last channel = mask, mask = product of both masks ("mult"), loss =
        sum(-ncc * mask) / (sum(mask) + 1e-8) per batch item, then the batch mean.
        """

        def __init__(self, *args, slab_voxels: int = DEFAULT_SLAB_VOXELS, **kwargs):
            kwargs.pop("checkpointing", None)
            super().__init__(*args, checkpointing=False, **kwargs)
            self.slab_voxels = int(slab_voxels)

        # One slab: NCC map (clamped) of the core rows, same formula as the parent.
        def _slab_ncc(self, p, t, lo_crop, hi_crop):
            kernel = self.kernel.to(p)
            kernel_vol = self.kernel_vol.to(p)
            kernels = [kernel] * self.ndim
            sep = self.use_separable_override

            def box(x):
                return separable_filtering(x, kernels=kernels, use_separable_override=sep)

            t_sum, p_sum = box(t), box(p)
            t2_sum, p2_sum, tp_sum = box(t * t), box(p * p), box(t * p)
            cross = tp_sum - p_sum * t_sum / kernel_vol
            dr = torch.as_tensor(self.smooth_dr, dtype=t.dtype, device=t.device)
            t_var = torch.max(t2_sum - t_sum * t_sum / kernel_vol, dr)
            p_var = torch.max(p2_sum - p_sum * p_sum / kernel_vol, dr)
            if self.unsigned:
                ncc = (cross * cross + self.smooth_nr) / (t_var * p_var + self.smooth_dr)
            else:
                ncc = (cross + self.smooth_nr) / (torch.sqrt(t_var) * torch.sqrt(p_var) + self.smooth_dr)
            ncc = ncc.clamp(min=-1, max=1)
            return ncc[:, :, lo_crop:ncc.shape[2] - hi_crop]

        def _slab_sum(self, p, t, lo_crop, hi_crop):
            return self._slab_ncc(p, t, lo_crop, hi_crop).sum()

        def _slab_masked_sums(self, p, t, m_core, lo_crop, hi_crop):
            # per batch item: sum(-ncc * mask) over the core rows (mask broadcast over channels)
            ncc = self._slab_ncc(p, t, lo_crop, hi_crop)
            return (ncc.neg() * m_core).flatten(1).sum(dim=1)

        def _rows_per_slab(self, x):
            per_row = max(1, math.prod(x.shape[3:]) * x.shape[0] * x.shape[1])
            return max(1, min(x.shape[2], self.slab_voxels // per_row))

        def forward(self, pred, target):
            if not self.masked:
                return self.forward_util(pred, target)
            pred_i, target_i, mask = get_tensors_and_mask(pred, target, self.mask_mode)
            if self.masked_reduction not in ("mean", "sum"):
                raise ValueError(f"Unsupported reduction: {self.masked_reduction}")
            n_rows, halo = pred_i.shape[2], (self.kernel_size - 1) // 2
            rows = self._rows_per_slab(pred_i)
            need_grad = torch.is_grad_enabled() and (pred.requires_grad or target.requires_grad)
            loss_sum = pred_i.new_zeros(pred_i.shape[0])
            for z0, z1, a, b in _slab_bounds(n_rows, rows, halo):
                args = (pred_i[:, :, a:b], target_i[:, :, a:b], mask[:, :, z0:z1], z0 - a, b - z1)
                part = (checkpoint(self._slab_masked_sums, *args, use_reentrant=False)
                        if need_grad else self._slab_masked_sums(*args))
                loss_sum = loss_sum + part
            if self.masked_reduction == "sum":
                return loss_sum.sum()
            # parent: weighted_loss = loss * mask, summed over C and space; mask summed
            # over its own (single) channel and space; loss_sum / (mask_sum + 1e-8)
            mask_sum = mask.flatten(1).sum(dim=1)
            return (loss_sum / (mask_sum + 1e-8)).mean()

        def forward_util(self, pred, target):
            if pred.ndim - 2 != self.ndim:
                raise ValueError(f"expecting pred with {self.ndim} spatial dimensions, got {tuple(pred.shape)}")
            if target.shape != pred.shape:
                raise ValueError(f"ground truth has differing shape ({target.shape}) from pred ({pred.shape})")
            if self.reduction == "none":
                return super().forward_util(pred, target)   # voxelwise map requested: reference path
            n_rows, halo = pred.shape[2], (self.kernel_size - 1) // 2
            rows = self._rows_per_slab(pred)
            need_grad = torch.is_grad_enabled() and (pred.requires_grad or target.requires_grad)
            total = pred.new_zeros(())
            for z0, z1, a, b in _slab_bounds(n_rows, rows, halo):
                args = (pred[:, :, a:b], target[:, :, a:b], z0 - a, b - z1)
                part = (checkpoint(self._slab_sum, *args, use_reentrant=False)
                        if need_grad else self._slab_sum(*args))
                total = total + part
            if self.reduction == "sum":
                return total.neg()
            if self.reduction == "mean":
                return (total / pred.numel()).neg()
            raise ValueError(f"Unsupported reduction: {self.reduction}")

    _Slab.__name__ = "SlabLocalNormalizedCrossCorrelationLoss"
    _Slab.__qualname__ = "SlabLocalNormalizedCrossCorrelationLoss"
    return _Slab


class _LazyClass:
    """Module attribute that builds the FireANTs subclass on first use."""

    def __init__(self, builder):
        self._builder = builder
        self._cls = None

    def __call__(self, *args, **kwargs):
        if self._cls is None:
            self._cls = self._builder()
        return self._cls(*args, **kwargs)


SlabLocalNormalizedCrossCorrelationLoss = _LazyClass(_build_slab_cc_class)


# ---------------------------------------------------------------------------
# Chunked global mutual information (exact FireANTs MI, bounded memory)
# ---------------------------------------------------------------------------
#
# Why (2026-12-17, Bassel, Windows, RTX 4080 SUPER 16 GB, FireANTs elastic with MI):
# FireANTs' GlobalMutualInformationLoss builds its Parzen weights for every voxel at once,
# a (voxels x 32 bins) float tensor per image, and autograd keeps several of them per image
# (difference, square, exp, normalized weight). At a 539x250x334 grid (45 M voxels) that was
# ~55 GB of tensors (~1,200 bytes per voxel; the single failing request was one 5.37 GiB
# voxels x bins tensor), against the planner's untested 272 B/voxel. Swap levels cannot help:
# they only move the optimizer state.
#
# The MI only depends on three histograms that are SUMS over voxels: the joint histogram
# pab[k, j] = mean_i wa[i, k] wb[i, j] and the marginals pa[k] = mean_i wa[i, k],
# pb[j] = mean_i wb[i, j] (wa, wb: Parzen weights of the moving / fixed intensity of voxel i).
# So the loss is computed in two passes over voxel chunks:
#   forward : accumulate pab, pa, pb chunk by chunk (no autograd), then MI from the small
#             (bins x bins) histograms with FireANTs' exact formula;
#   backward: the gradient of the loss w.r.t. pab, pa, pb is a small tensor (autograd on the
#             histograms); per chunk the Parzen weights are recomputed with autograd and
#             dL/dwa[i, k] = (1/n) (sum_j dL/dpab[k, j] wb[i, j] + dL/dpa[k]),
#             dL/dwb[i, j] = (1/n) (sum_k dL/dpab[k, j] wa[i, k] + dL/dpb[j])
#             are pulled back to the voxel intensities.
# Same mathematics as FireANTs (same Parzen kernels, bins, smoothing constants, reductions,
# masked voxel selection); only the summation order of the histograms differs (float
# rounding; checked against FireANTs 1.5.0: loss and gradients agree to 1e-6 relative, masked
# and unmasked). Peak memory: a few (chunk x bins) tensors (about 1 GB fixed) instead of
# ~1,300 B per voxel (CPU measurement 2026-12-17: 4 M voxels, FireANTs 5.2 GB, chunked 1.9 GB;
# 12 M voxels, FireANTs over 15 GB, chunked 2.0 GB).

MI_CHUNK_VOXELS = 500_000   # voxels per chunk: 32 bins x 4 B x ~8 live tensors, about 0.5-1 GB


def make_chunked_mi_loss(masked: bool = False, chunk_voxels: int = MI_CHUNK_VOXELS):
    """``ChunkedGlobalMutualInformationLoss`` with FireANTs' defaults (gaussian, 32 bins, mean)."""
    return ChunkedGlobalMutualInformationLoss(kernel_type="gaussian", reduction="mean",
                                              masked=bool(masked), chunk_voxels=int(chunk_voxels))


def _build_chunked_mi_class():
    """Define the class lazily so importing this module does not import FireANTs."""
    import torch

    from fireants.losses.maskedutils import get_tensors_and_mask
    from fireants.losses.mi import GlobalMutualInformationLoss

    class _ChunkedMIFunction(torch.autograd.Function):
        """
        -MI per batch item for one channel. pred, target: (B, N) flattened intensities in
        [0, 1]; weight: (B, N) 0/1 voxel selection (masked mode) or None. Returns (B,).
        """

        @staticmethod
        def forward(ctx, pred, target, weight, loss_module, chunk):
            k = loss_module.num_bins
            b, n = pred.shape
            pab = pred.new_zeros(b, k, k)
            pa = pred.new_zeros(b, 1, k)
            pb = pred.new_zeros(b, 1, k)
            for c0 in range(0, n, chunk):
                c1 = min(n, c0 + chunk)
                wa, wb = loss_module._chunk_weights(pred[:, c0:c1], target[:, c0:c1])
                if weight is not None:
                    m = weight[:, c0:c1, None]
                    wa_m = wa * m
                    pa += (wa_m).sum(dim=1, keepdim=True)
                    pb += (wb * m).sum(dim=1, keepdim=True)
                    pab += torch.bmm(wa_m.permute(0, 2, 1), wb)
                else:
                    pa += wa.sum(dim=1, keepdim=True)
                    pb += wb.sum(dim=1, keepdim=True)
                    pab += torch.bmm(wa.permute(0, 2, 1), wb)
                del wa, wb
            count = (weight.sum(dim=1) if weight is not None
                     else pred.new_full((b,), float(n))).view(b, 1, 1)
            pab, pa, pb = pab / count, pa / count, pb / count
            ctx.save_for_backward(pred, target, pab, pa, pb, count, *(() if weight is None else (weight,)))
            ctx.loss_module, ctx.chunk, ctx.has_weight = loss_module, chunk, weight is not None
            return loss_module._neg_mi_from_histograms(pab, pa, pb)

        @staticmethod
        def backward(ctx, grad_out):
            saved = ctx.saved_tensors
            pred, target, pab, pa, pb, count = saved[:6]
            weight = saved[6] if ctx.has_weight else None
            lm, chunk = ctx.loss_module, ctx.chunk
            # 1. Gradient w.r.t. the (small) histograms.
            with torch.enable_grad():
                h = [t.detach().requires_grad_(True) for t in (pab, pa, pb)]
                neg_mi = lm._neg_mi_from_histograms(*h)
                g_pab, g_pa, g_pb = torch.autograd.grad(neg_mi, h, grad_outputs=grad_out)
            g_pab, g_pa, g_pb = g_pab / count, g_pa / count, g_pb / count
            need_p, need_t = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
            grad_pred = torch.zeros_like(pred) if need_p else None
            grad_target = torch.zeros_like(target) if need_t else None
            if not (need_p or need_t):
                return None, None, None, None, None
            # 2. Per chunk: recompute the Parzen weights with autograd, pull the weight
            # gradients back to the intensities.
            n = pred.shape[1]
            for c0 in range(0, n, chunk):
                c1 = min(n, c0 + chunk)
                with torch.enable_grad():
                    p = pred[:, c0:c1].detach().requires_grad_(need_p)
                    t = target[:, c0:c1].detach().requires_grad_(need_t)
                    wa, wb = lm._chunk_weights(p, t)
                    with torch.no_grad():
                        ga = torch.bmm(wb, g_pab.permute(0, 2, 1)) + g_pa      # (B, c, K)
                        gb = torch.bmm(wa, g_pab) + g_pb                       # (B, c, K)
                        if weight is not None:
                            m = weight[:, c0:c1, None]
                            ga, gb = ga * m, gb * m
                    inputs = [x for x, need in ((p, need_p), (t, need_t)) if need]
                    surrogate = (wa * ga).sum() + (wb * gb).sum()
                    grads = torch.autograd.grad(surrogate, inputs)
                gi = iter(grads)
                if need_p:
                    grad_pred[:, c0:c1] = next(gi)
                if need_t:
                    grad_target[:, c0:c1] = next(gi)
                del wa, wb, ga, gb, surrogate, grads
            return grad_pred, grad_target, None, None, None

    class _ChunkedMI(GlobalMutualInformationLoss):
        """
        FireANTs ``GlobalMutualInformationLoss`` evaluated in voxel chunks (see the comment
        block above). Subclass, so the kernel, bin centres, sigma and smoothing constants are
        the parent's. Anything this path does not cover (multi-GPU grid parallelism, intensities
        above 1, which the parent rescales by their maximum) goes to the parent unchanged.
        """

        def __init__(self, *args, chunk_voxels: int = MI_CHUNK_VOXELS, **kwargs):
            super().__init__(*args, **kwargs)
            self.chunk_voxels = int(chunk_voxels)

        # Parzen weights of one chunk, exactly the parent's parzen_windowing for (pred, target).
        def _chunk_weights(self, p, t):
            wa, _, wb, _ = self.parzen_windowing(p, t)
            return wa, wb

        # -MI per batch item from the histograms: the parent's formula (forward_util_singlechannel).
        def _neg_mi_from_histograms(self, pab, pa, pb):
            papb = torch.bmm(pa.permute(0, 2, 1), pb.to(pa))
            mi = torch.sum(pab * torch.log((pab + self.smooth_nr) / (papb + self.smooth_dr) + self.smooth_dr),
                           dim=(1, 2))
            return mi.neg()

        def _use_parent(self, pred, target):
            from fireants.registration.distributed import parallel_state
            if parallel_state.is_initialized() and parallel_state.get_grid_parallel_size() > 1:
                return True
            if self.kernel_type != "gaussian":
                return True   # b-spline bins use the image min / max: not chunk-separable
            with torch.no_grad():
                return bool(max(pred.max(), target.max()) > 1)

        def _reduce(self, per_item):
            if self.reduction == "mean":
                return per_item.mean()
            if self.reduction == "sum":
                return per_item.sum()
            return per_item

        def forward_util_singlechannel(self, pred, target):
            if target.shape != pred.shape:
                raise ValueError(f"ground truth has differing shape ({target.shape}) from pred ({pred.shape})")
            if self._use_parent(pred, target):
                return super().forward_util_singlechannel(pred, target)
            b = pred.shape[0]
            neg_mi = _ChunkedMIFunction.apply(pred.reshape(b, -1), target.reshape(b, -1), None,
                                              self, self.chunk_voxels)
            return self._reduce(neg_mi)

        def forward(self, pred, target):
            if not self.masked:
                return self.forward_util(pred, target)
            pred_i, target_i, mask = get_tensors_and_mask(pred, target, self.mask_mode)
            if self._use_parent(pred_i, target_i):
                return super().forward(pred, target)
            # The parent keeps the voxels with mask >= 0.5 per batch item (no gradient through
            # the mask) and averages the per-item MI; a 0/1 voxel weight gives the same sums.
            b, c = pred_i.shape[:2]
            weight = (mask.reshape(b, -1) >= 0.5).to(pred_i.dtype)
            if bool((weight.sum(dim=1) <= 0).any()):
                raise ValueError("encountered zero mask, cannot compute mutual information")
            per_channel = []
            for ch in range(c):
                per_channel.append(_ChunkedMIFunction.apply(
                    pred_i[:, ch].reshape(b, -1), target_i[:, ch].reshape(b, -1), weight,
                    self, self.chunk_voxels))
            # parent: per item, forward_util over channels with its reduction, then the
            # reduction over items
            per_item = torch.stack([self._reduce(torch.stack([pc[i] for pc in per_channel]))
                                    for i in range(b)]) if self.reduction != "none" else None
            if self.reduction == "none":
                return torch.stack(per_channel, dim=1)
            return self._reduce(per_item)

    _ChunkedMI.__name__ = "ChunkedGlobalMutualInformationLoss"
    _ChunkedMI.__qualname__ = "ChunkedGlobalMutualInformationLoss"
    return _ChunkedMI


ChunkedGlobalMutualInformationLoss = _LazyClass(_build_chunked_mi_class)


# ---------------------------------------------------------------------------
# Slab-checkpointed inverse consistency (SyN warp export)
# ---------------------------------------------------------------------------

def _identity_rows(shape_zyx, z0, z1, device, dtype):
    """Rows z0:z1 of F.affine_grid(identity, align_corners=True): [1, z1-z0, Y, X, 3] in (x, y, z)."""
    import torch

    def lin(n):
        if n > 1:
            return torch.linspace(-1.0, 1.0, n, device=device, dtype=dtype)
        return torch.zeros(1, device=device, dtype=dtype)

    gz, gy, gx = torch.meshgrid(lin(shape_zyx[0])[z0:z1], lin(shape_zyx[1]), lin(shape_zyx[2]), indexing="ij")
    return torch.stack((gx, gy, gz), dim=-1)[None]


def _build_ico_class():
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torch.utils.checkpoint import checkpoint

    class LeanInverseConsistencyOperator(nn.Module):
        """
        Same loss as fireants.utils.warputils.InverseConsistencyOperator (3D):

            mse(u o r, -r) + mse(r o u, -u),   (a o b)(x) = a(x + b(x)) sampled bilinearly,
                                                zero padding, align_corners=True

        (FireANTs' torch warp composer), accumulated over Z slabs of the output, each
        under checkpointing. The sampled field is a full-volume input of every slab,
        so the non-local sampling and its gradient are unchanged.
        """

        def __init__(self, ref_disp, image, slab_voxels: int = DEFAULT_SLAB_VOXELS):
            super().__init__()
            if ref_disp.ndim != 5:
                raise ValueError("lean inverse consistency is implemented for 3D warps only")
            self.ref_disp = ref_disp.detach()
            self.image_size = image.shape[2:]
            self.permute_vtoimg = (0, 4, 1, 2, 3)
            self.permute_imgtov = (0, 2, 3, 4, 1)
            self.slab_voxels = int(slab_voxels)

        @staticmethod
        def _slab_sq_err(field_img, b, z0, z1, t):
            """sum over rows z0:z1 of (field sampled at id + b, plus t)^2."""
            grid = _identity_rows(b.shape[1:4], z0, z1, b.device, b.dtype) + b[:, z0:z1]
            sampled = F.grid_sample(field_img, grid, mode="bilinear", padding_mode="zeros",
                                    align_corners=True).permute(0, 2, 3, 4, 1)
            return (sampled + t[:, z0:z1]).pow(2).sum()

        def forward(self, disp):
            shape = list(disp.shape[1:-1])
            scale = max(float(t) / float(s) for s, t in zip(shape, self.image_size))
            assert scale >= 1, f"Scale factor is {scale}, which is less than 1"
            if scale > 1:
                ref = F.interpolate(self.ref_disp.permute(*self.permute_vtoimg), scale_factor=1.0 / scale,
                                    mode="trilinear", align_corners=True).permute(*self.permute_imgtov)
            else:
                ref = self.ref_disp
            ref = ref.to(disp.dtype)
            n_rows = disp.shape[1]
            rows = max(1, min(n_rows, self.slab_voxels // max(1, disp.shape[2] * disp.shape[3])))
            need_grad = torch.is_grad_enabled() and disp.requires_grad
            disp_img = disp.permute(0, 4, 1, 2, 3)
            ref_img = ref.permute(0, 4, 1, 2, 3).contiguous()
            loss1 = disp.new_zeros(())   # mse(u o r, -r): disp sampled at id + r
            loss2 = disp.new_zeros(())   # mse(r o u, -u): ref sampled at id + u
            for z0 in range(0, n_rows, rows):
                z1 = min(n_rows, z0 + rows)
                if need_grad:
                    loss1 = loss1 + checkpoint(self._slab_sq_err, disp_img, ref, z0, z1, ref, use_reentrant=False)
                    loss2 = loss2 + checkpoint(self._slab_sq_err, ref_img, disp, z0, z1, disp, use_reentrant=False)
                else:
                    loss1 = loss1 + self._slab_sq_err(disp_img, ref, z0, z1, ref)
                    loss2 = loss2 + self._slab_sq_err(ref_img, disp, z0, z1, disp)
            n = disp.numel()
            return loss1 / n + loss2 / n

    return LeanInverseConsistencyOperator


LeanInverseConsistencyOperator = _LazyClass(_build_ico_class)


def lean_compositive_warp_inverse(image, ref_disp, scales=(8, 4, 2, 1), iterations=(200, 200, 100, 50),
                                  slab_voxels: int = DEFAULT_SLAB_VOXELS, lean: bool = True):
    """
    fireants.utils.warputils.compositive_warp_inverse (fireants 1.5.0, displacement=True)
    with the lean inverse-consistency operator plugged in (``lean=False``: FireANTs' own
    operator, used for the CPU fallback where VRAM is not the constraint).
    """
    import torch
    import torch.nn.functional as F
    from fireants.registration.greedy import GreedyRegistration
    from fireants.utils.warputils import InverseConsistencyOperator

    operator = (LeanInverseConsistencyOperator(ref_disp, image, slab_voxels=slab_voxels) if lean
                else InverseConsistencyOperator(ref_disp, image))
    reg = GreedyRegistration(
        scales=list(scales), iterations=list(iterations),
        fixed_images=image, moving_images=image,
        loss_type="noop", deformation_type="compositive",
        optimizer="adam", optimizer_lr=0.5,
        displacement_reg=operator,
        dtype=ref_disp.dtype, smooth_grad_sigma=0.0, smooth_warp_sigma=0.0,
        progress_bar=False,
    )
    with torch.no_grad():
        warp = reg.warp.warp.data
        resized = F.interpolate(ref_disp.permute(*reg.warp.permute_vtoimg), list(warp.shape[1:-1]),
                                mode="trilinear", align_corners=True).permute(*reg.warp.permute_imgtov)
        warp.data.copy_(-resized)
        del resized
    with torch.set_grad_enabled(True):
        reg.optimize()
    out = reg.warp.get_warp().detach()
    del reg, operator
    return out


# ---------------------------------------------------------------------------
# SyN composition with released optimizer state (GPU, or CPU fallback)
# ---------------------------------------------------------------------------

def syn_affine_map(reg, fixed_images, moving_images):
    """``affine`` entry of SyNRegistration.get_warp_parameters (torch-space init affine)."""
    import torch
    fixed_t2p = fixed_images.get_torch2phy().to(reg.dtype)
    moving_p2t = moving_images.get_phy2torch().to(reg.dtype)
    return (torch.matmul(moving_p2t, torch.matmul(reg.affine, fixed_t2p))[:, :-1]).contiguous().to(reg.dtype)


def detach_syn_warps(reg, park_forward: bool = True):
    """
    Take the optimized SyN warps out of ``reg`` and release the optimization state.

    Returns ``(fwd, rev)`` displacement tensors [1, Z, Y, X, 3]. ``fwd`` goes to pinned
    host RAM when ``park_forward`` (not needed while inverse(rev) is computed); ``rev``
    stays on its device. ``reg.fwd_warp`` / ``reg.rev_warp`` (the warp modules with their
    gradients and Adam moments, about four fields each) are dropped, so ``reg`` can no
    longer optimize; ``reg.affine``, image metadata and settings remain for the export.
    """
    import torch
    fwd = reg.fwd_warp.get_warp().detach()
    rev = reg.rev_warp.get_warp().detach().clone()
    if park_forward and fwd.is_cuda:
        fwd = fwd.to("cpu").pin_memory()
    else:
        fwd = fwd.clone()
    reg.fwd_warp = None
    reg.rev_warp = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return fwd, rev


def compose_syn_warp(reg, fixed_images, fwd, rev, device, lean: bool = True,
                     slab_voxels: int = DEFAULT_SLAB_VOXELS):
    """
    fwd o inverse(rev) on ``device`` (SyNRegistration.get_warp_parameters, shape = the
    optimization grid): inverse(rev) by the (lean) compositive inverse with the
    registration's own scales and iterations, both fields smoothed by
    smooth_warp_sigma, then composed. ``fixed_images`` must live on ``device``.
    Returns the normalized displacement [1, Z, Y, X, 3] on ``device``.
    """
    import torch
    from fireants.losses.cc import gaussian_1d, separable_filtering
    from fireants.utils.util import compose_warp

    vtoimg, imgtov = (0, 4, 1, 2, 3), (0, 2, 3, 4, 1)
    rev_d = rev.to(device)
    rev_inv = lean_compositive_warp_inverse(fixed_images, rev_d, scales=reg.scales, iterations=reg.iterations,
                                            slab_voxels=slab_voxels, lean=lean)
    del rev_d
    fwd_d = fwd.to(device, non_blocking=True)
    if reg.smooth_warp_sigma > 0:
        sig = torch.zeros(3, device=fwd_d.device, dtype=fwd_d.dtype) + reg.smooth_warp_sigma
        g = [gaussian_1d(s, truncated=2) for s in sig]
        fwd_d = separable_filtering(fwd_d.permute(*vtoimg), g).permute(*imgtov)
        rev_inv = separable_filtering(rev_inv.permute(*vtoimg), g).permute(*imgtov)
    return compose_warp(fwd_d, rev_inv).detach()
