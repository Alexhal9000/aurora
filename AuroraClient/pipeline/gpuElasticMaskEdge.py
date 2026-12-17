"""
Edge-safe masks for FireANTs elastic registration ("Use mask"), used by gpuElastic.py.

Why this module exists (2026-12-17)
-----------------------------------
With "Use mask" on, FireANTs SyN sometimes gave spiky deformations near the edges of a
manually drawn reference mask, in some anatomical regions only; unmasked FireANTs runs
and CPU ANTs runs with the same mask did not. Both engines get the same mask (the
reference mask only, views.py _run_elastic_registration; a mask file is used as drawn,
a threshold mask is dilated by 20 voxels for both engines). The masked CC formula is
also the same. The differences are in how FireANTs turns the masked loss into steps:

  1. Gradient through the warped mask. FireANTs carries the mask as the last image
     channel and warps it with the image (SyN warps the reference and its mask into the
     midpoint space), and its masked loss sum(-ncc * mask) / sum(mask) is differentiated
     through that warped mask as well. The warps therefore also receive a gradient that
     moves the mask boundary itself (towards well-correlated voxels, away from poorly
     correlated ones). This term exists only in a band of 1-2 voxels at the mask edge.
     ANTs only tests whether a point is inside the mask, which has no gradient.
  2. One-sided evidence outside the mask. A CC window centred inside the mask also
     contains voxels just outside it, so those voxels (up to (kernel_size - 1) / 2 out)
     get a gradient from only part of their windows. In ANTs, a point outside the mask
     contributes no derivative; it moves only through the smoothing of its neighbours'
     updates.
  3. Adam rescales every voxel on its own. FireANTs' WarpAdam divides each voxel's
     update by the root of its own second moment, so any small but consistent gradient
     takes a full-size step. That holds for the weak edge terms of 1 and 2 and for the
     tail of the gradient smoothing just outside the mask. ANTs scales the whole
     (smoothed) update field by one number, so weak terms stay proportionally weak.
     Beyond the edge band the gradient is exactly zero, so the full-size steps stop
     abruptly. This cliff, where the mask boundary crosses structured tissue, is the
     spike pattern.

What this module changes (masked runs only; unmasked runs are untouched)
  a. ``EdgeSafeMaskedLoss`` wraps the run's loss. Its value is unchanged. In the
     backward pass, the mask channels get no gradient (fixes 1), and the image
     channels' gradient is multiplied by the loss mask (fixes 2). Inside the mask
     (mask = 1) the gradient is unchanged.
  b. ``install_step_taper`` multiplies Adam's per-voxel step by the mask's coverage
     w = G_sigma * mask, with the run's own gradient smoothing (smooth_grad_sigma,
     truncated at 2 sigma as FireANTs does). The coverage is the share of each voxel's
     smoothed gradient that comes from inside the mask (fixes 3). w = 1 inside the mask
     beyond 2 sigma of its edge, which leaves every step there unchanged. Near the edge
     the steps fade smoothly to 0 instead of stopping at a cliff, as they do in ANTs.
     A factor w > 0 does not move Adam's fixed points; it only slows the steps where
     the evidence is partial.

Memory: two half-precision volumes on the optimization grid (the loss mask, kept from
the loss to the steps, and the coverage w): 4 B/voxel, plus a float32 temporary for the
smoothing while w is computed after the backward pass, when the loss intermediates are
already freed. Not yet measured against GPU_MEMORY_MODEL (masked entries); the plan's
PLAN_MASK_EXTRA_BYTES_PER_VOXEL margin is 24 B/voxel.

A/B switch: environment AURORA_FIREANTS_MASK_EDGE=0 runs the previous (FireANTs
default) masked behaviour, for benchmarks. The engine result records which one ran
(``mask_edge``).

Crash-safe protocol: nothing here writes files.
"""

from __future__ import annotations

import os

MASK_EDGE_METHOD = "edge-safe 2026-12-17"   # stored in the engine result / provenance


def mask_edge_safe_enabled() -> bool:
    """Edge-safe masked FireANTs (default on). AURORA_FIREANTS_MASK_EDGE=0 turns it off."""
    return os.environ.get("AURORA_FIREANTS_MASK_EDGE", "1").strip() not in ("0", "false", "off", "no")


class _EdgeState:
    """Shared between the loss wrapper and the optimizer hooks of one registration."""

    def __init__(self, smooth_grad_sigma: float):
        self.sigma = float(smooth_grad_sigma)
        self.mask = None      # [B, 1, Z, Y, X] float16: the loss mask of the latest evaluation
        self.weight = None    # same shape, float16: coverage w, built lazily for the steps
        self.calls = 0        # loss evaluations seen (for the log)

    def set_mask(self, mask):
        self.mask = mask
        self.weight = None    # new iteration: rebuilt at the first step

    def coverage(self):
        """w = G_sigma * mask, clamped to [0, 1] (FireANTs' gaussian_1d, truncated at 2 sigma)."""
        if self.weight is None and self.mask is not None:
            import torch
            from fireants.losses.cc import separable_filtering
            from fireants.utils.imageutils import gaussian_1d

            with torch.no_grad():
                m = self.mask.float()
                if self.sigma > 0:
                    dims = m.ndim - 2
                    sig = torch.zeros(dims, device=m.device, dtype=m.dtype) + self.sigma
                    kernels = [gaussian_1d(s, truncated=2) for s in sig]
                    m = separable_filtering(m, kernels)
                self.weight = m.clamp_(0.0, 1.0).to(torch.float16)
                del m
        return self.weight


def _mask_grad_function():
    """Autograd function built lazily (torch is imported only inside the GPU engine)."""
    import torch

    class _MaskGrad(torch.autograd.Function):
        """
        Identity in the forward pass. Backward: image channels' gradient times the loss
        mask, mask channel's gradient zero. ``x`` carries the mask as its last channel
        (FireANTs' masked-loss convention).
        """

        @staticmethod
        def forward(ctx, x, state):
            ctx.state = state
            return x.view_as(x)

        @staticmethod
        def backward(ctx, grad):
            mask = ctx.state.mask
            if not grad.is_contiguous():   # e.g. an expanded zero gradient: own copy first
                grad = grad.contiguous()
            # grad is this function's own output gradient (x feeds only the loss through
            # here), so it is changed in place: no extra full-volume buffer in the
            # backward pass, which is the memory peak of the lean tier.
            grad[:, -1:].zero_()
            if mask is not None:
                grad[:, :-1].mul_(mask)
            return grad, None

    return _MaskGrad


class EdgeSafeMaskedLoss:
    """
    Wraps a FireANTs masked loss (last channel = mask, "mult" mode: mask = product of
    both images' mask channels). Same loss value; edge-safe gradient (see module doc).
    Attribute access falls through to the wrapped loss, so FireANTs' hooks
    (set_current_scale_and_iterations, set_scales, ...) and ProgressLoss work unchanged.
    """

    def __init__(self, inner, state: _EdgeState):
        self.inner = inner
        self.state = state
        self._fn = _mask_grad_function()

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def __call__(self, pred, target, *args, **kwargs):
        import torch

        with torch.no_grad():
            mask = (pred[:, -1:] * target[:, -1:]).clamp_(0.0, 1.0).to(torch.float16)
        self.state.set_mask(mask)
        self.state.calls += 1
        if pred.requires_grad:
            pred = self._fn.apply(pred, self.state)
        if target.requires_grad:
            target = self._fn.apply(target, self.state)
        return self.inner(pred, target, *args, **kwargs)


def _optimizers_of(reg):
    """The WarpAdam (or Aurora SwapWarpAdam) instances of a SyN / Greedy registration."""
    out = []
    for name in ("fwd_warp", "rev_warp", "warp"):
        warp = getattr(reg, name, None)
        opt = getattr(warp, "optimizer", None) if warp is not None else None
        if opt is not None and hasattr(opt, "adam_update_kernel"):
            out.append(opt)
    return out


def install_step_taper(reg, state: _EdgeState):
    """
    Wrap each Adam optimizer's update kernel so its per-voxel step (written in place into
    the gradient buffer) is multiplied by the coverage w. Works on the whole gradient
    (WarpAdam, SwapWarpAdam without swap) and on the row slabs of SwapWarpAdam's swapped
    path: the slab's first row is read from its offset in the warp's gradient buffer.
    Returns the number of optimizers wrapped.
    """
    import torch.nn.functional as F

    def wrap(opt):
        kernel = opt.adam_update_kernel

        def tapered(g, exp_avg, exp_avg_sq, bc1, bc2, eps):
            kernel(g, exp_avg, exp_avg_sq, bc1, bc2, eps)
            w = state.coverage()
            if w is None:
                return
            full = opt.warp.grad
            # w: [B, 1, Z, Y, X]; the warp and its gradient: [B, Z, Y, X, dims]
            spatial = tuple(full.shape[1:-1]) if full is not None else tuple(g.shape[1:-1])
            if tuple(w.shape[2:]) != spatial:
                w = F.interpolate(w.float(), size=spatial, mode="trilinear" if len(spatial) == 3 else "bilinear",
                                  align_corners=True).to(w.dtype)
                state.weight = w
            h0 = 0
            if full is not None and g.data_ptr() != full.data_ptr():
                row = full.stride(1) * full.element_size()
                h0 = (g.data_ptr() - full.data_ptr()) // row
            h1 = h0 + g.shape[1]
            g.mul_(w[:, 0, h0:h1].unsqueeze(-1))

        opt.adam_update_kernel = tapered

    opts = _optimizers_of(reg)
    for opt in opts:
        wrap(opt)
    return len(opts)


def install_edge_safe_mask(reg, smooth_grad_sigma: float):
    """
    Make a masked FireANTs registration edge-safe (module doc): wraps ``reg.loss_fn``
    and the Adam update of its warps. Call after the registration is built and before
    other loss wrappers (ProgressLoss) and ``reg.optimize()``. Returns a summary dict for
    the engine result.
    """
    state = _EdgeState(smooth_grad_sigma)
    reg.loss_fn = EdgeSafeMaskedLoss(reg.loss_fn, state)
    n = install_step_taper(reg, state)
    return {"method": MASK_EDGE_METHOD, "taper_sigma_voxels": float(smooth_grad_sigma), "optimizers": n}
