"""
GPU elastic registration with FireANTs (beta; Aurora beta testers only).

A drop-in replacement for the ANTs SyNOnly call inside ``ElasticRegistrationView``:
it takes the same min-max normalized registration-grid images and masks the ANTs
path uses, and returns the same kind of result (an ANTs-format forward warp and its
inverse, in the system temp folder), so everything after the registration (warp
copy into the staging folder, full-resolution apply, mask propagation, threshold
search, landmarks, atlas) is unchanged and shared with the ANTs path.

Method (Jena, Chaudhari & Gee, Nature Communications 2026; FireANTs 1.5):
  1. Optional affine initialization (FireANTs ``AffineRegistration``) when the
     view's "Affine initialization" toggle is on. It replaces the ANTs affine
     field used by the ANTs path, so both pipelines start from the same kind of
     prior (the rigid pose is already applied upstream by Align to reference).
     Since 2026-12-07 it mirrors the ANTs affine: global correlation, never masked,
     optimized in field-of-view units (see _run_affine_init and the block above it).
  2. Deformable registration: ``SyNRegistration`` (symmetric, both images move to
     a midpoint, default) or ``GreedyRegistration`` (moving image only), on a
     coarse-to-fine pyramid. Updates are compositive (small diffeomorphic steps);
     ``smooth_grad_sigma`` is the fluid (update) regularization and
     ``smooth_warp_sigma`` the elastic (total-field) regularization, the same two
     knobs as ANTs' flow sigma / total sigma.
  3. The forward warp (fixed-space pull-back field, ANTs convention) is written
     with FireANTs' ``save_as_ants_transforms``. The inverse warp is computed with
     ITK's fixed-point displacement-field inversion (``ants.invert_displacement_field``,
     initial estimate = negated forward field), the same inverter the ANTs path
     uses for its composed double-pass warps.
  4. Deformation regularity of the forward field is measured (Jacobian
     determinant: folding fraction, minimum, standard deviation of log|J|) and
     recorded in the subject's provenance.

GPU memory: three tiers (Aurora 2026-11-27; benchmark and equivalence checks in
~/Documents/fireants_fullres_bench_20261127/RESULTS.md):

  1. Default, every system: "lean" full resolution on FireANTs' plain PyTorch path.
     CC is evaluated by gpuElasticLean.SlabLocalNormalizedCrossCorrelationLoss (the
     same formula, in checkpointed slabs), and the SyN warp export releases the
     finished optimizer state, parks the forward warp in host RAM and computes
     inverse(rev) with a slab-checkpointed inverse-consistency operator. The slab CC
     is used on EVERY torch-path CC run (not only when needed), so a batch runs one
     code path. 62 M voxels fit in ~12 GB on a 16 GB card.
  2. Optional "fused CUDA kernels" (``use_fused_kernels``): FireANTs' compiled
     kernels (fireants_fused_ops) for CC ("fusedcc"), grid sampling, warp composition
     and Adam, with the Gaussian image pyramid (their FFT downsampling is switched off,
     gpuElasticLean.gaussian_image_pyramid, 2026-11-30: it caused most of the extra
     roughness). Offered only when pipeline/fusedOpsCheck.py's self-test passes on this
     GPU. On by default since 2026-12-01 (FUSED_KERNELS_DEFAULT_ON, owner's decision):
     with the FireANTs PR #117 gradient scaling (gpuElasticLean.fused_cc_gradient_fix)
     the fused path is as smooth and accurate as the lean path at 2-3.6x the speed and
     with less optimization memory. (2026-11-27 to 2026-12-01 it was off by default: the
     unscaled fused gradient gave ~30% higher SD log|J|.) Recorded per subject and
     locked for the whole batch.
     With "Use mask" since 2026-12-03 (masked_fused_supported). From 2026-11-27 a masked
     batch always ran tier 1 (fused_skipped_reason = MASKED_FUSED_SKIP_REASON), because
     FireANTs' fused CC in masked mode converged one-sided (n=18). Cause: the fused CC
     backward returns the gradient / k^3; in masked mode (reduction "none", weighted mean
     over the mask) the per-voxel gradient fell far below Adam's eps and the optimizer
     stalled. fused_cc_gradient_fix rescales a "none" backward by k^3. Re-check
     2026-12-03, subject 135 (diag_heatmap/diag_masked_fix_results.jsonl): masked fused
     with the fix NCC 0.920, mean reference-surface distance 0.016 mm, SD log|J| 0.107;
     lean masked 0.908 / 0.019 mm / 0.277; masked fused without the fix 0.805 / 0.035 mm
     / 0.296. Only when the fix applies or upstream already scales the gradient;
     otherwise a masked batch still runs tier 1 as before.
  3. Optional "Downscale to fit GPU" (``downscale_to_fit``, default off): when the
     full grid does not fit, one shrink factor (trilinear, grid_mode zoom with
     spacing / factor, like the view's 512^3 shrink) is chosen ONCE for the batch, so
     every subject is registered at the same voxel size.

The plan (plan_gpu_elastic_batch) is made once per batch from the registration grid:
budget = free VRAM - VRAM_RESERVE_BYTES (2 GB), need = voxels x measured peak bytes per voxel of the
active tier (the larger of optimization and warp export, measured as PyTorch's
reserved memory, so allocator fragmentation is included). If the full grid does not
fit and downscaling is off, the view answers 400 before anything runs. A CUDA
out-of-memory error during a run never shrinks the grid (that would change the
batch's voxel size): in the warp export it falls back to the identical composition
on the CPU (minutes instead of seconds); in the optimization it stops with a clear
error. The saved warp lives on the planned grid; its physical FOV matches the
reference, which is all ``ants.apply_transforms`` needs (the shrink path of the ANTs
pipeline relies on the same property).

No CPU or Apple-GPU mode: like GPU Rigid, FireANTs off CUDA offers nothing over
ANTs SyN (see pipeline/torchCompute.py).
"""

from __future__ import annotations

import contextlib
import gc
import os
import tempfile
import time
from typing import Callable, Dict, Optional, Sequence

import numpy as np

from .torchCompute import compute_provenance

# FireANTs 1.5.0 imports POSIX-only fcntl; make it importable on Windows (fireantsCompat.py).
from .fireantsCompat import install_fireants_windows_shim

install_fireants_windows_shim()

# Pyramid defaults (FireANTs README brain example: scales 4/2/1, 200/100/50, lr 0.5).
# One extra coarse level (8) because Aurora grids are often 300-500 voxels a side.
DEFAULT_GPU_ELASTIC_SCALES = (8, 4, 2, 1)
DEFAULT_GPU_ELASTIC_ITERATIONS = (200, 150, 100, 50)
DEFAULT_GPU_ELASTIC_AFFINE_ITERATIONS = (200, 100, 50, 0)
# Voxel cap for Downscale mode. Since 2026-12-01 (owner's rule: the memory equation decides
# everything on the GPU) there is none by default: Downscale shrinks only as much as GPU memory
# and RAM require. The option remains for the auto-benchmark's small pilot grids
# (elasticAutoBenchmark, PILOT_MAX_VOXELS). A value of 512^3 or more (the old default, still in
# saved menu settings) means no cap. History: a hard 27 M cap on every run before 2026-11-27,
# then 512^3 with Downscale until 2026-12-01.
DEFAULT_GPU_ELASTIC_MAX_VOXELS = None
LEGACY_VOXEL_CAP = 134_217_728   # 512^3: treated as "no cap"

# Planner figures: peak bytes per optimization-grid voxel (finest level, float32,
# SyN, unmasked CC), measured on an RTX 5070 Ti with FireANTs 1.5.0 on a
# 320x293x661 micro-CT pair (benchmark 2026-11-27). They are PyTorch's *reserved*
# peaks (allocated peak x 1.16 lean, x 1.24 fused), so the caching allocator's
# fragmentation is included and no extra slack factor is applied; the fixed
# VRAM_RESERVE_BYTES reserve below covers the desktop and other GPU users.
#   lean  optimization: 10.17 GiB allocated / 11.82 GiB reserved for 62.0 M voxels
#   lean  warp export : 8.10 GiB allocated (slab inverse, optimizer state released)
#   fused optimization: 8.79 GiB allocated / 10.89 GiB reserved for 62.0 M voxels
#   fused warp export : 6.71 GiB allocated (same lean export, fused Adam/composer)
PLAN_BYTES_PER_VOXEL = {
    "lean": {"optimization": 191, "warp_export": 152},
    "fused": {"optimization": 176, "warp_export": 134},
}
# mi / mse use FireANTs' own (full-volume) losses on either path. Not measured:
# the torch-path CC figure (235 B allocated x 1.16) is used as an upper estimate.
PLAN_BYTES_PER_VOXEL_NON_CC = 272
# "Use mask" adds a mask channel to both images and their warped copies. Not
# measured: estimate of six extra float32 values per voxel.
PLAN_MASK_EXTRA_BYTES_PER_VOXEL = 24
# ---------------------------------------------------------------------------
# Memory equation (2026-12-01): any scan size, two modes
# ---------------------------------------------------------------------------
# GPU memory and host RAM of one FireANTs elastic registration are modelled per path
# (tier, RAM swap level, mask) as a + b x N, N = optimization-grid voxels. Fitted by least
# squares (bench ~/Documents/fireants_fullres_bench_20261127/ram_swap: mem_model_probe.py ->
# mem_model.jsonl, fit_mem_model.py -> mem_model_fit.json, RESULTS.md) from 22 runs of one adult
# mouse skull micro-CT pair (FireANTs 1.5.0, PyTorch 2.11 / CUDA 13.0, RTX 5070 Ti 16 GB, Ryzen
# 9 9950X3D, 121 GB RAM; SyN, CC, level-3 recipe, affine initialization) resampled to 0.6-1.25x
# per axis, 13.4-120.9 M voxels, 3-4 sizes per path:
#   vram  PyTorch's *allocated* peak per phase ("optimization", affine init included, and
#         "warp_export"); max error of the fit 0.13 GB (3.2 %) over all paths, fused exactly
#         linear (<0.01 GB). The caching allocator needs a little more than the allocated peak
#         under a real limit: VRAM_ALLOCATOR_FACTOR (cap search) multiplies the allocated figure. (The unconstrained *reserved* peak overstates the need: with
#         plenty of memory the allocator keeps freed blocks; swap level 1 lowered the
#         allocated peak by 2.8 GB at 62 M voxels but the reserved one by only 0.7 GB.)
#   ram   the engine process's host RAM growth during the registration call (RSS sampled
#         every 50 ms: pinned swap buffers, the parked forward warp, the CPU-side inversion /
#         Jacobian); max error of the fit 0.71 GB (10.6 %), covered by RAM_RESERVE_BYTES; plus
#         VIEW_RAM for Aurora's own CPU-side work at the registration grid.
# Swap levels (gpuElasticLean): 0 everything in VRAM; 1 Adam moments in pinned RAM at the
# levels that need it; 2 also the step's and the gradient hook's smoothing in place in slabs,
# gradients freed after each step, the lean composer grid built on demand, SyN's idle copies
# dropped, and the moving image's GPU array released for the export (all bitwise the same
# operations: level2_unit_check.py; one whole run vs level 1 agreed within run-to-run noise,
# max 0.13 mm, same time). Peak B/voxel at the finest level, optimization / export: fused
# 152/108 -> 104/84 -> 80/84, standard 175/132 -> 123/105 -> 91/96, masked 192/144 -> 142/116 ->
# 105/99. Deeper levels are not built (MAX_SWAP_LEVEL).
# Masked fused runs (allowed since 2026-12-03, masked_fused_supported): MEASURED 2026-12-04
# (bench ram_swap/masked_fused_probe.py -> masked_fused.jsonl, fit_masked_fused.py ->
# masked_fused_fit.json): engine path exactly (_run_gpu_elastic_registration_once, fused
# kernels + fused_cc_gradient_fix, the view's fixed mask, engine swap forced via the plan, no OOM
# retry), skull pair 13.4-120.9 M voxels, 12 runs + 2 OOM rows (level 0 at 82.4 M, level 1 at
# 120.9 M on 16 GB, both as the fit predicts). GPU fits exactly linear (max error 0.001 GB).
# Peak B/voxel optimization / export: 172/120 -> 124/96 -> 100/88. The papps2 OOM grid
# (664x384x472 = 120.3 M, and 706x408x502 shrunk 0.940 through the Downscale path) measured
# 11.22 GB allocated at level 2, as the fit gives: the earlier estimate (fused + lean mask cost,
# 94.4 B/voxel) planned 11.79 GB with the 1.10 factor where the measured model asks 12.35 GB.
# _add_masked_fused_estimates (below) is kept only for a level without a measured entry.
# Non-CC similarities use the NON_CC per-voxel figure
# on the lean path (not measured; upper estimate). a in bytes, b in bytes per voxel.
_GIB = 1024 ** 3
GPU_MEMORY_MODEL = {
    "vram": {   # (tier, swap level, masked): {phase: (a, b)}, allocated
        ("fused", 0, False): {"optimization": (0.016 * _GIB, 152.0), "warp_export": (0.150 * _GIB, 108.0)},
        ("fused", 1, False): {"optimization": (0.016 * _GIB, 104.0), "warp_export": (0.149 * _GIB, 84.0)},
        ("lean", 0, False): {"optimization": (0.081 * _GIB, 174.7), "warp_export": (0.150 * _GIB, 132.0)},
        ("lean", 1, False): {"optimization": (0.436 * _GIB, 122.8), "warp_export": (0.404 * _GIB, 104.9)},
        ("lean", 0, True): {"optimization": (0.194 * _GIB, 192.4), "warp_export": (0.150 * _GIB, 144.0)},
        ("lean", 1, True): {"optimization": (0.463 * _GIB, 141.8), "warp_export": (0.420 * _GIB, 116.3)},
        # Level 2 (14 runs, 13.4-121 M voxels, engine swap via the plan; max fit error 6 %):
        ("fused", 2, False): {"optimization": (0.015 * _GIB, 80.0), "warp_export": (0.122 * _GIB, 84.3)},
        ("lean", 2, False): {"optimization": (0.119 * _GIB, 90.8), "warp_export": (0.149 * _GIB, 96.0)},
        ("lean", 2, True): {"optimization": (0.245 * _GIB, 105.2), "warp_export": (0.349 * _GIB, 99.4)},
        # Masked fused, measured 2026-12-04 (12 runs, 13.4-120.9 M voxels, max fit error 0.001 GB):
        ("fused", 0, True): {"optimization": (0.016 * _GIB, 172.0), "warp_export": (0.150 * _GIB, 120.0)},
        ("fused", 1, True): {"optimization": (0.015 * _GIB, 124.0), "warp_export": (0.149 * _GIB, 96.0)},
        ("fused", 2, True): {"optimization": (0.016 * _GIB, 100.0), "warp_export": (0.149 * _GIB, 88.0)},
    },
    "ram": {    # (tier, swap level, masked): (a, b), engine-process growth
        ("fused", 0, False): (1.340 * _GIB, 80.6),
        ("fused", 1, False): (1.128 * _GIB, 149.7),
        ("lean", 0, False): (1.169 * _GIB, 92.0),
        ("lean", 1, False): (0.751 * _GIB, 175.3),
        ("lean", 0, True): (1.366 * _GIB, 76.9),
        ("lean", 1, True): (1.781 * _GIB, 136.9),
        ("fused", 2, False): (1.539 * _GIB, 148.8),
        ("lean", 2, False): (0.998 * _GIB, 162.0),
        ("lean", 2, True): (1.072 * _GIB, 159.9),
        # Masked fused, measured 2026-12-04 (max fit error 1.33 GB = 8.1 % at level 2, 1.01 GB at
        # level 1; RSS sampling scatter, covered by RAM_RESERVE_BYTES):
        ("fused", 0, True): (1.457 * _GIB, 69.8),
        ("fused", 1, True): (0.856 * _GIB, 173.1),
        ("fused", 2, True): (1.404 * _GIB, 154.6),
    },
    # mi / mse (lean path): not measured, upper estimate. MI runs chunked since 2026-12-17
    # (its full-volume form was ~1,300 B/voxel); its chunk buffers are the fixed cost below.
    "non_cc_vram": 272,
    "mi_chunk_fixed_vram": 1.0 * _GIB,
    "fitted": {"date": "2026-12-01", "runs": 22, "voxels_m": [13.4, 120.9],
               "gpu": "RTX 5070 Ti 16 GB", "fireants": "1.5.0",
               "max_error_gb": {"vram": 0.13, "ram": 0.71},
               "bench": "fireants_fullres_bench_20261127/ram_swap",
               # 2026-12-04: masked fused entries measured (masked_fused.jsonl, 12 runs).
               "masked_fused": {"date": "2026-12-04", "runs": 12, "voxels_m": [13.4, 120.9],
                                "max_error_gb": {"vram": 0.001, "ram": 1.33}}},
}


# Masked fused CC's own optimization cost (2026-12-04, provisional, bytes per voxel, allocated):
# the estimate below (fused + the lean tier's mask cost) misses what FireANTs' masked fused CC
# keeps that the slab CC never holds at full volume: a 5-channel float32 intermediate
# (2.24 GiB = 120.3 M x 20 B in the OOM below), the per-voxel loss map, its gradient and the
# mask-weighted product. Evidence: papps2 brach_12 -> brach_11, Downscale Finer (swap level 2),
# 664x384x472 = 120.3 M voxels: planned 11.79 GB, OOM with 13.35 GiB in use asking 2.24 GiB more
# (RTX 5070 Ti) -> at least ~32 B/voxel more than estimated. 40 leaves room until the
# (fused, level, True) entries are measured with the mem_model sweep; a measured entry replaces it.
# 2026-12-04: MEASURED (see GPU_MEMORY_MODEL), so this provisional margin is retired (0). The
# measurement put masked fused level 2 at 100 B/voxel allocated (the estimate without the margin
# was 94.4, with it 134.4): with it the papps2 plan needs 12.35 GB > its 11.82 GB budget, so
# Downscale shrinks further instead of running into the OOM. Only used by _add_masked_fused_estimates for a level
# without a measured entry (none at MAX_SWAP_LEVEL 2).
MASKED_FUSED_EXTRA_OPT_BYTES_PER_VOXEL = 0.0


def _add_masked_fused_estimates(model):
    """
    Fill GPU_MEMORY_MODEL's ("fused", level, True) entries (2026-12-03, ESTIMATE, not measured):
    fused unmasked + (lean masked - lean unmasked) at the same swap level, per phase for the
    VRAM (a and b separately) and for the engine RAM. The mask channel and the masked loss's
    extra arrays are assumed to cost the same on both tiers. A measured entry is never replaced.
    Differences below zero are clipped to 0 (the mask never makes a run lighter).
    """
    for level in range(MAX_SWAP_LEVEL + 1):
        fused, lean, lean_m = ("fused", level, False), ("lean", level, False), ("lean", level, True)
        key = ("fused", level, True)
        if key not in model["vram"] and all(k in model["vram"] for k in (fused, lean, lean_m)):
            model["vram"][key] = {
                phase: tuple(model["vram"][fused][phase][i]
                             + max(0.0, model["vram"][lean_m][phase][i] - model["vram"][lean][phase][i])
                             + (MASKED_FUSED_EXTRA_OPT_BYTES_PER_VOXEL if (phase == "optimization" and i == 1) else 0.0)
                             for i in (0, 1))
                for phase in ("optimization", "warp_export")
            }
        if key not in model["ram"] and all(k in model["ram"] for k in (fused, lean, lean_m)):
            model["ram"][key] = tuple(model["ram"][fused][i]
                                      + max(0.0, model["ram"][lean_m][i] - model["ram"][lean][i])
                                      for i in (0, 1))


# Allocated -> what the caching allocator needs under a real limit (fragmentation). Cap search
# 2026-12-01 (run_caps.sh -> mem_caps.jsonl: torch.cuda.set_per_process_memory_fraction at
# 1.05 / 1.10 / 1.15 / 1.25 x the allocated peak, a run counting only without an OOM retry and
# with the warp export on the GPU): all 8 paths (fused / lean, swap 0 / 1, mask, 50 and 62 M
# voxels) ran cleanly at 1.05x, reserved peak under the cap <= 1.050x allocated, no slowdown.
# The morning prototype (fused swap, 62 M voxels) failed at 6.5 GB = 1.08x, so 1.10 is used;
# VRAM_RESERVE_BYTES (2 GB since 2026-12-07) covers the fit error (<= 0.13 GB) and the desktop.
VRAM_ALLOCATOR_FACTOR = 1.10
# Aurora's own CPU-side RAM per scan (views.ElasticRegistrationView after the registration), a + b x N
# at the full registration grid. Measured 2026-12-01 (bench ram_swap/view_ram_probe.py ->
# view_ram.jsonl: load the fixed / moving volumes, normalize the moving one, ants.apply_transforms
# of a full-resolution displacement field, background and range restore; peak RSS growth,
# float32 skull pair at 13.4 / 62.0 / 120.9 M voxels): 44.4 / 44.1 / 32.0 B/voxel in double
# precision, 24.6 / 32.1 / 28.0 in single precision. Planned at 64 B/voxel + 0.5 GB: the measured
# maximum plus ~45 % for the view's steps the probe does not reproduce (mask warp, Dice / NCC /
# surface metric arrays).
VIEW_RAM = (int(0.5 * 1024 ** 3), 64)
# Deepest RAM swap level built (gpuElasticLean): 1 = Adam moments in pinned RAM, 2 = also the
# in-place / released buffers (see GPU_MEMORY_MODEL).
MAX_SWAP_LEVEL = 2
# Masked fused entries of the memory model: measured since 2026-12-04 (levels 0-2), so this
# fills nothing today; kept for a deeper swap level added before it is measured.
_add_masked_fused_estimates(GPU_MEMORY_MODEL)
# Host RAM kept back (owner's rule, 2026-12-01: absolute reserves, not percentages): the plan
# uses the RAM available now (what other programs use is already excluded) minus a fixed
# RAM_RESERVE_BYTES = 4 GB: the fitted RAM model's largest error (0.71 GB engine) plus the view
# estimate's headroom, with room for RAM that other programs take while the batch runs.
# Pinned (page-locked) swap buffers are further limited to PINNED_RAM_FRACTION of the
# available RAM, so the OS keeps room to page the rest.
RAM_RESERVE_BYTES = 4 * 1024 ** 3
PINNED_RAM_FRACTION = 0.5
# Pinned bytes per optimization voxel at swap level 1 (Adam moments of both SyN warps).
SWAP_PINNED_BYTES_PER_VOXEL = {0: 0, 1: 48, 2: 48}
# Registration time factor of a swap level vs in VRAM (whole call: affine init, optimization,
# warp export; memory sweep 2026-12-01, level-3 recipe, 13.4 / 31.7 / 62.0 M voxels): fused
# 1.35 / 1.14 / 1.27 (optimization alone 1.52 / 1.34 / 1.42), lean 1.09 / 1.06 / 1.10, lean masked
# 1.09 / 1.09 / 1.04. Used until this machine's benchmark calibration has its own swap rate
# (elasticAutoBenchmark.registration_rate, "confirm:<tier>:swap<L>").
# Level 2 (same sweep design): fused 1.15 / 1.21 / 1.26, lean 1.14 / 1.17 / 1.18, lean masked
# 1.08 / 1.17 / 1.11.
SWAP_TIME_FACTOR = {("fused", 1): 1.3, ("lean", 1): 1.1, ("fused", 2): 1.3, ("lean", 2): 1.2}

# Free VRAM kept back from every plan (the owner's rule: free VRAM - reserve).
# 2026-12-07: raised from 1 GB to 2 GB (owner's choice) after two papps2 OOMs at the start of
# pass 2. A replay verified the plan and the inter-pass cleanup; about 1.3 GB grew outside the
# plan (other GPU users / driver), and 1 GB left no room for it. Downscale to fit shrinks about
# 3 % more per axis on a 16 GB card. Older plans keep their recorded reserve_gb.
VRAM_RESERVE_BYTES = 2 * 1024 ** 3
# Below this the grid would be too coarse to be useful; refuse instead.
MIN_PLANNED_VOXELS = 64 ** 3

# dinoElastic.py still sizes its grid with plan_optimization_grid (below), which
# uses this fraction of the free VRAM and these retries; FireANTs elastic does not.
VRAM_PLAN_FRACTION = 0.70
OOM_RETRIES = 2

TIER_LEAN = "lean"
TIER_FUSED = "fused"
# Stored in the plan / engine result when "Use mask" forces the lean tier (since 2026-12-03
# only when masked_fused_supported() is False, i.e. the fused CC gradient fix cannot apply).
MASKED_FUSED_SKIP_REASON = "masked CC unsupported by fused kernels"
TIER_LABELS = {
    TIER_LEAN: "lean PyTorch path (slab-checkpointed CC and warp export)",
    TIER_FUSED: "fused CUDA kernels (fireants_fused_ops), Gaussian pyramid",
}
# FireANTs refuses levels whose smallest side drops below this (fireants.utils.globals).
FIREANTS_MIN_LEVEL_VOXELS = 8

# Engine label stored in provenance and read by the Scientific Report.
ENGINE_LABEL = "FireANTs"

ProgressCallback = Optional[Callable[[dict], None]]


class GpuElasticError(RuntimeError):
    """Raised when FireANTs elastic registration cannot run."""


class GpuElasticPlanError(GpuElasticError):
    """The batch does not fit the GPU as configured (the view answers 400 before running).
    ``code``: "full_resolution_impossible" (Downscale off and even the deepest RAM swap level
    does not fit VRAM + RAM: the menu offers "Turn on Downscale to fit"), "too_small" (not even
    a 64^3 grid fits), "no_free_memory_reading"; ``details``: the figures (GB) behind it."""

    def __init__(self, message, code=None, details=None):
        super().__init__(message)
        self.code = code
        self.details = details or {}


class GpuElasticOomError(GpuElasticError):
    """CUDA out of memory during the optimization; run_gpu_elastic_registration retries the
    subject one RAM swap level deeper (same math) when RAM allows, else re-raises."""


def guard_fused_kernels(device=None):
    """
    Block FireANTs' fused kernels in this process unless their self-test passes.

    Must run before the first ``import fireants`` (FireANTs binds the kernels at
    import; see pipeline/fusedOpsCheck.py). Never raises: a failing check leaves
    FireANTs on plain PyTorch, which is always correct. Returns the status dict.
    """
    try:
        from .fusedOpsCheck import block_fused_ops_import

        return block_fused_ops_import(device)
    except Exception as exc:  # noqa: BLE001 - the check is advisory, plain PyTorch always works
        import sys

        if "fireants_fused_ops" not in sys.modules:
            sys.modules["fireants_fused_ops"] = None
        return {"available": False, "reason": f"fused-kernel check failed: {exc}", "blocked": True}


def ensure_gpu_elastic_cuda(tool_label: str = "GPU elastic (FireANTs)"):
    """Fail fast without a CUDA device or FireANTs; return the ``torch.device``."""
    from .torchCompute import select_torch_device

    device = select_torch_device(tool_label, GpuElasticError, offer_cpu=False)
    guard_fused_kernels(device)
    try:
        import fireants  # noqa: F401
    except ImportError as exc:
        raise GpuElasticError(
            f"{tool_label} requires the fireants package. Install with: pip install fireants==1.5.0"
        ) from exc
    return device


def _clip_int(v, lo, hi, default):
    try:
        return max(lo, min(hi, int(v)))
    except (TypeError, ValueError):
        return default


def _clip_float(v, lo, hi, default):
    try:
        fv = float(v)
        if fv != fv:  # NaN
            return default
        return max(lo, min(hi, fv))
    except (TypeError, ValueError):
        return default


def _clip_schedule(seq, lo, hi, defaults):
    """Per-level ints of the same length as ``defaults`` (invalid → defaults)."""
    if not isinstance(seq, (list, tuple)) or len(seq) != len(defaults):
        return [int(d) for d in defaults]
    return [_clip_int(x, lo, hi, d) for x, d in zip(seq, defaults)]


def normalize_gpu_elastic_options(request_data):
    """
    Parse and clip FireANTs elastic options (``gpu_elastic_options`` in the JSON body).

    Invalid or missing values fall back to the documented defaults, so the stored
    settings always describe exactly what ran (Scientific Report, redo to atlas).
    """
    raw = request_data.get("gpu_elastic_options") if isinstance(request_data, dict) else None
    if not isinstance(raw, dict):
        raw = {}

    transform = str(raw.get("transform", "syn")).strip().lower()
    if transform not in ("syn", "greedy"):
        transform = "syn"
    loss_type = str(raw.get("loss_type", "cc")).strip().lower()
    if loss_type not in ("cc", "mi", "mse"):
        loss_type = "cc"
    deformation_type = str(raw.get("deformation_type", "compositive")).strip().lower()
    if deformation_type not in ("compositive", "geodesic"):
        deformation_type = "compositive"
    cc_kernel_size = _clip_int(raw.get("cc_kernel_size"), 3, 11, 5)
    if cc_kernel_size % 2 == 0:  # FireANTs CC kernels must be odd
        cc_kernel_size += 1

    scales = _clip_schedule(raw.get("scales"), 1, 32, DEFAULT_GPU_ELASTIC_SCALES)
    iterations = _clip_schedule(raw.get("iterations"), 0, 2000, DEFAULT_GPU_ELASTIC_ITERATIONS)
    affine_iterations = _clip_schedule(
        raw.get("affine_iterations"), 0, 2000, DEFAULT_GPU_ELASTIC_AFFINE_ITERATIONS
    )
    # Tier switches. use_fused_kernels: None = automatic (on when the fused-kernel
    # self-test passes on this GPU), True / False = the user's checkbox. The view
    # replaces None with what the batch plan resolved, so the stored settings say
    # exactly what ran.
    fused_raw = raw.get("use_fused_kernels", None)
    if isinstance(fused_raw, str):
        fused_raw = {"true": True, "1": True, "on": True, "false": False, "0": False, "off": False}.get(
            fused_raw.strip().lower(), None)
    use_fused_kernels = None if fused_raw is None else bool(fused_raw)
    return {
        "transform": transform,
        "loss_type": loss_type,
        "deformation_type": deformation_type,
        "scales": scales,
        "iterations": iterations,
        "affine_iterations": affine_iterations,
        "optimizer_lr": _clip_float(raw.get("optimizer_lr"), 0.001, 2.0, 0.5),
        "affine_lr": _clip_float(raw.get("affine_lr"), 1e-5, 0.1, 3e-3),
        "smooth_grad_sigma": _clip_float(raw.get("smooth_grad_sigma"), 0.0, 6.0, 1.0),
        "smooth_warp_sigma": _clip_float(raw.get("smooth_warp_sigma"), 0.0, 6.0, 0.5),
        "cc_kernel_size": cc_kernel_size,
        "use_fused_kernels": use_fused_kernels,
        "downscale_to_fit": bool(raw.get("downscale_to_fit", False)),
        # Downscale mode's RAM swap level (2026-12-01, the menu's Fastest / Finer choice):
        # 0 = Fastest (in GPU memory, the default), 1 = Finer (smaller shrink, Adam moments in RAM).
        "downscale_swap_level": max(0, min(MAX_SWAP_LEVEL, int(raw.get("downscale_swap_level", 0) or 0))),
        # Optional label for the plan's decision (e.g. "benchmark pilot grid"); provenance only.
        **({"plan_note": str(raw["plan_note"])[:60]} if isinstance(raw.get("plan_note"), str) else {}),
        # Applied only with downscale_to_fit, and only below 512^3 (see DEFAULT_GPU_ELASTIC_MAX_VOXELS).
        "max_registration_voxels": (
            None if raw.get("max_registration_voxels") is None
            or _clip_int(raw.get("max_registration_voxels"), 1_000_000, LEGACY_VOXEL_CAP, LEGACY_VOXEL_CAP)
            >= LEGACY_VOXEL_CAP
            else _clip_int(raw.get("max_registration_voxels"), 1_000_000, LEGACY_VOXEL_CAP, None)
        ),
    }


# ---------------------------------------------------------------------------
# Small shared helpers (also used by dinoElastic.py)
# ---------------------------------------------------------------------------


def log(scan_name, message, tag="GPU elastic"):
    prefix = f"[{tag} {scan_name}]" if scan_name else f"[{tag}]"
    print(f"{prefix} {message}")


def active_levels(scales: Sequence[int], iterations: Sequence[int]):
    """Drop levels with 0 iterations (the ANTs-style "0 = skip this level" convention)."""
    pairs = [(int(s), int(i)) for s, i in zip(scales, iterations) if int(i) > 0]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def drop_too_small_levels(scales, iterations, grid_shape):
    """FireANTs clamps levels to MIN_IMG_SIZE; drop levels that would be clamped heavily."""
    keep_s, keep_i = [], []
    for s, i in zip(scales, iterations):
        if min(int(n) // int(s) for n in grid_shape) >= FIREANTS_MIN_LEVEL_VOXELS or int(s) == 1:
            keep_s.append(int(s))
            keep_i.append(int(i))
    return keep_s, keep_i


def plan_optimization_grid(shape_xyz, bytes_per_voxel, max_voxels, device, scan_name=None, tag="GPU elastic"):
    """
    Shrink factor (<= 1) for the optimization grid so the finest level fits.

    Budget = min(user cap, VRAM_PLAN_FRACTION * free VRAM / bytes_per_voxel).
    Returns (factor, budget_voxels, free_bytes).
    """
    from .torchCompute import gpu_free_and_total_bytes

    n_vox = int(np.prod([int(s) for s in shape_xyz]))
    free_bytes = None
    try:
        free_bytes, _total = gpu_free_and_total_bytes(device)
    except Exception:  # noqa: BLE001 - provenance only
        free_bytes = None
    budget = int(max_voxels)
    if free_bytes:
        budget = min(budget, int(VRAM_PLAN_FRACTION * float(free_bytes) / float(bytes_per_voxel)))
    budget = max(budget, 64 ** 3)  # never plan below 64^3; OOM retries handle the rest
    factor = 1.0 if n_vox <= budget else float(np.cbrt(budget / float(n_vox)))
    log(
        scan_name,
        f"optimization grid plan: {tuple(int(s) for s in shape_xyz)} = {n_vox:,} voxels, "
        f"budget {budget:,} (free VRAM {free_bytes / 1024 ** 3:.1f} GB)" if free_bytes else
        f"optimization grid plan: {n_vox:,} voxels, budget {budget:,} (free VRAM unknown)",
        tag=tag,
    )
    return factor, budget, free_bytes


def zoomed_shape(shape, factor):
    """Output shape of scipy.ndimage.zoom(..., factor, grid_mode=True) (shrink_ants_image)."""
    if factor >= 0.999:
        return tuple(int(n) for n in shape)
    return tuple(int(round(int(n) * float(factor))) for n in shape)


def _fused_status_summary(status):
    keys = ("available", "reason", "version", "gpu", "arch", "torch", "torch_cuda")
    return {k: (status or {}).get(k) for k in keys}


def plan_bytes_per_voxel(tier, opts, masked):
    """
    Planned peak bytes per optimization-grid voxel for a tier and options:
    (total, optimization, warp_export, mask_extra); total = max(opt, export) + mask.
    """
    if opts.get("loss_type", "cc") == "cc":
        figures = PLAN_BYTES_PER_VOXEL[tier]
        bpv_opt, bpv_export = figures["optimization"], figures["warp_export"]
    else:
        bpv_opt = bpv_export = PLAN_BYTES_PER_VOXEL_NON_CC
    if opts.get("transform", "syn") != "syn":
        bpv_export = 0   # Greedy writes its warp directly (no inverse-consistency step)
    mask_extra = PLAN_MASK_EXTRA_BYTES_PER_VOXEL if masked else 0
    return max(bpv_opt, bpv_export) + mask_extra, bpv_opt, bpv_export, mask_extra


def gpu_elastic_memory(n_vox, tier, opts, masked, swap_level=0, registration_voxels=None):
    """
    The memory equation: predicted peak bytes of one registration on an optimization grid of
    ``n_vox`` voxels (GPU_MEMORY_MODEL, x VRAM_ALLOCATOR_FACTOR for the GPU). Returns
    {"vram", "vram_optimization", "vram_export", "ram", "ram_engine", "ram_view", "pinned"} in
    bytes. ``registration_voxels``: the full registration grid (Aurora's CPU-side work runs
    there even when the optimization grid is downscaled); default n_vox.
    """
    m = GPU_MEMORY_MODEL
    n = float(n_vox)
    full = float(registration_voxels or n_vox)
    masked = bool(masked)
    # Masked fused (2026-12-03): its own (estimated) entries; lean when the fused path cannot
    # take a mask here (masked_fused_supported False: the run itself would fall back to lean).
    tier = TIER_FUSED if (tier == TIER_FUSED and (not masked or masked_fused_supported())) else TIER_LEAN
    level = int(swap_level)
    key = (tier, level, masked)
    if key not in m["vram"]:
        key = (tier, 0, masked)
    parts = m["vram"][key]
    a_o, b_o = parts["optimization"]
    a_e, b_e = parts["warp_export"]
    if opts.get("loss_type", "cc") != "cc":
        b_o = b_e = m["non_cc_vram"]
    if opts.get("loss_type", "cc") == "mi":
        a_o = a_o + m["mi_chunk_fixed_vram"]
    if opts.get("transform", "syn") != "syn":
        a_e = b_e = 0   # Greedy writes its warp directly (no inverse-consistency step)
    k = VRAM_ALLOCATOR_FACTOR
    vram_opt = k * (a_o + b_o * n)
    vram_exp = k * (a_e + b_e * n)
    a_r, b_r = m["ram"][key]
    ram_engine = a_r + b_r * n
    ram_view = VIEW_RAM[0] + VIEW_RAM[1] * full
    return {"vram": max(vram_opt, vram_exp), "vram_optimization": vram_opt, "vram_export": vram_exp,
            "ram": ram_engine + ram_view, "ram_engine": ram_engine, "ram_view": ram_view,
            "pinned": SWAP_PINNED_BYTES_PER_VOXEL.get(level, 0) * n}


def host_ram_budget():
    """(available bytes, budget bytes, pinned budget bytes) of host RAM, or (None, None, None)."""
    try:
        import psutil

        available = int(psutil.virtual_memory().available)
        try:
            # The engine's one definition of free memory (pipeline/resourceGovernor.py).
            from pipeline import resourceGovernor

            memory = resourceGovernor.host_memory()
            if memory is not None:
                available = int(memory["available"])
        except Exception:  # noqa: BLE001 - the plain reading above stands
            pass
        budget = max(0, available - RAM_RESERVE_BYTES)
        return available, budget, int(PINNED_RAM_FRACTION * available)
    except Exception:  # noqa: BLE001
        return None, None, None


def solve_gpu_elastic_plan(shape, opts, masked, tier, vram_budget, ram_budget, pinned_budget=None):
    """
    The two modes, pure arithmetic (no GPU calls), shared by the run plan and the menu preview.

    Downscale OFF (full resolution, the user's choice): the lowest swap level 0..MAX_SWAP_LEVEL
    whose predicted VRAM fits ``vram_budget`` and RAM fits ``ram_budget`` (pinned within
    ``pinned_budget``). Never shrinks: status "full_resolution_impossible" when no level fits.
    Downscale ON (speed): at ``opts["downscale_swap_level"]`` (0 = Fastest, the default; the menu's
    choice, see downscale_choices), full resolution if it fits, else the largest grid (minimal
    shrink) whose VRAM, RAM and pinned RAM fit at that level (no voxel cap, except the
    benchmark's pilot max_registration_voxels). Status "too_small" when not even 64^3 fits.

    Returns {"status", "mode", "swap_level", "factor", "optimization_voxels", "need": {...},
    "levels_tried": [...]}; memory in bytes.
    """
    n_vox = int(np.prod([int(x) for x in shape]))
    downscale = bool(opts.get("downscale_to_fit", False))
    tried = []

    def fits(need):
        ok_v = vram_budget is not None and need["vram"] <= vram_budget
        ok_r = ram_budget is None or need["ram"] <= ram_budget
        ok_p = pinned_budget is None or need["pinned"] <= pinned_budget
        return ok_v and ok_r and ok_p, ok_v, ok_r and ok_p

    max_level = MAX_SWAP_LEVEL if opts.get("deformation_type", "compositive") == "compositive" else 0
    if not downscale:
        for level in range(0, max_level + 1):
            need = gpu_elastic_memory(n_vox, tier, opts, masked, level)
            ok, ok_v, ok_r = fits(need)
            tried.append({"swap_level": level, "vram": need["vram"], "ram": need["ram"], "fits_vram": ok_v,
                          "fits_ram": ok_r})
            if ok:
                return {"status": "ok", "mode": "full_resolution", "swap_level": level, "factor": 1.0,
                        "optimization_voxels": n_vox, "need": need, "levels_tried": tried}
        return {"status": "full_resolution_impossible", "mode": "full_resolution", "swap_level": None,
                "factor": None, "optimization_voxels": None, "need": need, "levels_tried": tried}

    # Downscale: the chosen swap level (0 = Fastest by default) and the minimal shrink at it.
    level = max(0, min(max_level, int(opts.get("downscale_swap_level", 0) or 0)))
    cap = opts.get("max_registration_voxels") or n_vox   # no cap unless the benchmark sets one
    cap = int(cap)
    need = gpu_elastic_memory(n_vox, tier, opts, masked, level)
    ok, ok_v, ok_r = fits(need)
    tried.append({"swap_level": level, "vram": need["vram"], "ram": need["ram"], "fits_vram": ok_v,
                  "fits_ram": ok_r})
    if ok and n_vox <= cap:
        return {"status": "ok", "mode": "downscale", "swap_level": level, "factor": 1.0,
                "optimization_voxels": n_vox, "need": need, "levels_tried": tried}
    # Largest optimization grid n with VRAM(n), RAM(n) (the CPU-side part stays at the
    # registration grid) and pinned(n) within budget (all linear in n), and within the cap.
    one = gpu_elastic_memory(1_000_000, tier, opts, masked, level, registration_voxels=n_vox)
    zero = gpu_elastic_memory(0, tier, opts, masked, level, registration_voxels=n_vox)
    limits = [cap]
    # Each component is linear in n on its own; "vram" is the max of two lines, so it is solved
    # per phase (solving the max from two points used the export slope and overshot the budget).
    for key, budget in (("vram_optimization", vram_budget), ("vram_export", vram_budget), ("ram", ram_budget),
                        ("pinned", pinned_budget)):
        if budget is None:
            continue
        slope = (one[key] - zero[key]) / 1e6
        room = budget - zero[key]
        limits.append(int(room / slope) if slope > 0 else n_vox)
    n_fit = min([n_vox] + limits)
    if n_fit < MIN_PLANNED_VOXELS:
        # Name the limit: RAM when Aurora's CPU-side work at the full registration grid alone
        # does not fit (shrinking the optimization grid cannot help), else GPU memory.
        ram_short = ram_budget is not None and zero["ram"] > ram_budget
        return {"status": "too_small", "mode": "downscale", "swap_level": level, "factor": None,
                "optimization_voxels": None, "need": need, "levels_tried": tried,
                "limited_by": "ram" if ram_short else "vram"}
    factor = float(np.cbrt(n_fit / float(n_vox)))
    # Per-axis rounding (zoomed_shape) can overshoot n_fit by a few voxel planes: trim.
    while factor < 1.0 and int(np.prod(zoomed_shape(shape, factor))) > n_fit:
        factor *= 0.999
    if level > 0:
        # Finer only when it really is finer than Fastest (else the swap would only cost time,
        # e.g. both limited by the voxel cap): then plan Fastest instead.
        fastest = solve_gpu_elastic_plan(shape, dict(opts, downscale_swap_level=0), masked, tier, vram_budget,
                                         ram_budget, pinned_budget)
        if fastest["status"] == "ok" and float(fastest["factor"]) >= factor - 1e-4:
            return fastest
    planned = int(np.prod(zoomed_shape(shape, factor)))
    return {"status": "ok", "mode": "downscale", "swap_level": level, "factor": factor,
            "optimization_voxels": planned,
            "need": gpu_elastic_memory(planned, tier, opts, masked, level, registration_voxels=n_vox),
            "levels_tried": tried, "limited_by": "voxel cap" if n_fit == cap and cap < n_vox else "memory"}


def downscale_choices(shape, spacing, opts, masked, tier, vram_budget, ram_budget, pinned_budget=None):
    """
    Downscale mode's precomputed choices (2026-12-01, owner's design): for each built swap level
    L, the minimal shrink that fits at L (solve_gpu_elastic_plan with downscale_swap_level=L).
    Level 0 is "fastest" (the default); a deeper level is listed only when it gives a strictly
    finer grid that is still below full resolution (if it reached full resolution, that is
    simply full-resolution mode, Downscale off). Returns a list of {swap_level, key, factor,
    grid, voxel_size, optimization_voxels, need_gb, need_ram_gb}.
    """
    gb = 1024 ** 3
    out = []
    max_level = MAX_SWAP_LEVEL if opts.get("deformation_type", "compositive") == "compositive" else 0
    for level in range(0, max_level + 1):
        sol = solve_gpu_elastic_plan(shape, dict(opts, downscale_to_fit=True, downscale_swap_level=level), masked,
                                     tier, vram_budget, ram_budget, pinned_budget)
        if sol["status"] != "ok":
            continue
        f = float(sol["factor"])
        if level > 0 and (f >= 0.999 or not out or f <= out[-1]["factor"] + 1e-4):
            continue
        out.append({"swap_level": level, "key": {0: "fastest", 1: "finer"}.get(level, "finest"),
                    "factor": round(f, 4), "grid": list(zoomed_shape(shape, f)),
                    "voxel_size": None if spacing is None else [round(float(sp) / f, 6) for sp in spacing],
                    "optimization_voxels": int(sol["optimization_voxels"]),
                    "need_gb": round(sol["need"]["vram"] / gb, 2), "need_ram_gb": round(sol["need"]["ram"] / gb, 1)})
    return out


def gpu_free_vram(device):
    """(free, total) bytes on ``device`` after releasing this process's PyTorch cache, or (None, None)."""
    from .torchCompute import gpu_free_and_total_bytes

    try:
        # The driver's "free" excludes memory PyTorch's caching allocator still holds
        # from earlier runs in this engine process; hand it back first.
        import torch

        # gc.collect first (2026-12-04): GPU tensors held only by reference cycles (an earlier
        # FireANTs run in this process, see _run_gpu_elastic_registration_once) are freed, so the
        # free figure is what a run can really use.
        gc.collect()
        torch.cuda.empty_cache()
        free_total = gpu_free_and_total_bytes(device)
        if free_total:
            return free_total
    except Exception:  # noqa: BLE001
        pass
    return None, None


def fused_kernels_available(device):
    """(available, status dict): self-test passed AND FireANTs in this process is bound to the kernels."""
    from .gpuElasticLean import fused_kernels_active

    try:
        from .fusedOpsCheck import fused_ops_status

        status = fused_ops_status(device)
    except Exception as exc:  # noqa: BLE001
        status = {"available": False, "reason": f"fused-kernel check failed: {exc}"}
    active = fused_kernels_active()
    if status.get("available") and not active:
        # Self-test passed but FireANTs in this process was imported with the interpolator off
        # (USE_FFO false at its import). Say so: the plan's skip reason used to read "fused kernels
        # unavailable: fused kernels passed the self-test" (2026-12-07).
        status = {**status, "reason": "fused kernels passed the self-test, but FireANTs in this process "
                                      "is not routed to them (USE_FFO was off when FireANTs loaded)"}
    return bool(status.get("available")) and active, status


def masked_fused_supported():
    """
    True when "Use mask" may run on the fused kernels (2026-12-03): the PR #117 gradient
    scaling (gpuElasticLean.fused_cc_gradient_fix) will be applied in the run, or upstream
    FireANTs already scales the fused LNCC gradient. False otherwise (fused LNCC not
    importable, check failed): masked batches then keep the lean tier (MASKED_FUSED_SKIP_REASON).

    Why the fix matters for masks: FireANTs' fused CC backward returns the gradient / k^3; in
    masked mode (reduction "none", weighted mean over the mask) the per-voxel gradient fell
    far below Adam's eps (1e-8) and the optimizer stalled, which gave the one-sided masked
    registrations of 2026-11-27. The fix rescales a "none" backward by k^3. Re-check
    2026-12-03 (subject 135, ~/Documents/fireants_fullres_bench_20261127/diag_heatmap/
    diag_masked_fix_results.jsonl): masked fused + fix NCC 0.920, mean reference-surface
    distance 0.016 mm, SD log|J| 0.107; lean masked 0.908 / 0.019 mm / 0.277; masked fused
    without the fix 0.805 / 0.035 mm / 0.296.
    """
    global _MASKED_FUSED_OK
    if _MASKED_FUSED_OK:
        return True   # the installed FireANTs does not change within a process
    try:
        from .gpuElasticLean import _fused_grad_fix_status

        needed, reason = _fused_grad_fix_status()
    except Exception:  # noqa: BLE001 - FireANTs / fused ops missing: no masked fused
        return False
    # needed: the fix is applied inside the run. Not needed: either upstream already scales the
    # gradient (fine) or the fused LNCC is not importable (not supported); the reason tells which.
    ok = bool(needed) or str(reason).startswith("upstream FireANTs already scales")
    # Only a positive answer is cached (the planner calls this in loops; inspect.getsource is
    # not free); a negative one is re-checked, so an early call before FireANTs loads is harmless.
    _MASKED_FUSED_OK = ok
    return ok


_MASKED_FUSED_OK = False   # cache of masked_fused_supported() once True


def plan_gpu_elastic_batch(grid_shape, spacing, opts, masked, device, scan_name=None):
    """
    One plan for every subject of a FireANTs elastic batch (all share the
    registration grid of the reference).

    Decides the tier (fused kernels or the lean PyTorch path) and the optimization
    grid: full resolution when ``voxels x bytes_per_voxel <= free VRAM - VRAM_RESERVE_BYTES``;
    otherwise one shrink factor for the batch when ``opts["downscale_to_fit"]``,
    else GpuElasticPlanError (the view answers 400 before any subject runs).
    The returned dict is stored in each subject's elastic_engine_result["plan"].
    """
    # Fused kernels: only when the self-test passed AND FireANTs in this process is
    # bound to them (guard_fused_kernels blocks the import otherwise).
    available, status = fused_kernels_available(device)
    requested = opts.get("use_fused_kernels", None)
    # Automatic (requested None): the fused kernels when FUSED_KERNELS_DEFAULT_ON (CC, self-test
    # passed; since 2026-12-01; masked runs too since 2026-12-03 when masked_fused_supported()),
    # else the lean path, with fused only when full resolution would not fit on the lean path
    # but fits with them (decided below).
    is_cc_run = opts.get("loss_type", "cc") == "cc"
    mask_ok = (not masked) or masked_fused_supported()
    if requested is None:
        use_fused = bool(FUSED_KERNELS_DEFAULT_ON and available and is_cc_run and mask_ok)
    else:
        use_fused = bool(requested) and available
    fused_skipped_reason = None
    if requested is not False and not available:
        fused_skipped_reason = f"fused kernels unavailable: {status.get('reason')}"
    elif use_fused and not is_cc_run:
        # Explicit "Faster GPU kernels" on an MI / MSE run (2026-12-17): the fused path was only
        # validated for CC (and the recommendation already turns it off), so these run lean.
        use_fused = False
        fused_skipped_reason = "fused kernels validated for the CC similarity only"
    if masked and not mask_ok and (use_fused or (requested is None and available and is_cc_run)):
        # Masked fused only with the gradient fix (2026-12-03). History: from 2026-11-27
        # (diagnosis, n=18 adult skulls, ~/Documents/fireants_fullres_bench_20261127/diag_heatmap)
        # masked runs never used the fused kernels: FireANTs' fused CC in masked mode converged
        # to a one-sided, poor solution (subject 135, common grid: global NCC 0.496, halves
        # 0.68 / 0.30) where the lean masked slab CC reached 0.908 and fused CC without a mask
        # 0.929. Cause, found 2026-12-03: the unscaled fused backward (gradient / k^3) put the
        # masked ("none" reduction) per-voxel gradient far below Adam's eps. Without the fix
        # (masked_fused_supported False) the whole masked batch still runs the lean tier (slab
        # masked CC, fused kernels off everywhere).
        use_fused = False
        fused_skipped_reason = MASKED_FUSED_SKIP_REASON
    tier = TIER_FUSED if use_fused else TIER_LEAN

    is_cc = opts.get("loss_type", "cc") == "cc"
    shape = tuple(int(n) for n in grid_shape)
    n_vox = int(np.prod(shape))
    gb = 1024 ** 3
    free_bytes, total_bytes = gpu_free_vram(device)
    if not free_bytes:
        raise GpuElasticPlanError("GPU elastic: could not read the free GPU memory to plan the run.",
                                  code="no_free_memory_reading")
    budget_bytes = max(0, int(free_bytes) - VRAM_RESERVE_BYTES)
    ram_avail, ram_budget, pinned_budget = host_ram_budget()
    downscale = bool(opts.get("downscale_to_fit", False))

    # Automatic mode with the fused default switched off (FUSED_KERNELS_DEFAULT_ON False): the
    # fused kernels are still used when full resolution only fits in VRAM with them.
    if (requested is None and not use_fused and available and mask_ok and is_cc
            and gpu_elastic_memory(n_vox, TIER_LEAN, opts, masked, 0)["vram"] > budget_bytes
            and gpu_elastic_memory(n_vox, TIER_FUSED, opts, masked, 0)["vram"] <= budget_bytes):
        use_fused, tier = True, TIER_FUSED
        fused_skipped_reason = None
        log(scan_name, "automatic: full resolution only fits in GPU memory with the fused CUDA kernels, so they are used")

    sol = solve_gpu_elastic_plan(shape, opts, masked, tier, budget_bytes, ram_budget, pinned_budget)
    figures = {"free_vram_gb": round(free_bytes / gb, 2), "budget_vram_gb": round(budget_bytes / gb, 2),
               "available_ram_gb": None if ram_avail is None else round(ram_avail / gb, 1),
               "budget_ram_gb": None if ram_budget is None else round(ram_budget / gb, 1),
               "levels_tried": [{"swap_level": t["swap_level"], "vram_gb": round(t["vram"] / gb, 2),
                                 "ram_gb": round(t["ram"] / gb, 1), "fits_vram": t["fits_vram"],
                                 "fits_ram": t["fits_ram"]} for t in sol["levels_tried"]]}
    if sol["status"] == "full_resolution_impossible":
        need = sol["need"]
        # Shortened 2026-12-04 (it is shown in a pill; the menu greys the run buttons first).
        # The full figures stay in ``details`` and in the plan line's "Why?".
        raise GpuElasticPlanError(
            f"Full resolution doesn't fit: the {shape[0]}x{shape[1]}x{shape[2]} grid ({n_vox / 1e6:.0f} M voxels) "
            f"needs about {need['vram'] / gb:.1f} GB of GPU memory and {need['ram'] / gb:.0f} GB of RAM; "
            f"{budget_bytes / gb:.1f} GB and {(ram_budget or 0) / gb:.0f} GB are available. "
            f"Turn on Downscale to fit GPU.",
            code="full_resolution_impossible", details=dict(figures, tier=TIER_LABELS[tier],
                                                            max_swap_level=MAX_SWAP_LEVEL))
    if sol["status"] == "too_small":
        if sol.get("limited_by") == "ram":
            raise GpuElasticPlanError(
                f"GPU elastic: the {shape[0]}x{shape[1]}x{shape[2]} scans need about "
                f"{sol['need']['ram_view'] / gb:.0f} GB of RAM for Aurora's own processing at full resolution, "
                f"but only {(ram_budget or 0) / gb:.0f} GB are available. Close other programs or downscale the scans "
                f"before registering.", code="too_small", details=figures)
        raise GpuElasticPlanError(
            f"GPU elastic: only {free_bytes / gb:.1f} GB of GPU memory are free; even a 64^3 grid would not fit. "
            "Close other programs using the GPU.", code="too_small", details=figures)

    factor = float(sol["factor"])
    swap_level = int(sol["swap_level"])
    if sol["mode"] == "full_resolution":
        reason = ("full resolution fits in GPU memory" if swap_level == 0 else
                  f"full resolution with RAM swap level {swap_level} (optimizer state in RAM)")
    elif factor >= 0.999:
        reason = "full resolution fits in GPU memory"
    else:
        reason = ("downscaled to the voxel cap" if sol.get("limited_by") == "voxel cap" else
                  ("downscaled to fit the free GPU memory (Downscale to fit, Fastest: no RAM swap)" if swap_level == 0
                   else f"downscaled to fit (Downscale to fit, Finer: RAM swap level {swap_level})"))
        if opts.get("plan_note"):
            reason = f"{opts['plan_note']} ({reason})"
    # Swap only the pyramid levels whose grid does not fit in VRAM at level 0.
    zero = gpu_elastic_memory(0, tier, opts, masked, 0)
    one = gpu_elastic_memory(1_000_000, tier, opts, masked, 0)
    slope = max(1e-9, (one["vram_optimization"] - zero["vram_optimization"]) / 1e6)
    swap_min_voxels = int(max(0, budget_bytes - zero["vram_optimization"]) / slope) if swap_level else None

    planned = zoomed_shape(shape, factor)
    planned_spacing = [float(sp) / factor for sp in spacing] if spacing is not None else None
    need = sol["need"]
    cap = opts.get("max_registration_voxels")
    plan = {
        "tier": tier,
        "tier_label": TIER_LABELS[tier],
        "use_fused_kernels": bool(use_fused),
        "fused_kernels_requested": requested,
        "fused_used": bool(use_fused),
        "fused_skipped_reason": fused_skipped_reason,
        "masked": bool(masked),
        "fused_ops": _fused_status_summary(status),
        "cc_implementation": (("fused" if use_fused else "slab") if is_cc else None),
        "registration_grid": list(shape),
        "optimization_grid": list(planned),
        "optimization_shrink": round(float(factor), 6),
        "optimization_voxel_size": planned_spacing,
        "downscale_to_fit": downscale,
        "downscale_swap_level": int(opts.get("downscale_swap_level", 0) or 0) if downscale else None,
        "mode": sol["mode"],
        "swap_level": swap_level,
        "swap_min_voxels": swap_min_voxels,
        "voxel_cap": cap if downscale else None,
        "need_gb": round(need["vram"] / gb, 2),
        "planned_need_gb": round(need["vram"] / gb, 2),
        "need_vram_parts_gb": {"optimization": round(need["vram_optimization"] / gb, 2),
                               "warp_export": round(need["vram_export"] / gb, 2)},
        "need_ram_gb": round(need["ram"] / gb, 1),
        "need_pinned_gb": round(need["pinned"] / gb, 1),
        "free_vram_gb": round(free_bytes / gb, 2),
        "total_vram_gb": None if not total_bytes else round(total_bytes / gb, 2),
        "budget_gb": round(budget_bytes / gb, 2),
        "reserve_gb": round(VRAM_RESERVE_BYTES / gb, 2),
        "available_ram_gb": figures["available_ram_gb"],
        "budget_ram_gb": figures["budget_ram_gb"],
        "levels_tried": figures["levels_tried"],
        "memory_model": GPU_MEMORY_MODEL.get("fitted"),
        "decision": reason,
        "planned_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    log(scan_name,
        f"batch plan: {plan['tier_label']}; {sol['mode']}; grid {shape} -> {tuple(planned)} (shrink {factor:.3f}, "
        f"swap level {swap_level}, {reason}); need {plan['need_gb']} GB GPU of {plan['budget_gb']} GB "
        f"(free {plan['free_vram_gb']} - {plan['reserve_gb']} reserve), RAM {plan['need_ram_gb']} GB of "
        f"{plan['budget_ram_gb']} GB")
    return plan


# ---------------------------------------------------------------------------
# Recommendation before the run (elastic menu, GET/POST /gpu-elastic-plan-preview/)
# ---------------------------------------------------------------------------

# Rough wall-clock seconds per million optimization voxels and subject (SyN, CC, the
# default pyramid, affine initialization included, warp export included; ITK inversion
# and file I/O excluded). Measured 2026-11-27 on an RTX 5070 Ti at 62 M voxels:
# fused ~70 s (Aurora batch, n=18: 26-45 s optimization + 32-51 s export), lean ~85 s
# (benchmark 48 s + 23 s, plus affine). Other GPUs scale roughly with memory bandwidth.
SECONDS_PER_MVOXEL = {TIER_LEAN: 1.4, TIER_FUSED: 1.1}

# Default of "Faster GPU kernels" (use_fused_kernels null = automatic) for CC runs
# when the fused kernels are installed and pass the self-test. ONE switch: False restores the
# lean default (then fused only for the Speed priority or when full resolution only fits with
# them). True since 2026-12-01 (owner's decision), after the PR #117 gradient fix made the
# fused path as smooth and accurate as the lean path at 2-3.6x the speed (21 pairs; see
# run_gpu_elastic_registration). Masked runs use them too since 2026-12-03 (masked_fused_supported:
# the same fix also repaired the masked fused CC, which had stalled one-sided since 2026-11-27;
# subject 135: NCC 0.920 / surface 0.016 mm / SD log|J| 0.107 vs lean masked 0.908 / 0.019 / 0.277).
FUSED_KERNELS_DEFAULT_ON = True

# Precedence switches (easy to flip if the owner decides otherwise):
# "Accuracy" priority prefers the reference CC implementation (lean slab CC: the same
# formula as FireANTs' standard CC) over the fused CC (a different implementation).
ACCURACY_PREFERS_REFERENCE_CC = True


def _evaluate_config(shape, spacing, opts, tier, masked, vram_budget, ram_budget=None, pinned_budget=None):
    """
    The plan one choice would get (solve_gpu_elastic_plan), in GB, for the menu: status ("ok",
    "full_resolution_impossible", "too_small"), mode, RAM swap level, shrink, voxel size, grid
    and the predicted GPU / RAM need. Downscale on/off comes from ``opts``.
    """
    gb = 1024 ** 3
    sol = solve_gpu_elastic_plan(shape, opts, masked, tier, vram_budget, ram_budget, pinned_budget)
    factor = sol.get("factor")
    grid = None if factor is None else list(zoomed_shape(shape, factor))
    need = sol["need"]
    full = gpu_elastic_memory(int(np.prod(shape)), tier, opts, masked, 0)
    return {
        "tier": tier,
        "masked": bool(masked),
        "status": sol["status"],
        "mode": sol["mode"],
        "limited_by": sol.get("limited_by"),
        "swap_level": sol.get("swap_level"),
        "fits": sol["status"] == "ok",
        "downscale_factor": None if factor is None else round(float(factor), 4),
        "grid": grid,
        "voxel_size": None if (factor is None or factor >= 0.999 or spacing is None) else
        [round(float(sp) / factor, 6) for sp in spacing],
        "need_gb": round(need["vram"] / gb, 2),
        "need_ram_gb": round(need["ram"] / gb, 1),
        "need_gb_full_in_vram": round(full["vram"] / gb, 2),
        # Full resolution at the deepest RAM swap level (its smallest GPU need), for the menu's
        # "Original: ... (full resolution doesn't fit: needs X GB)" line in Downscale mode.
        "need_gb_full_deepest": round(gpu_elastic_memory(
            int(np.prod(shape)), tier, opts, masked,
            MAX_SWAP_LEVEL if opts.get("deformation_type", "compositive") == "compositive" else 0)["vram"] / gb, 2),
        "levels_tried": [{"swap_level": t["swap_level"], "vram_gb": round(t["vram"] / gb, 2),
                          "ram_gb": round(t["ram"] / gb, 1), "fits_vram": t["fits_vram"], "fits_ram": t["fits_ram"]}
                         for t in sol["levels_tried"]],
        # Downscale mode's Fastest / Finer choices (only listed when Downscale is on).
        "downscale_swap_level": int(opts.get("downscale_swap_level", 0) or 0) if opts.get("downscale_to_fit") else None,
        "downscale_choices": (downscale_choices(shape, spacing, opts, masked, tier, vram_budget, ram_budget,
                                                pinned_budget) if opts.get("downscale_to_fit") else []),
    }


def recommend_gpu_elastic_settings(grid_shape, spacing, opts, device, mask_needed=None, priority=None,
                                   current=None):
    """
    Recommended "Use mask" and "Faster GPU kernels" for a FireANTs batch, computed before
    anything runs, plus the plan (solve_gpu_elastic_plan) for the recommended and the current
    switches. Precedence:

      1. the scientific choice: Use mask = ``mask_needed`` (the elastic questionnaire;
         None = keep the current choice);
      2. fused kernels when the self-test passed and the similarity is CC, with or without
         a mask (masked since 2026-12-03 when masked_fused_supported())
         (FUSED_KERNELS_DEFAULT_ON, else only for the Speed priority);
      3. resolution (2026-12-01, owner's rule): "Downscale to fit" is never recommended or
         switched on automatically. With it off the run is full resolution, in GPU memory or
         with RAM swap; when even the deepest swap level does not fit, the preview says so and
         the menu offers to turn Downscale on. With it on, the minimal shrink that fits in GPU
         memory without swap.

    ``current`` ({use_mask, use_fused_kernels, downscale_to_fit}) gets its own plan, which the
    menu line describes. Read-only.
    """
    gb = 1024 ** 3
    shape = tuple(int(n) for n in grid_shape)
    available, status = fused_kernels_available(device)
    free_bytes, total_bytes = gpu_free_vram(device)
    budget = max(0, int(free_bytes or 0) - VRAM_RESERVE_BYTES)
    ram_avail, ram_budget, pinned_budget = host_ram_budget()
    is_cc = opts.get("loss_type", "cc") == "cc"
    current = dict(current or {})
    reasons = []

    # 1. Mask: the questionnaire decides.
    if mask_needed is None:
        use_mask = bool(current.get("use_mask", False))
        reasons.append("Use mask: kept as set (the questionnaire did not decide it).")
    else:
        use_mask = bool(mask_needed)
        reasons.append("Use mask on: the scans contain structures to ignore." if use_mask else
                       "Use mask off: nothing in the scans needs to be ignored.")

    # 2. Fused kernels.
    use_fused = False
    mask_fused_ok = masked_fused_supported()   # 2026-12-03: masked fused with the gradient fix
    if not available:
        reasons.append(f"Faster GPU kernels not available here ({status.get('reason')}).")
    elif use_mask and not mask_fused_ok:
        reasons.append("Faster GPU kernels off: their masked cross-correlation needs the gradient fix, "
                       "which cannot be applied to this FireANTs installation.")
    elif not is_cc:
        reasons.append("Faster GPU kernels off: they were validated for the CC similarity only.")
    elif FUSED_KERNELS_DEFAULT_ON or priority == "speed":
        use_fused = True
        reasons.append("Faster GPU kernels on: about 2-3x faster and lighter on GPU memory, with the same "
                       "smoothness and accuracy as the standard path.")
    else:
        reasons.append("Faster GPU kernels off (FUSED_KERNELS_DEFAULT_ON is False): the standard path is the "
                       "default; choose the Speed priority for the faster kernels.")

    def tier_of(fused, masked):
        return TIER_FUSED if (fused and available and (not masked or mask_fused_ok)) else TIER_LEAN

    # 3. Resolution: the recommended switches keep Downscale as the user set it (default off).
    rec_down = bool(current.get("downscale_to_fit", False))
    rec_opts = dict(opts, downscale_to_fit=rec_down)
    chosen = _evaluate_config(shape, spacing, rec_opts, tier_of(use_fused, use_mask), use_mask, budget,
                              ram_budget, pinned_budget)
    if chosen["status"] == "ok" and chosen["mode"] == "full_resolution":
        reasons.append("Full resolution fits in GPU memory." if not chosen["swap_level"] else
                       f"Full resolution needs part of the work in RAM (swap level {chosen['swap_level']}).")
    elif chosen["status"] == "full_resolution_impossible":
        reasons.append("Full resolution isn't possible with the available GPU and RAM memory; turn on Downscale "
                       "to fit to run on a coarser grid.")
    elif chosen["status"] == "ok" and chosen["voxel_size"]:
        reasons.append(f"Downscale to fit is on: one voxel size of {chosen['voxel_size'][0] * 1000:.1f} µm for every "
                       f"scan, in GPU memory without RAM swap.")

    current_eval = None
    if current:
        c_mask = bool(current.get("use_mask", use_mask))
        c_fused = (bool(current.get("use_fused_kernels", use_fused)) and available
                   and (not c_mask or mask_fused_ok))
        c_down = bool(current.get("downscale_to_fit", False))
        c_level = int(current.get("downscale_swap_level", opts.get("downscale_swap_level", 0)) or 0)
        cfg = _evaluate_config(shape, spacing, dict(opts, downscale_to_fit=c_down, downscale_swap_level=c_level),
                               tier_of(c_fused, c_mask), c_mask,
                               budget, ram_budget, pinned_budget)
        current_eval = dict(cfg, use_mask=c_mask, use_fused_kernels=c_fused, downscale_to_fit=c_down)
        # Does full resolution fit in GPU memory as is (swap level 0, same mask / kernels)?
        # Then Downscale to fit would change nothing (solve_gpu_elastic_plan keeps factor 1.0),
        # so the menu greys it out (2026-12-14). Evaluated with Downscale off whatever its
        # switch, so the answer does not depend on the switch it controls.
        full_cfg = cfg if not c_down else _evaluate_config(
            shape, spacing, dict(opts, downscale_to_fit=False), tier_of(c_fused, c_mask), c_mask,
            budget, ram_budget, pinned_budget)
        current_eval["full_resolution_fits_gpu"] = bool(
            full_cfg["status"] == "ok" and full_cfg["mode"] == "full_resolution"
            and not full_cfg["swap_level"])

    return {
        "recommended": {"use_mask": use_mask, "use_fused_kernels": use_fused, "downscale_to_fit": rec_down},
        "reasons": reasons,
        "predicted": dict(chosen, est_seconds_per_subject=int(round(
            SECONDS_PER_MVOXEL[chosen["tier"]] * (np.prod(chosen["grid"]) if chosen["grid"] else 0) / 1e6))),
        "current": current_eval,
        "registration_grid": list(shape),
        "registration_voxel_size": None if spacing is None else [float(sp) for sp in spacing],
        "free_vram_gb": None if not free_bytes else round(free_bytes / gb, 2),
        "total_vram_gb": None if not total_bytes else round(total_bytes / gb, 2),
        "budget_gb": round(budget / gb, 2),
        "reserve_gb": round(VRAM_RESERVE_BYTES / gb, 2),
        "available_ram_gb": None if ram_avail is None else round(ram_avail / gb, 1),
        "budget_ram_gb": None if ram_budget is None else round(ram_budget / gb, 1),
        "max_swap_level": MAX_SWAP_LEVEL,
        "fused_ops": _fused_status_summary(status),
        "fused_available": bool(available),
        "priority": priority,
        "mask_needed": mask_needed,
        "rules": {"fused_kernels_default_on": FUSED_KERNELS_DEFAULT_ON,
                  "downscale_only_by_user": True,
                  "accuracy_prefers_reference_cc": ACCURACY_PREFERS_REFERENCE_CC},
        "computed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def shrink_ants_image(ants_image, factor, is_mask=False):
    """
    Zoom an ANTs image by ``factor`` with the view's shrink convention
    (scipy zoom grid_mode=True, spacing / factor, origin and direction kept),
    so the physical FOV is unchanged.
    """
    import ants
    from scipy.ndimage import zoom

    if ants_image is None or factor >= 0.999:
        return ants_image
    arr = ants_image.numpy()
    if is_mask:
        out = zoom(arr.astype(np.float32), factor, order=0, mode="nearest", grid_mode=True)
    else:
        out = zoom(arr.astype(np.float32), factor, order=1, grid_mode=True)
    spacing = tuple(float(s) / float(factor) for s in ants_image.spacing)
    return ants.from_numpy(
        out.astype(np.float32),
        spacing=spacing,
        origin=ants_image.origin,
        direction=ants_image.direction,
    )


def ants_to_fireants_image(ants_image, device, minus1_to_unit=False):
    """ANTs image → FireANTs Image (array [1, 1, Z, Y, X]) through a temp NIfTI."""
    from .gpuRigid import _ants_to_fireants_image

    return _ants_to_fireants_image(ants_image, device=device, shift_minus1_to_unit=minus1_to_unit)


def attach_mask_channel(image, mask_ants, device):
    """
    Append a mask as the last channel (FireANTs masked-loss convention).
    ``mask_ants`` None → an all-ones mask, so only the other image's ROI counts
    (the view's ``reference_mask_only`` behaviour: fixed ROI only).
    """
    from fireants.io.imagemask import apply_mask_to_image, generate_image_mask_allones

    if mask_ants is not None:
        mask_image = ants_to_fireants_image(mask_ants, device)
        mask_image.array.clamp_(0.0, 1.0)
    else:
        mask_image = generate_image_mask_allones(image)
    return apply_mask_to_image(image, mask_image, optimize_memory=True)


def _otsu_threshold_torch(x, bins=256):
    """Otsu threshold of a (CPU) tensor: the reference foreground for ProgressLoss's display value."""
    import torch
    lo, hi = float(x.min()), float(x.max())
    if hi <= lo:
        return hi
    hist = torch.histc(x.flatten(), bins=bins, min=lo, max=hi).double()
    centers = torch.linspace(lo, hi, bins, dtype=torch.float64)
    w0 = torch.cumsum(hist, 0)
    w1 = w0[-1] - w0
    m0 = torch.cumsum(hist * centers, 0) / w0.clamp_min(1e-12)
    m1 = (torch.sum(hist * centers) - torch.cumsum(hist * centers, 0)) / w1.clamp_min(1e-12)
    between = w0 * w1 * (m0 - m1) ** 2
    return float(centers[int(torch.argmax(between))])


class ProgressLoss:
    """
    Wraps a FireANTs loss to report live progress (FireANTs has no callback).

    FireANTs calls ``set_current_scale_and_iterations(scale, iters)`` on its loss at
    the start of each level and the loss once per iteration, so counting calls gives
    the level / iteration state the ANTs worker reports for ANTs runs. The state
    dict has the antsWorker progress keys (fraction, level, levels, iteration,
    iterations, metric, value), so the view's progress callback is reused unchanged.
    Level weights follow antsWorker.schedule_work (iterations / scale^3).

    ``foreground_similarity`` (unmasked CC runs): the optimized loss averages the local
    correlation over the whole box, where the flat empty background scores ~0, so a good
    registration reads a few percent. For the live display only, the reported value is then
    the same quantity (local r^2, FireANTs' unsigned CC, box window of ``kernel_size``)
    averaged over the reference foreground (Otsu on the reference, like the elastic quality
    scores that use the reference foreground). It is computed on a copy pooled to at most
    FOREGROUND_SIMILARITY_MAX_VOXELS voxels and on the CPU, so it adds no GPU memory beyond
    that small copy and never touches the optimization. ``level_log`` keeps the loss itself.
    """

    FOREGROUND_SIMILARITY_MAX_VOXELS = 1_000_000

    def __init__(self, inner, scales, iterations, progress=None, metric="CC", report_every=5,
                 foreground_similarity=False, kernel_size=5):
        import torch

        self.inner = inner
        self.scales = [int(s) for s in scales]
        self.iterations = [int(i) for i in iterations]
        self.progress = progress
        self.metric = metric
        self.report_every = max(1, int(report_every))
        work = [i / float(max(1, s)) ** 3 for s, i in zip(self.scales, self.iterations)]
        total = sum(work) or 1.0
        self._level_start = np.concatenate([[0.0], np.cumsum(work)[:-1]]) / total
        self._level_span = np.asarray(work) / total
        self._level = -1
        self._iteration = 0
        self.last_value = None
        self.level_log = []  # per level: scale, iterations run, final loss
        self._torch = torch
        self.foreground_similarity = bool(foreground_similarity)
        self.kernel_size = max(1, int(kernel_size))
        self._foreground_cache = {}  # pooled shape -> reference foreground (CPU bool)

    # FireANTs looks these up with hasattr on its loss_fn.
    def set_current_scale_and_iterations(self, scale, iters):
        self._close_level()
        self._level = self.scales.index(int(scale)) if int(scale) in self.scales else self._level + 1
        self._iteration = 0
        if hasattr(self.inner, "set_current_scale_and_iterations"):
            self.inner.set_current_scale_and_iterations(scale, iters)

    def _close_level(self):
        if self._level >= 0:
            self.level_log.append({
                "scale": self.scales[self._level],
                "iterations_run": int(self._iteration),
                "iterations_max": self.iterations[self._level],
                "final_loss": None if self.last_value is None else float(self.last_value),
            })

    def finish(self):
        self._close_level()
        self._level = -1

    def __call__(self, *args, **kwargs):
        loss = self.inner(*args, **kwargs)
        self._iteration += 1
        if self._iteration % self.report_every == 0 or self._iteration == 1:
            try:
                value = float(loss.detach().item())
            except Exception:  # noqa: BLE001
                value = None
            self.last_value = value
        if self.progress is not None and (self._iteration % self.report_every == 0 or self._iteration == 1):
            value = self.last_value
            foreground = False
            if self.foreground_similarity and len(args) >= 2:
                fg_value = self._foreground_value(args[0], args[1])
                if fg_value is not None:
                    value, foreground = fg_value, True
            lvl = max(0, self._level)
            iters = self.iterations[lvl] if lvl < len(self.iterations) else 1
            within = min(1.0, self._iteration / float(max(1, iters)))
            self.progress({
                "fraction": float(self._level_start[lvl] + self._level_span[lvl] * within),
                "level": lvl + 1,
                "levels": len(self.scales),
                "iteration": int(self._iteration),
                "iterations": int(iters),
                "metric": self.metric,
                "value": value,
                # True: value is the foreground similarity (see the class docstring).
                "foreground": foreground,
            })
        return loss

    def _foreground_value(self, pred, target):
        """-(mean local r^2 inside the reference foreground), or None if it cannot be computed."""
        torch = self._torch
        F = torch.nn.functional
        try:
            with torch.no_grad():
                p = pred.detach()[:, :1].float()
                t = target.detach()[:, :1].float()
                if p.dim() != 5 or p.shape != t.shape:
                    return None
                numel = int(np.prod(p.shape[2:]))
                k = int(np.ceil((numel / float(self.FOREGROUND_SIMILARITY_MAX_VOXELS)) ** (1.0 / 3.0)))
                if k > 1:
                    p = F.avg_pool3d(p, k, stride=k, ceil_mode=True)
                    t = F.avg_pool3d(t, k, stride=k, ceil_mode=True)
                p = p.cpu()
                t = t.cpu()
                key = tuple(t.shape)
                fg = self._foreground_cache.get(key)
                if fg is None:
                    fg = t > _otsu_threshold_torch(t)
                    self._foreground_cache = {key: fg}
                if int(fg.sum()) == 0:
                    return None
                ks = self.kernel_size
                pad = ks // 2

                def local_mean(x):
                    return F.avg_pool3d(x, ks, stride=1, padding=pad, count_include_pad=False)

                mp, mt = local_mean(p), local_mean(t)
                cross = local_mean(p * t) - mp * mt
                var_p = (local_mean(p * p) - mp * mp).clamp_min(1e-5)
                var_t = (local_mean(t * t) - mt * mt).clamp_min(1e-5)
                r2 = (cross * cross / (var_p * var_t)).clamp(0.0, 1.0)
                return -float(r2[fg].mean())
        except Exception:  # noqa: BLE001 - display only, never break the registration
            return None

    def __getattr__(self, name):
        # Anything else FireANTs may query on its loss goes to the wrapped loss.
        return getattr(self.inner, name)


def jacobian_statistics(field_path, mask_path=None, slab=32):
    """
    Regularity of an ANTs displacement field u (x → x + u(x), physical mm):
    det J of I + grad u on its own grid. Returns folding fraction (det J <= 0),
    min det J and the standard deviation of log det J over voxels with det J > 0
    (SDlogJ, the regularity measure of Wang et al. 2025 and Learn2Reg).

    Computed in slabs of `slab` planes along the first axis with a one-plane halo,
    so the central differences (np.gradient) inside every slab are exactly those of
    the whole volume and only the field itself (3 float32 per voxel) is held in full.
    A full-resolution Aurora warp (~134 M voxels) needed ~12.6 GB when the nine
    gradient volumes were built at once; per slab they are a few hundred MB.
    SDlogJ is accumulated as float64 sums (population SD, as numpy .std()).
    """
    import nibabel as nib

    img = nib.load(field_path)
    u = np.asarray(img.dataobj, dtype=np.float32)
    if u.ndim == 5:
        u = u[:, :, :, 0, :]
    # ITK/ANTs store the vectors in LPS physical coordinates; NIfTI affines are RAS.
    # Index→physical (LPS) matrix A = diag(-1, -1, 1) @ affine[:3, :3]; the spatial
    # derivative is d u / d p = (d u / d index) @ inv(A).
    a_lps = np.diag([-1.0, -1.0, 1.0]) @ np.asarray(img.affine, dtype=np.float64)[:3, :3]
    a_inv = np.linalg.inv(a_lps).astype(np.float32)
    n0 = u.shape[0]
    slab = max(1, int(slab))
    total = positive_count = 0
    det_min, det_max = np.inf, -np.inf
    log_sum = log_sq_sum = 0.0
    for z0 in range(0, n0, slab):
        z1 = min(n0, z0 + slab)
        # One-plane halo on each interior side; at the volume ends np.gradient falls
        # back to one-sided differences exactly as on the whole volume.
        h0, h1 = max(0, z0 - 1), min(n0, z1 + 1)
        block = u[h0:h1]
        keep = slice(z0 - h0, z0 - h0 + (z1 - z0))
        grads = []
        for c in range(3):
            if block.shape[0] > 1:
                g_idx = np.gradient(block[..., c])  # d u_c / d index_k, k = 0, 1, 2
            else:  # single-plane volume: no derivative along axis 0
                g_rest = np.gradient(block[0, ..., c])
                g_idx = [np.zeros_like(block[..., c])] + [g[np.newaxis] for g in g_rest]
            g_idx = [g[keep] for g in g_idx]
            grads.append([sum(g_idx[k] * a_inv[k, j] for k in range(3)) for j in range(3)])
            del g_idx
        # J[i][j] = delta_ij + d u_i / d p_j
        j = [[grads[i][k] + (1.0 if i == k else 0.0) for k in range(3)] for i in range(3)]
        det = (
            j[0][0] * (j[1][1] * j[2][2] - j[1][2] * j[2][1])
            - j[0][1] * (j[1][0] * j[2][2] - j[1][2] * j[2][0])
            + j[0][2] * (j[1][0] * j[2][1] - j[1][1] * j[2][0])
        ).astype(np.float64)
        del grads, j
        total += det.size
        det_min = min(det_min, float(det.min()))
        det_max = max(det_max, float(det.max()))
        pos = det[det > 0]
        positive_count += pos.size
        if pos.size:
            log_det = np.log(pos)
            log_sum += float(log_det.sum())
            log_sq_sum += float(np.square(log_det).sum())
        del det, pos
    grid_shape = [int(n) for n in u.shape[:3]]
    del u
    if positive_count:
        mean = log_sum / positive_count
        sd_log = float(np.sqrt(max(0.0, log_sq_sum / positive_count - mean * mean)))
    else:
        sd_log = 0.0
    return {
        "folding_fraction": float(1.0 - positive_count / max(total, 1)),
        "min_jacobian": float(det_min),
        "max_jacobian": float(det_max),
        "sd_log_jacobian": sd_log,
        "grid_shape": grid_shape,
    }


def invert_warp_itk(fwd_path, inv_path):
    """
    Inverse displacement field with ITK fixed-point inversion
    (``ants.invert_displacement_field``), initial estimate -u.
    """
    import ants

    fwd = ants.image_read(fwd_path)
    init = fwd * -1.0
    inv = ants.invert_displacement_field(fwd, init)
    ants.image_write(inv, inv_path)
    return inv_path


def new_run_dir():
    """
    Temp run folder for this registration's warps, named like an antsWorker run
    folder so antsWorker.remove_temp_outputs (the view's per-subject cleanup and
    the @temp_scoped safety net) removes it as a whole.
    """
    from . import antsWorker

    # The engine's pid in the name (antsWorker._RUN_DIR_PREFIX, fix 2026-12-01): without it,
    # antsWorker.sweep_stale_temp (run at every CPU ANTs registration and project open) took
    # this folder for an old-style one and removed it while still empty, i.e. for the whole
    # optimization and warp export; the warp write then failed ("nifti library failed to
    # write image", seen after a 40-minute CPU export fallback).
    run_dir = tempfile.mkdtemp(prefix=antsWorker._RUN_DIR_PREFIX + "gpu-elastic-")
    antsWorker.track_temp_output(run_dir)
    return run_dir


def fireants_version():
    try:
        import fireants

        return getattr(fireants, "__version__", None) or _dist_version("fireants")
    except Exception:  # noqa: BLE001
        return None


def _dist_version(name):
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:  # noqa: BLE001
        return None


def gpu_compute_record(device, seconds, grid_ant, precision="float32", extra=None):
    """
    Per-scan compute record (subject JSON ``elastic_compute``), the GPU analogue of
    antsWorker.summarize_runs. ``ants_seconds`` keeps the key the Scientific Report
    already reads for wall-clock time; ``gpu_peak_vram_gb`` is the PyTorch peak.
    """
    import torch

    from . import antsWorker

    peak_vram = None
    try:
        if torch.device(device).type == "cuda":
            peak_vram = round(torch.cuda.max_memory_allocated(device) / 1024 ** 3, 3)
    except Exception:  # noqa: BLE001
        pass
    record = {
        "engine": ENGINE_LABEL,
        "ants_seconds": round(float(seconds), 1),
        "ants_peak_ram_gb": None,
        "gpu_peak_vram_gb": peak_vram,
        "passes": 1,
        "measured": "GPU registration in the Aurora engine: wall-clock time of the "
                    "optimization and warp export, and PyTorch's peak allocated GPU memory "
                    "(excludes Aurora's own image loading and saving)",
        "machine": antsWorker.machine_summary(),
        "compute": compute_provenance(device, precision),
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    try:
        record["grid_shape"] = [int(n) for n in grid_ant.shape]
        record["grid_spacing"] = [float(n) for n in grid_ant.spacing]
    except Exception:  # noqa: BLE001
        pass
    if extra:
        record.update(extra)
    return record


def is_oom(exc):
    from .torchCompute import is_cuda_memory_error

    return is_cuda_memory_error(exc)


def oom_memory_breakdown(exc, device):
    """
    Who held the GPU when an optimization ran out of memory (2026-12-07), as figures in GB and
    one short ``text``: this engine's PyTorch allocated / reserved memory and its peak, the
    engine's total use including non-PyTorch memory (CUDA context, kernel modules; parsed from
    PyTorch's own error text, "this process has X GiB memory in use"), and the rest of the
    device's used memory, i.e. other programs (desktop, browser 3D views, other GPU jobs).

    Why: the OOM text was cut to 160 characters, which dropped exactly the clause that tells an
    engine-side excess from another program growing after planning. papps2 brach_12 -> brach_11
    (2026-12-07, Downscale Finer, 659x381x469, planned 12.08 of 12.09 GB) ran out in pass 2 in
    the engine; the same run reproduced in its own process (bench
    fireants_fullres_bench_20261127/realrun_papps2_20261207) completed both passes with an
    optimization peak of 10.98 GB allocated / 11.98 GB reserved (plan 12.08) and at most
    14.45 of 15.45 GB used on the whole device, so the plan held and the missing ~1.3 GB was
    outside the planned registration. Must be called inside the except block, before the failed
    step's tensors are released. Diagnostics only; never raises.
    """
    import re

    gb = 1024 ** 3
    out = {"allocated_gb": None, "reserved_gb": None, "peak_allocated_gb": None, "engine_total_gb": None,
           "device_used_gb": None, "device_total_gb": None, "other_programs_gb": None, "text": ""}
    try:
        import torch

        from .torchCompute import cuda_free_and_total_bytes

        out["allocated_gb"] = round(torch.cuda.memory_allocated(device) / gb, 2)
        out["reserved_gb"] = round(torch.cuda.memory_reserved(device) / gb, 2)
        out["peak_allocated_gb"] = round(torch.cuda.max_memory_allocated(device) / gb, 2)
        info = cuda_free_and_total_bytes(device)
        if info is not None:
            out["device_used_gb"] = round((info[1] - info[0]) / gb, 2)
            out["device_total_gb"] = round(info[1] / gb, 2)
        m = re.search(r"this process has ([\d.]+) (GiB|MiB)", str(exc))
        if m:
            out["engine_total_gb"] = round(float(m.group(1)) / (1024.0 if m.group(2) == "MiB" else 1.0), 2)
        engine = out["engine_total_gb"] if out["engine_total_gb"] is not None else out["reserved_gb"]
        if out["device_used_gb"] is not None and engine is not None:
            out["other_programs_gb"] = round(max(0.0, out["device_used_gb"] - engine), 2)
        parts = [f"engine: PyTorch allocated {out['allocated_gb']} GB, reserved {out['reserved_gb']} GB, "
                 f"peak {out['peak_allocated_gb']} GB"]
        if out["engine_total_gb"] is not None:
            parts.append(f"engine total {out['engine_total_gb']} GB")
        if out["device_used_gb"] is not None:
            parts.append(f"GPU used {out['device_used_gb']} of {out['device_total_gb']} GB")
        if out["other_programs_gb"] is not None:
            parts.append(f"other programs about {out['other_programs_gb']} GB")
        out["text"] = "; ".join(parts)
    except Exception:  # noqa: BLE001 - diagnostics only
        pass
    return out


# ---------------------------------------------------------------------------
# FireANTs elastic
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Local CC: no reward for flat windows (2026-12-03)
# ---------------------------------------------------------------------------
# FireANTs' local normalized cross-correlation (losses.cc, the fused fusedcc and Aurora's slab
# copy alike) scores each window as
#     ncc = (cross^2 + smooth_nr) / (var_fixed * var_moving + smooth_dr)
# with smooth_nr = smooth_dr = 1e-5 and both variances clamped at smooth_dr. Where the warped
# moving window is flat (zero background, the zero padding outside its field of view, or
# anatomy squeezed out of the window) cross = 0 and var_moving = smooth_dr, so
#     ncc = 1 / (1 + var_fixed)
# which is close to the perfect score 1 wherever the fixed window is smooth. Making the moving
# image flat is therefore rewarded, and the global optimum of an unmasked CC registration is to
# shrink the moving image into the background. Autopsy of the embryo heads batch of 2026-12-03
# (MusMorph embryo_heads_aligned, 5 of 8 subjects squeezed, elastic Dice 0.23-0.79): the CC
# landscape decreased monotonically with shrinking for every subject (coarse level, isotropic
# scale 1 -> 3: loss -0.87 -> -0.98, also inside the fixed foreground), and the affine
# initialization ran into it whenever no local minimum held it near identity (det 1.6-5.8,
# i.e. the moving scan shrunk 1.2-1.8x per axis, fused and lean paths alike), which SyN then
# could not undo. With smooth_nr = 0 (the ANTs convention: a window where either image is flat
# scores 0, as dinoElastic.lncc_squared already does) the same affine runs gave det 0.60-0.86,
# matching the measured foreground volume ratios (e.g. 0.59 for Z_Ctr_4_Eby_2), and the subjects
# that had registered well were unchanged (det 1.010 -> 1.005). smooth_dr is kept, so no window
# divides by zero. Scripts: the thread's scratch folder (affine_probe.py, landscape.py).
CC_SMOOTH_NR = 0.0


def cc_loss_params(loss_type):
    """
    FireANTs ``loss_params`` for a ``loss_type`` of the registration classes: the numerator
    stabilizer above for the CC losses ("cc", "fusedcc", masked or not), nothing otherwise.
    A new dict per call (FireANTs writes ``masked`` into the dict it is given).
    """
    base = str(loss_type).replace("masked_", "")
    return {"smooth_nr": CC_SMOOTH_NR} if base in ("cc", "fusedcc") else {}


def affine_summary(matrix):
    """
    Determinant and singular values of the linear part of a FireANTs affine ([1, 4, 4] or
    [1, 3, 4], fixed -> moving physical coordinates). det > 1 means the moving scan is drawn
    smaller in the warped result, det < 1 larger. For the provenance and the log.
    """
    if matrix is None:
        return None
    a = np.asarray(matrix.detach().cpu().numpy() if hasattr(matrix, "detach") else matrix,
                   dtype=np.float64).reshape(-1, matrix.shape[-2], matrix.shape[-1])[0][:3, :3]
    sv = np.linalg.svd(a, compute_uv=False)
    return {"det": round(float(np.linalg.det(a)), 4),
            "singular_values": [round(float(s), 4) for s in sv]}


# ---------------------------------------------------------------------------
# Affine initialization: global correlation, field-of-view units, no mask (2026-12-07)
# ---------------------------------------------------------------------------
# Until 2026-12-07 the FireANTs affine initialization used the run's similarity (local CC,
# masked when "Use mask" was on) in FireANTs' physical units. Benchmark of that day (17 pairs,
# 4 projects: adult skull CT, human T1 MRI, embryo-head CT, papps2 CT; 17 affine / mask
# variants each, scored on the auto-benchmark pilot grid; ~/Documents/affine_init_bench_20261207/
# RESULTS.md) against the CPU ANTs affine (RegistrationTools.calculate_affine_transform_as_field:
# GC, unmasked):
#   * FireANTs' AffineRegistration optimizes the matrix in PHYSICAL units (translation in mm)
#     with one Adam learning rate. Adam moves each parameter by about lr per step, so with
#     affine_lr 3e-3 and 350 iterations the translation can travel only ~1 mm in total: ~20
#     voxels of a 0.05 mm skull, ~1 voxel of a 0.9 mm MRI. On human MRI the old affine stopped
#     5-13 mm (6-15 voxels) from the CPU ANTs affine and the final SyN lost up to 0.23 of the
#     quick score (worst with the mask). Changing only the similarity (GC, MI) did not help.
#   * Optimizing the SAME parameters in field-of-view units (FireANTs' own torch coordinates,
#     [-1, 1] across the fixed grid) with the same lr and iterations removes the scale
#     dependence. With global correlation (-r^2, the value of ANTs' GC metric) this reproduced
#     the CPU ANTs affine within ANTs' own run-to-run spread on every project (MRI 0.2-0.6 mm vs
#     0.08-0.24 mm between two CPU runs; CT 0.01-0.17 mm), in ~0.2 s instead of 6-8 s, and the
#     final FireANTs SyN matched the SyN started from the CPU affine (paired median quick
#     -0.0006 unmasked, +0.0001 masked).
#   * Masking the affine never helped, on either engine (CPU ANTs GC with the mask vs without:
#     median -0.0035, 4 wins / 4 ties / 9 losses). The CPU path never masks its affine; "Use
#     mask" acts on the SyN. The affine therefore always runs unmasked; the SyN mask is
#     unchanged and still follows "Use mask".
# Known limit (same benchmark, not changed here): on the embryo-head project (large global scale
# differences, CPU ANTs affine det 0.64-1.14) every affine, CPU ANTs included, left the final
# FireANTs SyN below the SyN without an affine; there "Affine initialization" off is safer.
# MI runs keep a histogram metric (global MI) in the same units: GC assumes a linear intensity
# relation, which is exactly what an MI run says it does not have (not covered by the benchmark).
AFFINE_INIT_UNITS = "fov"         # recorded in the provenance (engine_result["affine_init"])
AFFINE_INIT_MASKED = False


def affine_init_metric(loss_type):
    """Similarity of the affine initialization for a run's loss_type: "GC" (CC and MSE runs,
    as the CPU ANTs affine), "MI" for MI runs (see above)."""
    return "MI" if str(loss_type) == "mi" else "GC"


def make_global_correlation_loss(image_channels_only):
    """
    Global correlation loss for FireANTs (loss_type "custom"): -r^2 with r the Pearson
    correlation of the warped moving and the fixed image over the whole fixed grid, i.e. the
    value of ITK's v4 correlation metric (ANTs "GC"). Called as loss(moved, fixed).
    No mask: every voxel counts, FireANTs' zero padding outside the moving field of view
    included, as FireANTs' own unmasked losses do.
    image_channels_only: the batches carry a mask as their LAST channel (attach_mask_channel,
    "Use mask" runs); that channel is ignored, so the affine stays unmasked.
    """
    import torch
    from torch import nn

    class GlobalCorrelationLoss(nn.Module):
        def forward(self, pred, target):
            if image_channels_only and pred.shape[1] > 1:
                pred, target = pred[:, :-1], target[:, :-1]
            dims = tuple(range(1, pred.dim()))
            dp = pred - pred.mean(dim=dims, keepdim=True)
            dt = target - target.mean(dim=dims, keepdim=True)
            sxy = (dp * dt).sum(dim=dims)
            sxx = (dp * dp).sum(dim=dims)
            syy = (dt * dt).sum(dim=dims)
            return -(sxy * sxy / (sxx * syy + 1e-12)).mean()

    return GlobalCorrelationLoss()


def _unmasked_global_mi():
    """FireANTs' global mutual information, unmasked (the MI runs' affine metric), evaluated
    in voxel chunks (gpuElasticLean.make_chunked_mi_loss, same value and gradient; 2026-12-17)."""
    from .gpuElasticLean import make_chunked_mi_loss

    return make_chunked_mi_loss(masked=False)


def _image_channels_loss(inner, image_channels_only):
    """loss(moved, fixed) on the image channels only: drops the mask channel that "Use mask"
    batches carry last (attach_mask_channel), so the affine stays unmasked."""
    from torch import nn

    class ImageChannelsLoss(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = inner

        def forward(self, pred, target):
            if image_channels_only and pred.shape[1] > 1:
                pred, target = pred[:, :-1], target[:, :-1]
            return self.inner(pred, target)

    return ImageChannelsLoss()


@contextlib.contextmanager
def field_of_view_units(fixed_batch, moving_batch):
    """
    Express both batches' physical coordinates in units of s = half the largest physical
    extent of the fixed grid (FireANTs' torch coordinates span [-1, 1] across the grid) for
    the duration of the block: torch2phy -> S^-1 torch2phy, phy2torch -> phy2torch S, with
    S = diag(s, s, s, 1). Yields (S, S^-1); an affine M' found inside maps back to millimetres
    as M = S M' S^-1. Only the two coordinate matrices are swapped (restored on exit); the
    voxels, spacing ratios and every other FireANTs setting are untouched.
    """
    import torch

    saved = [(b, b.torch2phy, b.phy2torch) for b in (fixed_batch, moving_batch)]
    t2p = fixed_batch.torch2phy
    s = float(torch.linalg.norm(t2p[0, :3, :3], dim=0).max())
    S = torch.eye(4, device=t2p.device, dtype=t2p.dtype)
    S[:3, :3] *= s
    S_inv = torch.linalg.inv(S)
    try:
        for b in (fixed_batch, moving_batch):
            b.torch2phy = (S_inv @ b.torch2phy).contiguous()
            b.phy2torch = (b.phy2torch @ S).contiguous()
        yield S, S_inv
    finally:
        for b, t2p_saved, p2t_saved in saved:
            b.torch2phy, b.phy2torch = t2p_saved, p2t_saved


def affine_init_record(matrix, loss_type):
    """engine_result["affine_init"]: the matrix summary plus how the affine was found
    (metric, mask, units; runs before 2026-12-07 have only det / singular values)."""
    summary = affine_summary(matrix)
    if summary is None:
        return None
    return {**summary, "metric": affine_init_metric(loss_type), "masked": AFFINE_INIT_MASKED,
            "units": AFFINE_INIT_UNITS}


def _run_affine_init(fixed_batch, moving_batch, opts, masked, scan_name=None, progress=None):
    """
    FireANTs AffineRegistration on the same pyramid; returns the [1, 4, 4] matrix (fixed ->
    moving physical coordinates, mm). Global correlation (MI for MI runs), field-of-view units,
    no mask: see the block comment above. masked: whether the batches carry a mask channel
    ("Use mask"); it is ignored by the affine (the SyN uses it).
    """
    import torch
    from fireants.registration.affine import AffineRegistration

    from .gpuRigid import _quiet_fireants_library_output

    scales, iters = active_levels(opts["scales"], opts["affine_iterations"])
    if not scales:
        return None
    metric = affine_init_metric(opts["loss_type"])
    with _quiet_fireants_library_output(scan_name), field_of_view_units(fixed_batch, moving_batch) as (S, S_inv):
        if metric == "GC":
            loss = make_global_correlation_loss(bool(masked))
        else:
            loss = _image_channels_loss(_unmasked_global_mi(), bool(masked))
        reg = AffineRegistration(
            scales, iters, fixed_batch, moving_batch,
            loss_type="custom",
            custom_loss=loss,
            optimizer="Adam",
            optimizer_lr=float(opts["affine_lr"]),
            cc_kernel_size=int(opts["cc_kernel_size"]),
            progress_bar=False,
            dtype=torch.float32,
        )
        reg.loss_fn = ProgressLoss(reg.loss_fn, scales, iters, progress, metric=metric)
        reg.optimize()
        matrix = (S @ reg.get_affine_matrix().detach() @ S_inv).contiguous()   # back to mm
    del reg
    torch.cuda.empty_cache()
    summary = affine_summary(matrix)
    log(scan_name, f"FireANTs affine initialization done ({metric}, field-of-view units, unmasked; "
                   f"{'/'.join(map(str, iters))} iterations), "
                   f"det {summary['det']}, singular values {summary['singular_values']}")
    return matrix


def _build_deformable(transform, scales, iterations, fixed_batch, moving_batch, opts, loss_type,
                      init_affine, custom_loss=None, displacement_reg=None, convergence=None):
    """SyNRegistration or GreedyRegistration with the Aurora option names."""
    import torch
    from fireants.registration.greedy import GreedyRegistration
    from fireants.registration.syn import SyNRegistration

    cls = SyNRegistration if transform == "syn" else GreedyRegistration
    kwargs = dict(
        scales=list(scales),
        iterations=list(iterations),
        fixed_images=fixed_batch,
        moving_images=moving_batch,
        loss_type=loss_type,
        deformation_type=opts.get("deformation_type", "compositive"),
        optimizer="Adam",
        optimizer_lr=float(opts["optimizer_lr"]),
        smooth_grad_sigma=float(opts["smooth_grad_sigma"]),
        smooth_warp_sigma=float(opts["smooth_warp_sigma"]),
        cc_kernel_size=int(opts.get("cc_kernel_size", 5)),
        progress_bar=False,
        dtype=torch.float32,
        init_affine=init_affine,
    )
    if custom_loss is not None:
        kwargs["custom_loss"] = custom_loss
    # FireANTs' own CC / fused CC: flat windows score 0 (see CC_SMOOTH_NR); the lean path's
    # slab CC gets the same value through make_slab_cc_loss, custom losses are untouched.
    loss_params = cc_loss_params(loss_type)
    if loss_params:
        kwargs["loss_params"] = loss_params
    if displacement_reg is not None:
        kwargs["displacement_reg"] = displacement_reg
    if convergence:
        # FireANTs stops a level when the slope of the last N losses is > -tolerance.
        kwargs["tolerance"], kwargs["max_tolerance_iters"] = convergence
    return cls(**kwargs)


def _export_syn_warp(reg, fixed_batch, moving_batch, fixed_g, fwd_path, device, scan_name, offload_events,
                     release_moving=False):
    """
    Write SyN's forward warp (ANTs format) with the lean export.

    1. ``detach_syn_warps``: the optimizer state is released and the forward warp
       parked in pinned host RAM (about 1 GB at 62 M voxels).
    2. ``compose_syn_warp`` on the GPU: inverse(rev) with the slab-checkpointed
       inverse-consistency operator, then fwd o inverse(rev).
    3. If that runs out of GPU memory: the identical composition on the CPU with
       FireANTs' own operator (exact; minutes instead of seconds).
    The composed field is then handed to FireANTs' ``save_as_ants_transforms`` in
    place of ``get_warp_parameters`` (same affine, same physical conversion).
    Returns (export_device, peak_alloc_gb or None).
    """
    import torch
    from fireants.io.image import BatchedImages

    from .gpuElasticLean import compose_syn_warp, detach_syn_warps, syn_affine_map
    from .gpuRigid import _quiet_fireants_library_output

    affine = syn_affine_map(reg, fixed_batch, moving_batch)
    fwd, rev = detach_syn_warps(reg, park_forward=True)
    if release_moving:
        # RAM swap level 2 (2026-12-01): the export reads only the moving image's geometry
        # (torch2phy / phy2torch, kept), never its voxels; release its GPU array (4 B/voxel,
        # 8 with the mask channel) for the composition. The fixed image stays (the inverse runs
        # on its grid).
        for im in moving_batch.images:
            if getattr(im, "is_array_present", False):
                im.delete_array()
        moving_batch.batch_tensor = None
        torch.cuda.empty_cache()
    offload_events.append({
        "step": "warp_export",
        "event": "optimizer state released; forward warp held in host RAM during the inverse",
    })
    torch.cuda.reset_peak_memory_stats(device)
    export_device = "cuda"
    try:
        # Quiet: the inverse is a FireANTs GreedyRegistration (noop loss) whose own INFO lines
        # ("Masked mode not specified", "GreedyRegistration initialized") read like the main run.
        with _quiet_fireants_library_output(scan_name):
            grid = compose_syn_warp(reg, fixed_batch, fwd, rev, device, lean=True)
        peak = round(torch.cuda.max_memory_allocated(device) / 1024 ** 3, 3)
    except RuntimeError as exc:
        if not is_oom(exc):
            raise
        oom_text = str(exc).splitlines()[0][:200]
        grid = None
        peak = None
        export_device = "cpu"
    if grid is None:
        # Outside the except block so the failed attempt's tensors can be freed.
        torch.cuda.empty_cache()
        log(scan_name, f"warp export ran out of GPU memory ({oom_text}); "
                       "composing on the CPU instead (identical result, slower)")
        offload_events.append({"step": "warp_export", "event": "GPU out of memory; composition ran on the CPU",
                               "error": oom_text})
        t_cpu = time.time()
        fixed_cpu = BatchedImages([ants_to_fireants_image(fixed_g, "cpu", minus1_to_unit=True)])
        with _quiet_fireants_library_output(scan_name):
            grid = compose_syn_warp(reg, fixed_cpu, fwd.cpu(), rev.cpu(), "cpu", lean=False)
        del fixed_cpu
        offload_events[-1]["seconds"] = round(time.time() - t_cpu, 1)
        torch.cuda.empty_cache()
        grid = grid.to(device)
    del fwd, rev
    params = {"affine": affine, "grid": grid}
    reg.get_warp_parameters = lambda *_args, **_kwargs: params   # save_as_ants_transforms reads it once
    with _quiet_fireants_library_output(scan_name):
        reg.save_as_ants_transforms([fwd_path])
    del params, grid
    return export_device, peak


def run_gpu_elastic_registration(fixed_image, moving_image, opts: dict, fixed_mask=None, moving_mask=None,
                                 affine_initialization: bool = False, progress: ProgressCallback = None,
                                 scan_name=None, plan: Optional[dict] = None):
    """
    FireANTs elastic registration (see _run_gpu_elastic_registration_once), with the
    out-of-memory fallback of 2026-12-01: when CUDA runs out of memory during the
    optimization (another program took GPU memory after planning, or the model was
    optimistic), the subject is retried once per deeper RAM swap level up to MAX_SWAP_LEVEL,
    if the host RAM allows it. The swap levels use the same math, so the retried subject is
    comparable with the rest of the batch; the grid is never shrunk here. The retry is
    recorded in engine_result["oom_retry"].
    """
    if plan is None:
        device = ensure_gpu_elastic_cuda()
        masked = fixed_mask is not None or moving_mask is not None
        plan = plan_gpu_elastic_batch(fixed_image.shape, fixed_image.spacing, opts, masked, device, scan_name)
    attempt = dict(plan)
    retries = []
    while True:
        try:
            return _run_gpu_elastic_registration_once(
                fixed_image, moving_image, opts, fixed_mask=fixed_mask, moving_mask=moving_mask,
                affine_initialization=affine_initialization, progress=progress, scan_name=scan_name, plan=attempt)
        except GpuElasticOomError as exc:
            level = int(attempt.get("swap_level") or 0)
            if level >= MAX_SWAP_LEVEL or opts.get("deformation_type", "compositive") != "compositive":
                raise
            need = gpu_elastic_memory(int(np.prod(attempt["optimization_grid"])), attempt["tier"], opts,
                                      bool(attempt.get("masked")), level + 1,
                                      registration_voxels=int(np.prod(attempt["registration_grid"])))
            _avail, ram_budget, pinned_budget = host_ram_budget()
            if ram_budget is not None and (need["ram"] > ram_budget or need["pinned"] > (pinned_budget or 0)):
                raise
            retries.append({"from_level": level, "to_level": level + 1, "error": str(exc)[:200]})
            log(scan_name, f"out of GPU memory at RAM swap level {level}: retrying at level {level + 1} (same math)")
            attempt = dict(attempt, swap_level=level + 1, swap_min_voxels=0, oom_retry=list(retries))
        # Outside the except block: the failed attempt's tensors are released before the retry.
        import torch
        gc.collect()
        torch.cuda.empty_cache()


def _run_gpu_elastic_registration_once(
    fixed_image,
    moving_image,
    opts: dict,
    fixed_mask=None,
    moving_mask=None,
    affine_initialization: bool = False,
    progress: ProgressCallback = None,
    scan_name=None,
    plan: Optional[dict] = None,
):
    """
    FireANTs elastic registration of ``moving_image`` onto ``fixed_image``.

    fixed_image / moving_image: ANTs images on the view's registration grid,
    min-max normalized to [-1, 1] (shifted to [0, 1] here; CC is invariant to it,
    MI needs it). fixed_mask / moving_mask: ANTs masks or None (view's "Use mask").
    plan: the batch plan (plan_gpu_elastic_batch) shared by every subject of the
    batch; None plans for this single call (raises GpuElasticPlanError if it does
    not fit).

    Returns ``{"fwdtransforms": [warp], "invtransforms": [inverse],
    "compute": {...}, "engine_result": {...}}`` with the warps in a temp run folder.
    """
    import torch
    from fireants.io.image import BatchedImages

    import contextlib

    from .gpuElasticLean import (fused_cc_gradient_fix, fused_kernels_active, fused_kernels_disabled,
                                 gaussian_image_pyramid, make_chunked_mi_loss, make_slab_cc_loss,
                                 ram_swap_optimizer)
    from .gpuElasticMaskEdge import install_edge_safe_mask, mask_edge_safe_enabled
    from .gpuRigid import _quiet_fireants_library_output

    device = ensure_gpu_elastic_cuda()
    t0 = time.time()
    transform = opts["transform"]
    scales, iterations = active_levels(opts["scales"], opts["iterations"])
    if not scales:
        raise GpuElasticError("GPU elastic: every pyramid level has 0 iterations.")

    masked = fixed_mask is not None or moving_mask is not None
    mask_edge = None   # set when the edge-safe mask is installed (masked runs)
    if plan is None:
        plan = plan_gpu_elastic_batch(fixed_image.shape, fixed_image.spacing, opts, masked, device, scan_name)
    factor = float(plan["optimization_shrink"])
    use_fused = bool(plan["use_fused_kernels"])
    offload_events = []

    # One tier for the whole run: with the fused kernels off, every FireANTs call
    # (affine init, deformable, warp export) uses plain PyTorch.
    # Fused mode = fused CC, sampler and Adam with the Gaussian image pyramid (no FFT
    # downsampling; gpuElasticLean.gaussian_image_pyramid). Lean mode switches everything off.
    # Since 2026-12-01 fused mode also returns the true gradient of the fused CC (FireANTs PR
    # #117 scaling, gpuElasticLean.fused_cc_gradient_fix): without it the gradient was
    # numel/125 times too large and the warps ~1.4-1.5x rougher than the default path; with it
    # they match the default path (confirmation on 21 pairs, skulls levels 2-4 + full res and
    # human T1 MRI: SD log|J| 0.98x, Dice +0.001, NCC +0.003, 2-3.6x faster;
    # ~/Documents/fireants_fullres_bench_20261127/fused_smooth2/).
    # RAM swap (plan["swap_level"], gpuElasticLean.ram_swap_optimizer): level 1 keeps the
    # Adam moments in pinned RAM at the pyramid levels of at least swap_min_voxels voxels.
    with fused_kernels_disabled(not use_fused), \
            (gaussian_image_pyramid() if use_fused else contextlib.nullcontext()), \
            ram_swap_optimizer(int(plan.get("swap_level") or 0), int(plan.get("swap_min_voxels") or 0)) as swap_info, \
            (fused_cc_gradient_fix() if use_fused else contextlib.nullcontext()) as grad_fix:
        ffo_active = fused_kernels_active()
        torch.cuda.reset_peak_memory_stats(device)
        fixed_g = shrink_ants_image(fixed_image, factor)
        moving_g = shrink_ants_image(moving_image, factor)
        fixed_m = shrink_ants_image(fixed_mask, factor, is_mask=True)
        moving_m = shrink_ants_image(moving_mask, factor, is_mask=True)
        grid_shape = tuple(int(s) for s in fixed_g.shape)
        lvl_scales, lvl_iters = drop_too_small_levels(scales, iterations, grid_shape)
        log(scan_name, f"FireANTs {transform.upper()} on grid {grid_shape} (shrink {factor:.3f}, "
                       f"{plan['tier_label']}), scales {lvl_scales}, iterations {lvl_iters}")

        fixed_fa = ants_to_fireants_image(fixed_g, device, minus1_to_unit=True)
        moving_fa = ants_to_fireants_image(moving_g, device, minus1_to_unit=True)
        if masked:
            fixed_fa = attach_mask_channel(fixed_fa, fixed_m, device)
            moving_fa = attach_mask_channel(moving_fa, moving_m, device)
        fixed_batch = BatchedImages([fixed_fa])
        moving_batch = BatchedImages([moving_fa])

        affine_share = 0.1 if affine_initialization else 0.0

        def _sub(start, end):
            if progress is None:
                return None

            def report(state):
                s = dict(state)
                s["fraction"] = start + (end - start) * float(state.get("fraction", 0.0))
                progress(s)
            return report

        init_affine = None
        if affine_initialization:
            init_affine = _run_affine_init(
                fixed_batch, moving_batch, opts, masked, scan_name, _sub(0.0, affine_share)
            )

        # Similarity: fused CC on the fused tier; on the lean tier ALWAYS the slab CC
        # (same formula as FireANTs' CC), so every subject runs one code path.
        prefix = "masked_" if masked else ""
        custom_loss = None
        cc_implementation = None
        if opts["loss_type"] == "cc":
            if use_fused:
                loss_type, cc_implementation = prefix + "fusedcc", "fused"
            else:
                loss_type, cc_implementation = prefix + "custom", "slab"
                custom_loss = make_slab_cc_loss(int(opts["cc_kernel_size"]), masked=masked,
                                                smooth_nr=CC_SMOOTH_NR)
        elif opts["loss_type"] == "mi":
            # FireANTs' MI holds (voxels x 32 bins) tensors for the whole volume (~1,300 B per
            # voxel; Bassel 2026-12-16: 55 GB at 45 M voxels on a 16 GB card). Same MI in
            # voxel chunks, exact up to float rounding (gpuElasticLean, 2026-12-17).
            loss_type = prefix + "custom"
            custom_loss = make_chunked_mi_loss(masked=masked)
        else:
            loss_type = prefix + opts["loss_type"]

        metric_name = {"cc": "CC", "mi": "MI", "mse": "meansquares"}[opts["loss_type"]]
        try:
            with _quiet_fireants_library_output(scan_name):
                reg = _build_deformable(
                    transform, lvl_scales, lvl_iters, fixed_batch, moving_batch, opts,
                    loss_type, init_affine, custom_loss=custom_loss,
                )
                # Edge-safe mask (2026-12-17, gpuElasticMaskEdge): no gradient through the
                # warped mask, gradient confined to the mask, Adam steps faded by the mask's
                # coverage, against spiky warps at manual mask edges. Before ProgressLoss, so
                # the tracker reports the same loss. AURORA_FIREANTS_MASK_EDGE=0 = FireANTs default.
                if masked and mask_edge_safe_enabled():
                    mask_edge = install_edge_safe_mask(reg, float(opts["smooth_grad_sigma"]))
                    log(scan_name, f"masked run: edge-safe mask ({mask_edge['optimizers']} warps, "
                                   f"step taper sigma {mask_edge['taper_sigma_voxels']} voxels)")
                tracker = ProgressLoss(reg.loss_fn, lvl_scales, lvl_iters, _sub(affine_share, 0.97),
                                       metric=metric_name,
                                       foreground_similarity=(not masked and metric_name == "CC"),
                                       kernel_size=int(opts["cc_kernel_size"]))
                reg.loss_fn = tracker
                reg.optimize()
                tracker.finish()
        except RuntimeError as exc:
            if not is_oom(exc):
                raise
            oom_text = str(exc).splitlines()[0][:160]
            # Read while the failed step's tensors are still held (2026-12-07): who had the GPU.
            oom_memory = oom_memory_breakdown(exc, device)
        else:
            oom_text = None
        if oom_text is not None:
            # Raised OUTSIDE the except block (2026-12-01 fix): raising inside it chained the
            # CUDA error as __context__, whose traceback keeps FireANTs' frames, and with them
            # the warps, moments and loss buffers, alive on the GPU until the cyclic garbage
            # collector ran, so the deeper-swap retry (run_gpu_elastic_registration) could start
            # with that memory still allocated. Never shrink mid-batch (one voxel size per batch).
            reg = fixed_batch = moving_batch = fixed_fa = moving_fa = tracker = None
            gc.collect()
            torch.cuda.empty_cache()
            # Advice follows the plan's mode (2026-12-04): with Downscale already on, "turn on
            # Downscale" was wrong; Fastest (no RAM swap) is the choice that shrinks further.
            advice = ("Choose Downscale to fit GPU, Fastest, or close other programs using the GPU."
                      if plan.get("mode") == "downscale" else
                      "Turn on Downscale to fit GPU, or close other programs using the GPU.")
            log(scan_name, f"out of GPU memory: {oom_memory['text']} (planned {plan['planned_need_gb']} GB for "
                           f"this run, free at planning {plan.get('free_vram_gb')} GB)")
            raise GpuElasticOomError(
                f"Ran out of GPU memory during the optimization on the "
                f"{grid_shape[0]}x{grid_shape[1]}x{grid_shape[2]} grid (planned {plan['planned_need_gb']} of "
                f"{plan['budget_gb']} GB). {advice} [{oom_memory['text']}] ({oom_text})"
            )
        peak_opt = round(torch.cuda.max_memory_allocated(device) / 1024 ** 3, 3)
        seconds_opt = time.time() - t0

        run_dir = new_run_dir()
        fwd_path = os.path.join(run_dir, "fireants0Warp.nii.gz")
        inv_path = os.path.join(run_dir, "fireants0InverseWarp.nii.gz")
        t_export = time.time()
        if transform == "syn":
            export_device, peak_export = _export_syn_warp(
                reg, fixed_batch, moving_batch, fixed_g, fwd_path, device, scan_name, offload_events,
                release_moving=int(plan.get("swap_level") or 0) >= 2,
            )
        else:
            torch.cuda.reset_peak_memory_stats(device)
            with _quiet_fireants_library_output(scan_name):
                reg.save_as_ants_transforms([fwd_path])
            export_device = "cuda"
            peak_export = round(torch.cuda.max_memory_allocated(device) / 1024 ** 3, 3)
        seconds_export = time.time() - t_export
        # Release the run's GPU tensors NOW (2026-12-04 fix). FireANTs' registration object,
        # its optimizer (SwapWarpAdam / WarpAdam) and the progress wrapper form reference
        # cycles, so `del` alone left them to the cyclic garbage collector: a successful run
        # kept its warps and loss buffers on the GPU after returning (2.26 GB on the papps2
        # 664x384x472 masked fused grid, 0.15 GB on a 13 M-voxel skull; gc.collect() frees
        # all of it). The double pass's second pass then started with that memory still
        # allocated and ran out of GPU memory on a plan that fits a single pass
        # (bench fireants_fullres_bench_20261127/realrun_papps2). Memory management only:
        # the registration's values are untouched.
        level_log = tracker.level_log   # kept for engine_result; the wrapper itself is released
        reg = fixed_batch = moving_batch = fixed_fa = moving_fa = tracker = None
        gc.collect()
        torch.cuda.empty_cache()

    if progress is not None:
        progress({"fraction": 0.97, "level": len(lvl_scales), "levels": len(lvl_scales),
                  "iteration": lvl_iters[-1], "iterations": lvl_iters[-1], "metric": None, "value": None})
    invert_warp_itk(fwd_path, inv_path)
    regularity = jacobian_statistics(fwd_path)
    log(scan_name, f"forward warp regularity: folding {regularity['folding_fraction'] * 100:.3f}% "
                   f"min|J| {regularity['min_jacobian']:.3f} SDlogJ {regularity['sd_log_jacobian']:.3f}")
    seconds = time.time() - t0
    engine_result = {
        "engine": ENGINE_LABEL,
        "fireants_version": fireants_version(),
        "transform": transform,
        # Tier (see the module docstring): what actually ran for this subject.
        "tier": plan["tier"],
        "tier_label": plan["tier_label"],
        "fused_kernels": use_fused,
        "fused_kernels_requested": plan.get("fused_kernels_requested"),
        "fused_used": use_fused,
        "fused_skipped_reason": plan.get("fused_skipped_reason"),
        "fused_ops_active": bool(ffo_active),
        # Fused mode since 2026-11-30: Gaussian image pyramid (FFT downsampling off).
        "fused_pyramid": ("gaussian" if use_fused else None),
        # Fused CC gradient scale fix (FireANTs PR #117 applied locally), when fused ran.
        "fused_gradient_fix": (grad_fix if use_fused else None),
        # CC numerator stabilizer (2026-12-03, see CC_SMOOTH_NR): 0 = flat windows score 0
        # (ANTs convention). Runs before that date have no key and used FireANTs' 1e-5.
        "cc_smooth_nr": (CC_SMOOTH_NR if opts["loss_type"] == "cc" else None),
        # Linear part of the affine initialization (det > 1: moving scan drawn smaller), and since
        # 2026-12-07 how it was found: metric ("GC", "MI" for MI runs), masked (always False),
        # units ("fov", field-of-view units). Older runs have det / singular values only and used
        # the run's similarity (CC, masked with "Use mask") in physical units.
        "affine_init": affine_init_record(init_affine, opts["loss_type"]),
        # Memory path (2026-12-01): mode (full_resolution / downscale), RAM swap level used,
        # and any out-of-memory retry at a deeper level (plan["oom_retry"]).
        "memory_mode": plan.get("mode"),
        "swap_level": int(plan.get("swap_level") or 0),
        "swap": swap_info,
        "oom_retry": plan.get("oom_retry"),
        "fused_ops": plan.get("fused_ops"),
        "cc_implementation": cc_implementation,
        # "chunked" since 2026-12-17 (same MI as FireANTs' GlobalMutualInformationLoss); absent = legacy
        "mi_implementation": ("chunked" if opts["loss_type"] == "mi" else None),
        "optimization_grid": list(grid_shape),
        "optimization_shrink": round(float(factor), 4),
        "optimization_voxel_size": [float(s) for s in fixed_g.spacing],
        "downscale_to_fit": bool(plan.get("downscale_to_fit")),
        "plan": plan,
        # Menu recommendation vs what was chosen (views.ElasticRegistrationView), if recorded.
        "recommendation": plan.get("recommendation"),
        # "Benchmark (automatic)" summary when this batch used its configuration.
        "auto_benchmark": plan.get("auto_benchmark"),
        "warp_export_device": export_device,
        "offload_events": offload_events,
        "peak_vram_optimization_gb": peak_opt,
        "peak_vram_warp_export_gb": peak_export,
        # Kept for older readers of this record.
        "voxel_budget": int(np.prod(plan["optimization_grid"])),
        "free_vram_gb": plan.get("free_vram_gb"),
        "oom_retries": 0,
        "scales_run": list(lvl_scales),
        "iterations_max": list(lvl_iters),
        "levels": level_log,
        "affine_initialization": bool(affine_initialization),
        "masked": bool(masked),
        # Masked runs since 2026-12-17: {"method": "edge-safe 2026-12-17", ...}
        # (gpuElasticMaskEdge); None = unmasked, or FireANTs' default masked gradient (older runs
        # have no key, AURORA_FIREANTS_MASK_EDGE=0 stores None).
        "mask_edge": mask_edge,
        "inverse": "ITK fixed-point inversion of the forward field (initial estimate -u)",
        "regularity": regularity,
        "optimization_seconds": round(seconds_opt, 1),
        "warp_export_seconds": round(seconds_export, 1),
    }
    return {
        "fwdtransforms": [fwd_path],
        "invtransforms": [inv_path],
        "compute": gpu_compute_record(device, seconds, fixed_g, extra={
            "gpu_tier": plan["tier"],
            "fused_kernels": use_fused,
            "gpu_peak_vram_optimization_gb": peak_opt,
            "gpu_peak_vram_warp_export_gb": peak_export,
            "warp_export_device": export_device,
        }),
        "engine_result": engine_result,
    }


# ---------------------------------------------------------------------------
# Double pass (FireANTs), 2026-11-30
# ---------------------------------------------------------------------------

def second_pass_options(opts):
    """
    Refining schedule for the second FireANTs pass: the first pass's pyramid without its
    coarsest active level (the global shape is already matched), same similarity,
    regularization and tier switches. A single-level pyramid is kept as is. This mirrors
    the ANTs second-pass presets, which refine the fine levels only.
    """
    scales, iterations = active_levels(opts["scales"], opts["iterations"])
    o = dict(opts)
    if len(scales) >= 2:
        n = len(opts["scales"])
        keep_s = list(scales[1:])
        keep_i = list(iterations[1:])
        # Same list length as the options (normalize keeps 4 levels): pad with skipped levels.
        o["scales"] = (keep_s + [keep_s[-1]] * n)[:n]
        o["iterations"] = (keep_i + [0] * n)[:n]
    return o


def run_gpu_elastic_double_pass(fixed_image, moving_image, opts, fixed_mask=None, moving_mask=None,
                                affine_initialization=False, progress: ProgressCallback = None,
                                scan_name=None, plan: Optional[dict] = None):
    """
    Two FireANTs passes, returned in the ANTs double-pass layout so that
    ElasticRegistrationView composes, saves (FOV-matched) and inverts them with the same
    code as an ANTs double pass:

      pass 1  run_gpu_elastic_registration(fixed, moving)                 -> W1
      pass 2  run_gpu_elastic_registration(fixed, moving o W1) (refining) -> W2

    ``fwdtransforms = [W2, W1]`` (ants.apply_transforms order: a fixed point goes through
    W2, then W1), ``invtransforms = [W2^-1, W1^-1]``. Both passes use the batch ``plan``
    (same tier and grid, so the memory check of the plan holds for each); the composition
    itself runs on the CPU in the view. The moving mask, when given, is warped with W1
    (nearest neighbour). Affine initialization only in pass 1.
    """
    import ants

    def _sub(start, end):
        if progress is None:
            return None

        def report(state):
            s = dict(state)
            s["fraction"] = start + (end - start) * float(state.get("fraction", 0.0))
            progress(s)
        return report

    p1 = run_gpu_elastic_registration(fixed_image, moving_image, opts, fixed_mask=fixed_mask, moving_mask=moving_mask,
                                      affine_initialization=affine_initialization, progress=_sub(0.0, 0.5),
                                      scan_name=f"{scan_name} pass 1" if scan_name else "pass 1", plan=plan)
    moving_w1 = ants.apply_transforms(fixed=fixed_image, moving=moving_image, transformlist=p1["fwdtransforms"],
                                      interpolator="linear", defaultvalue=float(moving_image.numpy().min()))
    mask_w1 = None
    if moving_mask is not None:
        mask_w1 = ants.apply_transforms(fixed=fixed_image, moving=moving_mask, transformlist=p1["fwdtransforms"],
                                        interpolator="nearestNeighbor")
    opts2 = second_pass_options(opts)
    p2 = run_gpu_elastic_registration(fixed_image, moving_w1, opts2, fixed_mask=fixed_mask, moving_mask=mask_w1,
                                      affine_initialization=False, progress=_sub(0.5, 1.0),
                                      scan_name=f"{scan_name} pass 2" if scan_name else "pass 2", plan=plan)
    er1, er2 = p1["engine_result"], p2["engine_result"]
    engine_result = dict(er1)
    engine_result.update({
        "passes": 2,
        "second_pass": {k: er2.get(k) for k in ("scales_run", "iterations_max", "levels", "regularity",
                                                 "optimization_seconds", "warp_export_seconds", "tier",
                                                 "cc_implementation", "optimization_grid",
                                                 "peak_vram_optimization_gb", "peak_vram_warp_export_gb",
                                                 "offload_events", "warp_export_device")},
        "second_pass_schedule": {"scales": opts2["scales"], "iterations": opts2["iterations"]},
        "composition": ("exact: u(x) = u2(x) + u1(x + u2(x)) (views.compose_displacement_fields_exact), "
                        "one field, ITK inverse; shared with the ANTs double pass"),
    })
    c1, c2 = dict(p1["compute"]), p2["compute"]
    c1["ants_seconds"] = round(float(c1.get("ants_seconds") or 0) + float(c2.get("ants_seconds") or 0), 1)
    c1["passes"] = 2
    peaks = [v for v in (c1.get("gpu_peak_vram_gb"), c2.get("gpu_peak_vram_gb")) if v is not None]
    c1["gpu_peak_vram_gb"] = max(peaks) if peaks else None
    return {
        "fwdtransforms": [p2["fwdtransforms"][0], p1["fwdtransforms"][0]],
        "invtransforms": [p2["invtransforms"][0], p1["invtransforms"][0]],
        "compute": c1,
        "engine_result": engine_result,
    }
