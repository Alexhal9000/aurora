"""
DINOv3 elastic registration (beta; Aurora beta testers only).

Training-free deformable registration in a frozen DINOv3 feature space, after
Wang et al., "DINOv3 with Test-Time Training for Medical Image Registration"
(arXiv:2508.14809, 2025) and DINO-Reg (Song et al., MICCAI 2024 / IEEE TMI 2025),
extended for Aurora's cross-specimen, cross-protocol cohorts (humans, animals,
isolated bones). Like GPU elastic (gpuElastic.py) it is a drop-in replacement for
the ANTs SyNOnly call of ``ElasticRegistrationView``: same normalized
registration-grid inputs, same kind of output (ANTs-format forward warp and its
inverse), so warp application, masks, thresholds, landmarks and atlases are shared.

Encoder: the platform's local frozen DINOv3 ViT-L/16 (``dinoReg/loader.py``, the
model DINO-Reg Rigid uses; the paper's ViT-L as well). Nothing is trained or
fine-tuned; only the deformation is optimized ("test-time optimization").

Steps (the numbering follows the design brief):

  1. Tri-planar 2D-to-3D feature lifting. Every SLICE_GAP-th axial, coronal and
     sagittal slice of each volume is encoded; skipped slices are filled by linear
     interpolation of the token grids along the slice axis (as in the paper), the
     three planes are resampled onto one (feat_h, feat_w, D) grid and averaged.
     Averaging the three planes removes the slice-wise blindness of a purely axial
     encode (Song et al. use the same tri-planar fusion). The DINO-Reg Rigid
     streaming encoders are reused, so no 1024-D volume is ever held in memory.

  2. Joint foreground PCA with adaptive channel count. Foreground tokens of both
     volumes and all three planes form one feature bank; one PCA is fitted on it so
     both scans share the same latent axes (paper, eq. 2-3). Instead of a fixed
     d = 24, K is the smallest count whose cumulative explained variance reaches
     ``variance_threshold`` (default 0.92), clamped to [k_min, k_max]. Explained
     variance is measured against the total variance of the 1024-D bank
     (trace of its covariance), and the reached fraction is recorded.

  3. Asymmetric tissue filtering by cross-volume variance ratio. For PCA channel k
     with spatial variances Var_F,k and Var_M,k over each volume's foreground,
         r_k = min(Var_F,k, Var_M,k) / max(Var_F,k, Var_M,k),   w_k = sqrt(r_k),
     and channels with r_k < ``drop_ratio`` (default 0.15) are dropped (at least
     ``min_kept_channels`` are kept, those with the largest r_k). A component that
     varies in one scan only (e.g. soft tissue present in one specimen, absent in a
     bone-only scan) gets a small weight or is removed, so it cannot pull the warp.

  4. Symmetric diffeomorphic optimization (SyN paradigm). FireANTs'
     ``SyNRegistration`` (Jena et al., Nature Communications 2026) optimizes two
     half-way warps (fixed → midpoint and moving → midpoint) on a coarse-to-fine
     pyramid, with compositive (diffeomorphic small-step) updates, fluid gradient
     smoothing (``smooth_grad_sigma``) and elastic total-field smoothing
     (``smooth_warp_sigma``). Both images deform, so neither is privileged
     (no stretching bias toward one specimen). The final forward field is the
     composition of the half-way warps; its inverse is computed with ITK's
     fixed-point inversion. Diffeomorphism is not assumed: the Jacobian
     determinant of the saved field is measured (folding fraction, min |J|,
     SDlogJ) and recorded. There is no tissue-dependent stiffness term: an
     above-threshold foreground is not necessarily bone (it can be soft tissue),
     so stiffening it would not be anatomically justified (removed 2026-11-23).

  5. Resolution-gated semantic-to-structural loss (``DinoElasticLoss``).
     Coarse levels: similarity only on the weighted DINOv3 PCA channels
     (cosine by default; LNCC or MSE as settings) to establish semantic homology.
     The ``fine_levels`` finest levels blend in a structural term on the image
     intensities: MIND-SSC descriptors (Heinrich et al., MICCAI 2013; modality
     independent) or local intensity LNCC (single modality), to overcome the
     16 x 16 patch coarseness of the tokens and snap boundaries:
         L = (1 - a_s) * L_DINO + a_s * L_struct,
     with a_s = ``structural_weight`` at the finest level and halved for each
     coarser blended level. ``structural_metric = "none"`` keeps the
     registration purely DINOv3 (the DINO-Reg Rigid house rule). Default
     (2026-11-26): LNCC, a = 1.0, 3 fine levels, i.e. DINOv3 alone at the
     coarsest level, blended 0.25 / 0.5, and pure LNCC at full resolution;
     choose MIND for cross-modality pairs.

GPU memory: features are resampled to the optimization grid on the GPU; that grid
is the registration grid shrunk to fit the free VRAM (see gpuElastic.plan_optimization_grid),
and a CUDA OOM retries on a smaller grid. The DINOv3 weights are released from the
GPU before the deformable optimization.
"""

from __future__ import annotations

import gc
import os
import time
from typing import Callable, Optional

import numpy as np

from . import gpuElastic as ge

# FireANTs 1.5.0 imports POSIX-only fcntl; make it importable on Windows (fireantsCompat.py).
from .fireantsCompat import install_fireants_windows_shim

install_fireants_windows_shim()

TAG = "DINOv3 elastic"
ENGINE_LABEL = "DINOv3 elastic (FireANTs SyN)"
DEFAULT_DINO_ELASTIC_SCALES = (8, 4, 2, 1)
DEFAULT_DINO_ELASTIC_ITERATIONS = (200, 150, 100, 50)
DEFAULT_DINO_ELASTIC_MAX_VOXELS = 8_000_000
# Bytes per optimization voxel: (K + intensity + mask) float32 channels for the
# fixed, moving, blurred, warped and gradient copies (~14 per channel), plus the
# two warps with Adam moments (~300 B) and the MIND / LNCC intermediates.
BYTES_PER_CHANNEL_VOXEL = 56
BYTES_PER_VOXEL_WARPS = 320
BYTES_PER_VOXEL_STRUCT = 12 * 4 * 6
# Eigen-spectrum stored in provenance (first N explained-variance ratios).
SPECTRUM_RECORD = 64
# FireANTs' default early stop (slope of the last 10 losses > -1e-6) ended the
# fine levels after 10 iterations in the 2026-11-23 sanity run: the cosine loss is
# small (~3e-3) and the structural blend changes its level at each level start.
# A longer, flatter window lets the MIND / LNCC term actually refine boundaries.
DINO_CONVERGENCE = (1e-8, 40)
MIND_RADIUS = 2
MIND_DILATION = 2

ProgressCallback = Optional[Callable[[dict], None]]


def normalize_dino_elastic_options(request_data):
    """Parse and clip DINOv3 elastic options (``dino_elastic_options`` in the JSON body)."""
    raw = request_data.get("dino_elastic_options") if isinstance(request_data, dict) else None
    if not isinstance(raw, dict):
        raw = {}
    c_int, c_float = ge._clip_int, ge._clip_float

    feature_metric = str(raw.get("feature_metric", "cosine")).strip().lower()
    if feature_metric not in ("cosine", "lncc", "mse"):
        feature_metric = "cosine"
    # Fine-level structural term default: intensity LNCC, weight 1.0 on the 3 finest
    # levels (2026-11-26; was MIND, 0.5, 2 levels). On same-modality micro-CT it lowered
    # the e17 landmark error from 0.139 to 0.071 mm and was the best surface fit on the
    # embryo validation pairs; MIND stays available for cross-modality pairs, where raw
    # intensity correlation is not meaningful.
    structural_metric = str(raw.get("structural_metric", "lncc")).strip().lower()
    if structural_metric not in ("mind", "lncc", "none"):
        structural_metric = "lncc"
    k_min = c_int(raw.get("k_min"), 3, 64, 8)
    k_max = max(k_min, c_int(raw.get("k_max"), 3, 64, 32))
    cc_kernel_size = c_int(raw.get("cc_kernel_size"), 3, 11, 5)
    if cc_kernel_size % 2 == 0:
        cc_kernel_size += 1
    return {
        # 1. feature lifting
        "feat_grid_long": c_int(raw.get("feat_grid_long"), 32, 128, 96),
        "slice_gap": c_int(raw.get("slice_gap"), 1, 8, 2),
        "encode_max_side": c_int(raw.get("encode_max_side"), 96, 512, 256),
        # 2. adaptive K
        "variance_threshold": c_float(raw.get("variance_threshold"), 0.5, 0.999, 0.92),
        "k_min": k_min,
        "k_max": k_max,
        # 3. variance-ratio filtering
        "drop_ratio": c_float(raw.get("drop_ratio"), 0.0, 0.9, 0.15),
        "min_kept_channels": c_int(raw.get("min_kept_channels"), 1, 16, 3),
        # 4. SyN
        "scales": ge._clip_schedule(raw.get("scales"), 1, 32, DEFAULT_DINO_ELASTIC_SCALES),
        "iterations": ge._clip_schedule(raw.get("iterations"), 0, 2000, DEFAULT_DINO_ELASTIC_ITERATIONS),
        "optimizer_lr": c_float(raw.get("optimizer_lr"), 0.001, 2.0, 0.5),
        "smooth_grad_sigma": c_float(raw.get("smooth_grad_sigma"), 0.0, 6.0, 1.0),
        "smooth_warp_sigma": c_float(raw.get("smooth_warp_sigma"), 0.0, 6.0, 0.5),
        "max_registration_voxels": c_int(
            raw.get("max_registration_voxels"), 500_000, 64_000_000, DEFAULT_DINO_ELASTIC_MAX_VOXELS
        ),
        # 5. resolution-gated loss
        "feature_metric": feature_metric,
        "structural_metric": structural_metric,
        "structural_weight": c_float(raw.get("structural_weight"), 0.0, 1.0, 1.0),
        "fine_levels": c_int(raw.get("fine_levels"), 0, 4, 3),
        "cc_kernel_size": cc_kernel_size,
    }


def _log(scan_name, message):
    ge.log(scan_name, message, tag=TAG)


# ---------------------------------------------------------------------------
# 1-2. Tri-planar encode with an adaptive joint PCA
# ---------------------------------------------------------------------------


def _feature_grid(shape_xyz, long_side):
    """(feat_h, feat_w) token grid for axial slices (axes 0, 1) keeping the aspect ratio."""
    h, w = int(shape_xyz[0]), int(shape_xyz[1])
    if h >= w:
        fh = int(long_side)
        fw = max(8, int(round(long_side * w / float(max(h, 1)))))
    else:
        fw = int(long_side)
        fh = max(8, int(round(long_side * h / float(max(w, 1)))))
    return fh, fw


def _fit_pca_with_spectrum(fit_tokens_nc, k_max, device):
    """
    Joint PCA of the (N, C) token bank: mean, basis (C, k_max), explained-variance
    ratios of the first k_max components against the bank's total variance.
    Seeded randomized SVD (DINO-Reg's ``_seeded_pca_lowrank``) → reproducible.
    """
    import torch

    from .dinoRegRigid import _is_cuda_oom, _seeded_pca_lowrank

    def _fit(x):
        mean = x.mean(dim=0)
        x = x - mean
        n = int(x.shape[0])
        total_var = float((x * x).sum().item()) / float(max(n - 1, 1))
        q = min(int(k_max) + 8, n, int(x.shape[1]))
        _u, s, v = _seeded_pca_lowrank(x, q=q, niter=4)
        k = min(int(k_max), int(v.shape[1]))
        eig = (s[:q] ** 2) / float(max(n - 1, 1))
        ratios = (eig / max(total_var, 1e-12)).detach().cpu().numpy().astype(np.float64)
        basis = v[:, :k].contiguous()
        return mean.to(device), basis.to(device), ratios, total_var

    fit_device = torch.device("cpu") if torch.device(device).type == "mps" else device
    try:
        x = torch.from_numpy(np.ascontiguousarray(fit_tokens_nc, dtype=np.float32)).to(fit_device)
        return _fit(x)
    except RuntimeError as exc:
        if torch.device(fit_device).type != "cuda" or not _is_cuda_oom(exc):
            raise
    x = None
    torch.cuda.empty_cache()
    _log(None, "joint PCA fit: GPU out of memory, fitting on the CPU instead")
    return _fit(torch.from_numpy(np.ascontiguousarray(fit_tokens_nc, dtype=np.float32)))


def _choose_k(ratios, threshold, k_min, k_max):
    """Smallest K with cumulative explained variance >= threshold, clamped."""
    cum = np.cumsum(np.asarray(ratios, dtype=np.float64))
    reached = np.flatnonzero(cum >= float(threshold))
    k_raw = int(reached[0]) + 1 if reached.size else int(len(cum))
    k = int(np.clip(k_raw, int(k_min), min(int(k_max), len(cum))))
    return k, k_raw, float(cum[k - 1]), bool(reached.size)


def encode_pair_triplanar_adaptive(moving, fixed, moving_fg, fixed_fg, opts, scan_name=None, progress=None):
    """
    Steps 1-2: tri-planar DINOv3 encode of both volumes with one joint PCA whose
    channel count is chosen from the explained-variance spectrum.

    moving / fixed: float32 volumes in [-1, 1] on the encode grid (X, Y, Z).
    Returns (mov_feat, fix_feat, pca_info); features are (feat_h, feat_w, Z, K).
    """
    from .dinoReg.loader import get_dino_model
    from .dinoRegRigid import (
        ENCODE_BATCH_MAX,
        MAX_PCA_FIT_TOKENS,
        _cached_encode_batch_size,
        _feat_depth_for_axis,
        _sample_axial_tokens_for_pca,
        encode_volume_axial_pca_stream,
        encode_volume_coronal_pca_stream,
        encode_volume_sagittal_pca_stream,
    )

    model, device = get_dino_model(allow_cpu=False)
    feat_h, feat_w = _feature_grid(fixed.shape, opts["feat_grid_long"])
    gap = int(opts["slice_gap"])
    h, w, d = moving.shape
    feat_d = _feat_depth_for_axis(feat_h, h, w, d)
    batch_cache = {}
    bs_ax = _cached_encode_batch_size(model, device, feat_h, feat_w, moving[:, :, d // 2], batch_cache,
                                      max_bs=ENCODE_BATCH_MAX, scan_name=scan_name, label="probe-axial")
    bs_cor = _cached_encode_batch_size(model, device, feat_h, feat_d,
                                       np.transpose(moving, (0, 2, 1))[:, :, w // 2], batch_cache,
                                       max_bs=ENCODE_BATCH_MAX, scan_name=scan_name, label="probe-coronal")
    bs_sag = _cached_encode_batch_size(model, device, feat_w, feat_d,
                                       np.transpose(moving, (1, 2, 0))[:, :, h // 2], batch_cache,
                                       max_bs=ENCODE_BATCH_MAX, scan_name=scan_name, label="probe-sagittal")
    bs_ax, bs_cor, bs_sag = max(1, bs_ax), max(1, bs_cor), max(1, bs_sag)
    _log(scan_name, f"token grid {feat_h}x{feat_w} (depth {feat_d}), slice gap {gap}, "
                    f"batches axial={bs_ax} coronal={bs_cor} sagittal={bs_sag}")

    def _stage(text, fraction):
        if progress is not None:
            progress({"stage": text, "fraction": fraction})

    # Feature bank: sparse foreground tokens of both volumes x three planes.
    _stage("DINOv3 feature bank for the joint PCA", 0.02)
    rng = np.random.default_rng(0)
    budget = max(8_000, int(MAX_PCA_FIT_TOKENS) // 6)
    samples = []
    for vol, msk, tag in ((moving, moving_fg, "moving"), (fixed, fixed_fg, "fixed")):
        samples.append(_sample_axial_tokens_for_pca(
            vol, model, device, feat_h, feat_w, gap, msk, budget,
            scan_name=scan_name, label=f"{tag}-ax-pca", batch_size=bs_ax, rng=rng))
        samples.append(_sample_axial_tokens_for_pca(
            np.transpose(vol, (0, 2, 1)), model, device, feat_h, feat_d, gap,
            np.transpose(msk, (0, 2, 1)), budget,
            scan_name=scan_name, label=f"{tag}-cor-pca", batch_size=bs_cor, rng=rng))
        samples.append(_sample_axial_tokens_for_pca(
            np.transpose(vol, (1, 2, 0)), model, device, feat_w, feat_d, gap,
            np.transpose(msk, (1, 2, 0)), budget,
            scan_name=scan_name, label=f"{tag}-sag-pca", batch_size=bs_sag, rng=rng))
    fit = np.concatenate([s for s in samples if len(s)], axis=0)
    del samples
    if len(fit) < max(64, int(opts["k_max"]) * 4):
        raise ge.GpuElasticError(
            f"DINOv3 elastic: only {len(fit)} foreground tokens; the foreground masks are too small "
            "for a joint PCA (check the scan thresholds)."
        )
    if len(fit) > MAX_PCA_FIT_TOKENS:
        fit = fit[rng.choice(len(fit), size=MAX_PCA_FIT_TOKENS, replace=False)]
    n_bank = int(len(fit))
    mean_1C, basis_Ck, ratios, total_var = _fit_pca_with_spectrum(fit, opts["k_max"], device)
    del fit
    gc.collect()
    k, k_raw, cum_at_k, reached = _choose_k(ratios, opts["variance_threshold"], opts["k_min"], opts["k_max"])
    basis_Ck = basis_Ck[:, :k].contiguous()
    _log(scan_name, f"joint PCA on {n_bank} tokens: K={k} (threshold {opts['variance_threshold']:.2f} "
                    f"{'reached' if reached else 'not reached'} at K={k_raw}; cumulative explained "
                    f"variance at K {cum_at_k:.3f})")

    def _fuse(volume, mask, tag, f0, f1):
        _stage(f"DINOv3 tri-planar encode of the {tag} scan", f0)
        ax = encode_volume_axial_pca_stream(volume, model, device, feat_h, feat_w, mean_1C, basis_Ck,
                                            gap=gap, mask=mask, scan_name=scan_name, label=f"{tag}-ax",
                                            batch_size=bs_ax)
        ax += encode_volume_coronal_pca_stream(volume, model, device, feat_h, feat_w, mean_1C, basis_Ck,
                                               gap=gap, mask=mask, scan_name=scan_name, label=tag,
                                               batch_size=bs_cor)
        _stage(f"DINOv3 tri-planar encode of the {tag} scan", (f0 + f1) / 2)
        ax += encode_volume_sagittal_pca_stream(volume, model, device, feat_h, feat_w, mean_1C, basis_Ck,
                                                gap=gap, mask=mask, scan_name=scan_name, label=tag,
                                                batch_size=bs_sag)
        ax *= 1.0 / 3.0
        return ax

    mov_feat = _fuse(moving, moving_fg, "moving", 0.08, 0.20)
    fix_feat = _fuse(fixed, fixed_fg, "reference", 0.20, 0.32)
    del mean_1C, basis_Ck
    pca_info = {
        "token_grid": [int(feat_h), int(feat_w)],
        "slice_gap": gap,
        "bank_tokens": n_bank,
        "bank_total_variance": float(total_var),
        "k": int(k),
        "k_for_threshold": int(k_raw),
        "threshold_reached_within_k_max": bool(reached),
        "cumulative_explained_variance": round(cum_at_k, 4),
        "explained_variance_ratios": [round(float(r), 5) for r in ratios[:SPECTRUM_RECORD]],
    }
    return mov_feat, fix_feat, pca_info


# ---------------------------------------------------------------------------
# 3. Cross-volume variance-ratio channel weights
# ---------------------------------------------------------------------------


def _mask_to_feature_grid(mask, feat_shape_hwz):
    from skimage.transform import resize

    return resize(np.asarray(mask, dtype=np.float32), feat_shape_hwz, order=1,
                  anti_aliasing=False, preserve_range=True) > 0.5


def variance_ratio_weights(mov_feat, fix_feat, moving_fg, fixed_fg, drop_ratio, min_kept):
    """
    r_k = min(Var_F,k, Var_M,k) / max(...) over each volume's own foreground;
    w_k = sqrt(r_k); channels with r_k < drop_ratio are dropped (keeping at least
    ``min_kept``, those with the largest r_k). Returns (kept_idx, weights, info).
    """
    shp = mov_feat.shape[:3]
    m_fg = _mask_to_feature_grid(moving_fg, shp)
    f_fg = _mask_to_feature_grid(fixed_fg, shp)
    if m_fg.sum() < 8 or f_fg.sum() < 8:
        m_fg = np.ones(shp, dtype=bool)
        f_fg = np.ones(shp, dtype=bool)
    var_m = mov_feat[m_fg].var(axis=0).astype(np.float64)
    var_f = fix_feat[f_fg].var(axis=0).astype(np.float64)
    r = np.minimum(var_m, var_f) / np.maximum(np.maximum(var_m, var_f), 1e-12)
    keep = np.flatnonzero(r >= float(drop_ratio))
    if keep.size < int(min_kept):
        keep = np.sort(np.argsort(-r)[: int(min_kept)])
    weights = np.sqrt(r[keep])
    info = {
        "variance_fixed": [round(float(v), 6) for v in var_f],
        "variance_moving": [round(float(v), 6) for v in var_m],
        "ratio": [round(float(v), 4) for v in r],
        "kept_channels": [int(i) for i in keep],
        "dropped_channels": [int(i) for i in np.setdiff1d(np.arange(len(r)), keep)],
        "weights": [round(float(v), 4) for v in weights],
        "drop_ratio": float(drop_ratio),
    }
    return keep, weights.astype(np.float32), info


# ---------------------------------------------------------------------------
# 5. Resolution-gated loss
# ---------------------------------------------------------------------------


def mind_ssc(img, radius=MIND_RADIUS, dilation=MIND_DILATION):
    """
    MIND-SSC self-similarity context descriptor (Heinrich et al., MICCAI 2013),
    12 channels, as in the public ConvexAdam / Learn2Reg implementation.
    img: [N, 1, D, H, W] → [N, 12, D, H, W]. Differentiable.
    """
    import torch
    import torch.nn.functional as F

    dev, dt = img.device, img.dtype
    six = torch.tensor([[0, 1, 1], [1, 1, 0], [1, 0, 1], [1, 1, 2], [2, 1, 1], [1, 2, 1]],
                       dtype=torch.long, device=dev)
    diff = six.unsqueeze(1) - six.unsqueeze(0)
    dist = (diff * diff).sum(-1)
    x, y = torch.meshgrid(torch.arange(6, device=dev), torch.arange(6, device=dev), indexing="ij")
    sel = (x > y) & (dist == 2)
    shift1 = six.unsqueeze(1).repeat(1, 6, 1)[sel]
    shift2 = six.unsqueeze(0).repeat(6, 1, 1)[sel]
    k1 = torch.zeros(12, 1, 3, 3, 3, device=dev, dtype=dt)
    k2 = torch.zeros(12, 1, 3, 3, 3, device=dev, dtype=dt)
    idx = torch.arange(12, device=dev)
    k1.view(-1)[idx * 27 + shift1[:, 0] * 9 + shift1[:, 1] * 3 + shift1[:, 2]] = 1
    k2.view(-1)[idx * 27 + shift2[:, 0] * 9 + shift2[:, 1] * 3 + shift2[:, 2]] = 1
    pad_img = F.pad(img, (dilation,) * 6, mode="replicate")
    ssd = (F.conv3d(pad_img, k1, dilation=dilation) - F.conv3d(pad_img, k2, dilation=dilation)) ** 2
    ssd = F.avg_pool3d(F.pad(ssd, (radius,) * 6, mode="replicate"), radius * 2 + 1, stride=1)
    mind = ssd - ssd.min(dim=1, keepdim=True)[0]
    var = mind.mean(dim=1, keepdim=True)
    var_mean = var.mean().detach()
    var = torch.clamp(var, var_mean * 0.001, var_mean * 1000.0)
    mind = torch.exp(-mind / var)
    return mind[:, [6, 8, 1, 11, 2, 10, 0, 7, 9, 4, 5, 3]]


def _box(x, k):
    import torch.nn.functional as F

    return F.avg_pool3d(x, k, stride=1, padding=k // 2, count_include_pad=False)


def lncc_squared(a, b, k, eps=1e-5):
    """Per-voxel, per-channel squared local NCC in [0, 1] (ANTs CC convention)."""
    ma, mb = _box(a, k), _box(b, k)
    va = (_box(a * a, k) - ma * ma).clamp_min(0)
    vb = (_box(b * b, k) - mb * mb).clamp_min(0)
    cab = _box(a * b, k) - ma * mb
    return (cab * cab) / (va * vb + eps)


class DinoElasticLoss:
    """
    Resolution-gated loss for FireANTs (``custom_loss``). Channel layout of both
    images: [K kept DINOv3 PCA channels, intensity in [0, 1], (mask)].
    FireANTs calls ``set_current_scale_and_iterations`` at each level start.
    """

    def __init__(self, n_feat, weights, opts, scales, masked, feature_energy=1.0):
        import torch

        self.n_feat = int(n_feat)
        w = torch.as_tensor(np.asarray(weights, dtype=np.float32))
        self.w = w  # moved to the data device on first use
        self.w_lncc = w / w.sum().clamp_min(1e-8)
        self.feature_metric = opts["feature_metric"]
        self.structural_metric = opts["structural_metric"]
        self.k = int(opts["cc_kernel_size"])
        self.masked = bool(masked)
        self.feature_energy = max(float(feature_energy), 1e-8)
        self.alpha = 0.0
        # Blend weights per scale: finest gets structural_weight, each coarser blended
        # level half the previous one; the remaining (coarse) levels are DINOv3 only.
        self.alpha_by_scale = {}
        if self.structural_metric != "none" and int(opts["fine_levels"]) > 0:
            fine = sorted({int(s) for s in scales})[: int(opts["fine_levels"])]
            for rank, s in enumerate(fine):
                self.alpha_by_scale[s] = float(opts["structural_weight"]) * (0.5 ** rank)
        self.schedule_log = []

    def set_current_scale_and_iterations(self, scale, iters):
        self.alpha = float(self.alpha_by_scale.get(int(scale), 0.0))
        self.schedule_log.append({"scale": int(scale), "structural_weight": self.alpha})

    def _wmean(self, x, roi):
        if roi is None:
            return x.mean()
        return (x * roi).sum() / roi.sum().clamp_min(1e-6)

    def __call__(self, pred, target):
        n = self.n_feat
        roi = None
        if self.masked:
            roi = (pred[:, -1:] * target[:, -1:]).clamp(0.0, 1.0)
        pf, tf = pred[:, :n], target[:, :n]
        w = self.w.to(pf.device, pf.dtype).view(1, -1, *([1] * (pf.ndim - 2)))
        if self.feature_metric == "cosine":
            a, b = pf * w, tf * w
            cos = (a * b).sum(1, keepdim=True) / (
                a.norm(dim=1, keepdim=True) * b.norm(dim=1, keepdim=True) + 1e-6)
            l_feat = 1.0 - self._wmean(cos, roi)
        elif self.feature_metric == "mse":
            sq = (w * w * (pf - tf) ** 2).sum(1, keepdim=True) / self.feature_energy
            l_feat = self._wmean(sq, roi)
        else:  # lncc
            wl = self.w_lncc.to(pf.device, pf.dtype).view(1, -1, *([1] * (pf.ndim - 2)))
            cc = (lncc_squared(pf, tf, self.k) * wl).sum(1, keepdim=True)
            l_feat = 1.0 - self._wmean(cc, roi)
        if self.alpha <= 0.0:
            return l_feat
        pi, ti = pred[:, n:n + 1], target[:, n:n + 1]
        if self.structural_metric == "mind":
            d = ((mind_ssc(pi) - mind_ssc(ti)) ** 2).mean(1, keepdim=True)
            l_struct = self._wmean(d, roi)
        else:
            l_struct = 1.0 - self._wmean(lncc_squared(pi, ti, self.k), roi)
        return (1.0 - self.alpha) * l_feat + self.alpha * l_struct


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def _zoom(arr, factor, order):
    from scipy.ndimage import zoom

    if factor >= 0.999:
        return np.asarray(arr, dtype=np.float32 if order else bool)
    if order == 0:
        return zoom(np.asarray(arr, dtype=np.uint8), factor, order=0, mode="nearest", grid_mode=True) > 0
    return zoom(np.asarray(arr, dtype=np.float32), factor, order=1, grid_mode=True)


def _features_to_grid(feat_hwzk, grid_xyz, device):
    """(feat_h, feat_w, Z_enc, K) → torch [1, K, Z, Y, X] on ``grid_xyz`` (voxel-centre aligned)."""
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(np.ascontiguousarray(feat_hwzk.transpose(3, 0, 1, 2))).unsqueeze(0).to(device)
    t = F.interpolate(t, size=tuple(int(s) for s in grid_xyz), mode="trilinear", align_corners=False)
    return t.permute(0, 1, 4, 3, 2).contiguous()


def run_dino_elastic_registration(
    fixed_image,
    moving_image,
    fixed_fg,
    moving_fg,
    opts: dict,
    fixed_mask=None,
    moving_mask=None,
    affine_initialization: bool = False,
    progress: ProgressCallback = None,
    scan_name=None,
):
    """
    DINOv3 feature-space SyN of ``moving_image`` onto ``fixed_image``.

    fixed_image / moving_image: ANTs images on the view's registration grid,
    min-max normalized to [-1, 1]. fixed_fg / moving_fg: boolean foreground on the
    same grid (the platform's threshold or mask), used for the PCA bank and the
    variance ratios. fixed_mask / moving_mask: optional ANTs ROI masks ("Use mask").

    Returns the gpuElastic result dict (fwdtransforms, invtransforms, compute,
    engine_result).
    """
    import torch
    from fireants.io.image import BatchedImages

    from .dinoRegRigid import _release_dinov2_vram
    from .gpuRigid import _quiet_fireants_library_output

    device = ge.ensure_gpu_elastic_cuda(TAG)
    t0 = time.time()
    scales, iterations = ge.active_levels(opts["scales"], opts["iterations"])
    if not scales:
        raise ge.GpuElasticError(f"{TAG}: every pyramid level has 0 iterations.")

    def _stage_progress(state):
        if progress is not None:
            progress(state)

    # Steps 1-2 on the encode grid (shrunk so the longest side <= encode_max_side).
    fixed_np = fixed_image.numpy().astype(np.float32)
    moving_np = moving_image.numpy().astype(np.float32)
    enc_factor = min(1.0, float(opts["encode_max_side"]) / float(max(fixed_np.shape)))
    fixed_e, moving_e = _zoom(fixed_np, enc_factor, 1), _zoom(moving_np, enc_factor, 1)
    fixed_fg_e, moving_fg_e = _zoom(fixed_fg, enc_factor, 0), _zoom(moving_fg, enc_factor, 0)
    del fixed_np, moving_np
    _log(scan_name, f"encode grid {tuple(fixed_e.shape)} (factor {enc_factor:.3f}); "
                    f"foreground fixed {fixed_fg_e.mean() * 100:.1f}% moving {moving_fg_e.mean() * 100:.1f}%")
    t_enc = time.time()
    try:
        mov_feat, fix_feat, pca_info = encode_pair_triplanar_adaptive(
            moving_e, fixed_e, moving_fg_e, fixed_fg_e, opts, scan_name=scan_name, progress=_stage_progress)
    finally:
        # The deformable stage needs the VRAM; the encoder reloads for the next scan.
        _release_dinov2_vram()
    seconds_encode = time.time() - t_enc

    # Step 3.
    keep, weights, ratio_info = variance_ratio_weights(
        mov_feat, fix_feat, moving_fg_e, fixed_fg_e, opts["drop_ratio"], opts["min_kept_channels"])
    mov_feat, fix_feat = mov_feat[..., keep], fix_feat[..., keep]
    f_fg_feat = _mask_to_feature_grid(fixed_fg_e, fix_feat.shape[:3])
    feature_energy = float((fix_feat[f_fg_feat] ** 2 * weights ** 2).sum(axis=1).mean()) if f_fg_feat.any() else 1.0
    _log(scan_name, f"variance-ratio filter: kept {len(keep)}/{len(ratio_info['ratio'])} channels, "
                    f"weights {', '.join(f'{v:.2f}' for v in weights)}")
    del fixed_e, moving_e, moving_fg_e
    n_feat = int(len(keep))
    masked = fixed_mask is not None or moving_mask is not None

    # Step 4-5: FireANTs SyN with the resolution-gated loss.
    struct_bpv = BYTES_PER_VOXEL_STRUCT if opts["structural_metric"] != "none" else 0
    bpv = (n_feat + 2) * BYTES_PER_CHANNEL_VOXEL + BYTES_PER_VOXEL_WARPS + struct_bpv
    if opts["feature_metric"] == "lncc":
        bpv += n_feat * 4 * 6
    factor, budget, free_bytes = ge.plan_optimization_grid(
        fixed_image.shape, bpv, opts["max_registration_voxels"], device, scan_name, tag=TAG)
    attempts = 0
    while True:
        try:
            torch.cuda.reset_peak_memory_stats(device)
            fixed_g = ge.shrink_ants_image(fixed_image, factor)
            moving_g = ge.shrink_ants_image(moving_image, factor)
            fixed_m = ge.shrink_ants_image(fixed_mask, factor, is_mask=True)
            moving_m = ge.shrink_ants_image(moving_mask, factor, is_mask=True)
            grid = tuple(int(s) for s in fixed_g.shape)
            lvl_scales, lvl_iters = ge.drop_too_small_levels(scales, iterations, grid)
            _log(scan_name, f"SyN on grid {grid} (shrink {factor:.3f}), K={n_feat}, scales {lvl_scales}, "
                            f"iterations {lvl_iters}, feature {opts['feature_metric']}, "
                            f"structural {opts['structural_metric']}")

            # Intensity in [0, 1] carries the FireANTs geometry; features and mask are stacked onto it.
            fixed_fa = ge.ants_to_fireants_image(fixed_g, device, minus1_to_unit=True)
            moving_fa = ge.ants_to_fireants_image(moving_g, device, minus1_to_unit=True)
            for img, feat in ((fixed_fa, fix_feat), (moving_fa, mov_feat)):
                img.array = torch.cat([_features_to_grid(feat, grid, device), img.array], dim=1)
                img.channels = int(img.array.shape[1])
            if masked:
                fixed_fa = ge.attach_mask_channel(fixed_fa, fixed_m, device)
                moving_fa = ge.attach_mask_channel(moving_fa, moving_m, device)
            fixed_batch = BatchedImages([fixed_fa])
            moving_batch = BatchedImages([moving_fa])

            affine_share = 0.38 if affine_initialization else 0.35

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
                # Affine on the intensity channel only (same as GPU elastic), features stay for SyN.
                # Since 2026-12-07 gpuElastic._run_affine_init runs it as the ANTs affine does:
                # global correlation, unmasked (a mask channel is ignored), field-of-view units.
                aff_fixed = ge.ants_to_fireants_image(fixed_g, device, minus1_to_unit=True)
                aff_moving = ge.ants_to_fireants_image(moving_g, device, minus1_to_unit=True)
                if masked:
                    aff_fixed = ge.attach_mask_channel(aff_fixed, fixed_m, device)
                    aff_moving = ge.attach_mask_channel(aff_moving, moving_m, device)
                aff_opts = {"scales": lvl_scales, "affine_iterations": [200, 100, 50, 0][-len(lvl_scales):],
                            "loss_type": "cc", "affine_lr": 3e-3, "cc_kernel_size": opts["cc_kernel_size"]}
                init_affine = ge._run_affine_init(BatchedImages([aff_fixed]), BatchedImages([aff_moving]),
                                                  aff_opts, masked, scan_name, _sub(0.35, 0.38))
                del aff_fixed, aff_moving

            loss = DinoElasticLoss(n_feat, weights, opts, lvl_scales, masked, feature_energy)
            with _quiet_fireants_library_output(scan_name):
                reg = ge._build_deformable(
                    "syn", lvl_scales, lvl_iters, fixed_batch, moving_batch, opts,
                    "masked_custom" if masked else "custom", init_affine,
                    custom_loss=loss,
                    convergence=DINO_CONVERGENCE,
                )
                tracker = ge.ProgressLoss(reg.loss_fn, lvl_scales, lvl_iters, _sub(affine_share, 0.97), metric=None)
                reg.loss_fn = tracker
                reg.optimize()
                tracker.finish()

            run_dir = ge.new_run_dir()
            fwd_path = os.path.join(run_dir, "dinoelastic0Warp.nii.gz")
            inv_path = os.path.join(run_dir, "dinoelastic0InverseWarp.nii.gz")
            with _quiet_fireants_library_output(scan_name):
                reg.save_as_ants_transforms([fwd_path])
            seconds_opt = time.time() - t0 - seconds_encode
            del reg, fixed_batch, moving_batch, fixed_fa, moving_fa
            torch.cuda.empty_cache()
            break
        except RuntimeError as exc:
            if not ge.is_oom(exc) or attempts >= ge.OOM_RETRIES:
                raise
            attempts += 1
            oom_text = str(exc).splitlines()[0][:200]
        reg = fixed_batch = moving_batch = fixed_fa = moving_fa = None
        torch.cuda.empty_cache()
        factor = factor * float(np.cbrt(0.5))
        _log(scan_name, f"CUDA out of memory ({oom_text}); retrying on a smaller grid (shrink {factor:.3f})")

    _stage_progress({"stage": "inverting the deformation field", "fraction": 0.97})
    ge.invert_warp_itk(fwd_path, inv_path)
    regularity = ge.jacobian_statistics(fwd_path)
    _log(scan_name, f"forward warp regularity: folding {regularity['folding_fraction'] * 100:.3f}% "
                    f"min|J| {regularity['min_jacobian']:.3f} SDlogJ {regularity['sd_log_jacobian']:.3f}")
    seconds = time.time() - t0
    from .dinoReg.loader import HF_MODEL_ID

    engine_result = {
        "engine": ENGINE_LABEL,
        "encoder": HF_MODEL_ID,
        "encoder_precision": "float16 autocast",
        "fireants_version": ge.fireants_version(),
        "encode_grid_factor": round(enc_factor, 4),
        "pca": pca_info,
        "channel_filter": ratio_info,
        "optimization_grid": list(grid),
        "optimization_shrink": round(float(factor), 4),
        "voxel_budget": int(budget),
        "free_vram_gb": None if not free_bytes else round(free_bytes / 1024 ** 3, 2),
        "oom_retries": int(attempts),
        "scales_run": list(lvl_scales),
        "iterations_max": list(lvl_iters),
        "levels": tracker.level_log,
        "loss_schedule": loss.schedule_log,
        "affine_initialization": bool(affine_initialization),
        # How the affine was found (gpuElastic.affine_init_record; since 2026-12-07).
        "affine_init": ge.affine_init_record(init_affine, "cc"),
        "masked": bool(masked),
        "inverse": "ITK fixed-point inversion of the forward field (initial estimate -u)",
        "regularity": regularity,
        "encode_seconds": round(seconds_encode, 1),
        "optimization_seconds": round(seconds_opt, 1),
    }
    compute = ge.gpu_compute_record(
        device, seconds, fixed_g, precision="float16 autocast (DINOv3 encoder), float32 (SyN)",
        extra={"engine": ENGINE_LABEL})
    return {"fwdtransforms": [fwd_path], "invtransforms": [inv_path],
            "compute": compute, "engine_result": engine_result}
