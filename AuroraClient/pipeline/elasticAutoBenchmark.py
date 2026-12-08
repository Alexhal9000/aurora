"""
Benchmark-based automatic settings for GPU elastic registration (FireANTs), Aurora 2026-11-27.

The elastic menu's third mode beside Guided and Manual ("Benchmark (automatic)"), run
after the method is chosen. Instead of asking the questionnaire, it measures what the
data can answer on a seeded random sample of the project, derives a few candidate
configurations, runs short pilot registrations with the real GPU elastic code path, scores
them, and returns the configuration to preselect, with a table and the reasons.

Stages
------
Tissue-agnostic: "foreground" is everything above each edit's own threshold
(editThresholds.resolve_edit_threshold), whatever the project images.

1. Measurements (no registration) on rigidly aligned subjects vs the reference, on a
   reduced grid (MEASURE_MAX_VOXELS):
     start_ncc     Pearson NCC inside the reference foreground (similarity before elastic)
     start_nmi     normalized mutual information (H1 + H2) / H12, 64 bins, same voxels
     start_dice    Dice of the thresholded foregrounds (each edit's own threshold)
     slope, offset quantile-quantile fit of foreground intensities (5..95 %), offset as a
                   fraction of the reference foreground range (intensity consistency)
     extra_frac    subject foreground outside the dilated reference foreground (structures
                   present in the subject only); missing_frac the reverse
     noise_rel     robust noise (MAD of a Laplacian residual) / foreground intensity spread
   Sequential sampling: subjects in a seeded random order; at least MIN_SAMPLE, then one
   more at a time until every measurement's 95 % confidence interval is narrower than its
   tolerance or no longer straddles its decision threshold, or the cap
   min(MAX_SAMPLE, max(MIN_SAMPLE, 20 % of the eligible subjects)).
2. The means map to the guided questionnaire's answers (elasticDecisionTree.js facts:
   contrast, intensity, clean, variability, highKind, maskNeeded; priority comes from the
   user), and the same rules (mirrored below from resolveElasticDecision and
   gpuElastic.recommend_gpu_elastic_settings) give the base configuration. Up to
   MAX_CANDIDATES candidates: the base plus one-step neighbours (level, Use mask, fused
   kernels), each checked against the GPU plan.
3. Pilots: every candidate on up to PILOT_SUBJECTS sampled subjects, with
   gpuElastic.run_gpu_elastic_registration at one reduced grid (Downscale to fit with a
   PILOT_MAX_VOXELS cap, so every pilot runs at the same voxel size), the view's masks
   (reference foreground dilated 20 voxels, reference-only) and affine initialization as
   configured. Pilot warps live in the engine's temp run folders and are deleted after
   scoring; nothing is written into the subjects.
4. Scoring on the pilot grid, every pilot (owner's choice 2026-12-03: measured from the
   REFERENCE side, so extra anatomy in a subject, which biases Dice and the union-mask NCC,
   does not decide; Dice is still reported, never used):
     ncc       Pearson NCC of the intensities inside the reference foreground
               (reference > its threshold), ncc_in_reference.
     surface   mean distance surface_mean_mm of the reference's outer-shell vertices to the
               warped subject's surface, as surface_score = 1 / (1 + surface_mean_mm /
               subject voxel size) (1 = perfect; in subject voxels, so resolution-independent),
               and, reported only, the share of those vertices within 6 subject voxels
               ("surface"; surface_from_reference). The reference shell is the
               app's (marching cubes, Gaussian sigma 0.3, ALPACA outer shell), built once per
               grid; the subject surface is its whole mesh, so subject-only structures
               neither add error nor hide the reference surface. Note: the app's stored
               elastic_surface_distance measures the other direction (subject shell to
               reference shell).
     quick     (ncc + surface_score) / 2, the main score. Since 2026-12-03 (owner): the
               6-voxel share used before saturated at 1.0 on every run and so never separated
               candidates; the mean distance does.
     regularity folding above MAX_FOLDING_PCT disqualifies; when accuracy cannot separate
               the top setups, the user's priority decides (final_tiebreak).
   The best mean quick score wins if it beats the runner-up by more than the
   between-subject spread of the paired differences (mean > SD). Otherwise the mean
   reference-surface distance of the top 2 decides by the same rule (lower wins), and if
   that is not clear either, the priority among the equally accurate setups. Landmarks are
   never used: in Aurora they are the downstream product of registration-based
   propagation, so they cannot judge it.
5. Optional confirmation: the winner once on one subject at full resolution (or
   downscaled if full resolution does not fit), scored exactly like the app (full grid).

Measurements and pilots are advisory: their thresholds are provisional, recorded with the
result, and every chosen setting stays editable in the menu. FireANTs only for now.
"""

from __future__ import annotations

import math
import os
import random
import shutil
import time
from typing import Callable, Dict, List, Optional

import numpy as np

# Reduced grids (voxels) for the measurements and the pilots.
MEASURE_MAX_VOXELS = 4_000_000
PILOT_MAX_VOXELS = 8_000_000

# Sequential sampling.
MIN_SAMPLE = 3
MAX_SAMPLE = 8
SAMPLE_FRACTION = 0.20
DEFAULT_SEED = 20261127

# Pilots.
PILOT_SUBJECTS = 3
MAX_CANDIDATES = 4
MAX_FOLDING_PCT = 0.5
# Relative SD log|J| difference that counts as "more regular" when accuracy is equal.
REGULARITY_MARGIN = 0.10
# Predicted time of a double pass relative to one pass (second pass skips the coarsest level).
DOUBLE_PASS_TIME_FACTOR = 1.75
# Balanced priority: a slower tied candidate wins only when its SD log|J| is this much lower.
BALANCED_REGULARITY_MARGIN = 0.25
# Stage timings: see the time model (DEFAULT_RATES, per-machine calibration) further down.
TIME_BUDGETS = {"5": 300, "10": 600, "confident": None}
DEFAULT_TIME_BUDGET = "10"

# Provisional decision thresholds (questionnaire answers from measurements) and the
# confidence-interval tolerances of the sequential sampling. Recorded with every result.
THRESHOLDS = {
    "contrast_ncc_max": 0.10,      # different-looking tissue: low NCC ...
    "contrast_nmi_min": 1.15,      # ... but structured joint histogram
    "identical_slope_dev": 0.05,   # intensities match voxel for voxel
    "identical_offset_rel": 0.03,
    "clean_noise_rel": 0.03,       # little noise
    "variability_low_dice": 0.80,  # start Dice >= : small shape differences
    "variability_high_dice": 0.60,  # start Dice <  : large
    "unrecognizable_frac": 0.15,   # extra / missing structure fraction: hard to match
    "mask_extra_frac": 0.05,       # extra structure fraction: Use mask
}
TOLERANCES = {
    "start_dice": 0.03, "start_ncc": 0.05, "slope": 0.05, "offset_rel": 0.02,
    "extra_frac": 0.02, "missing_frac": 0.02, "noise_rel": 0.01, "start_nmi": 0.03,
}
DECISION_MEASURES = {  # measurement -> thresholds it is compared with
    "start_dice": ("variability_low_dice", "variability_high_dice"),
    "extra_frac": ("mask_extra_frac", "unrecognizable_frac"),
    "noise_rel": ("clean_noise_rel",),
    "start_ncc": ("contrast_ncc_max",),
}

# FireANTs levels, mirrored from elasticDecisionTree.js FIREANTS_RECIPES (keep in sync).
FIREANTS_RECIPES = {
    1: {"scales": [4, 2, 1], "iterations": [100, 50, 25], "optimizer_lr": 0.5, "smooth_grad_sigma": 1.0, "smooth_warp_sigma": 0.5},
    2: {"scales": [8, 4, 2, 1], "iterations": [100, 70, 50, 20], "optimizer_lr": 0.5, "smooth_grad_sigma": 1.0, "smooth_warp_sigma": 0.5},
    3: {"scales": [8, 4, 2, 1], "iterations": [200, 150, 100, 50], "optimizer_lr": 0.5, "smooth_grad_sigma": 1.0, "smooth_warp_sigma": 0.5},
    4: {"scales": [8, 4, 2, 1], "iterations": [200, 150, 100, 50], "optimizer_lr": 0.5, "smooth_grad_sigma": 2.0, "smooth_warp_sigma": 0.5},
    5: {"scales": [8, 4, 2, 1], "iterations": [300, 200, 150, 75], "optimizer_lr": 0.5, "smooth_grad_sigma": 2.0, "smooth_warp_sigma": 0.5},
}
VALIDATED_LEVELS = (2, 3, 4)
LOSS_BY_FAMILY = {"cc": "cc", "mattes": "mi", "demons": "mse"}

ProgressCallback = Optional[Callable[[dict], None]]


class AutoBenchmarkError(RuntimeError):
    """The benchmark cannot run (no eligible subjects, no GPU, ...)."""


def log(message):
    print(f"[Elastic auto-benchmark] {message}")


# ---------------------------------------------------------------------------
# Project access (read-only)
# ---------------------------------------------------------------------------

def _scan_json(directory, scan):
    import json

    path = os.path.join(directory, "extracted", scan, f"{scan}.json")
    with open(path, "r") as fh:
        return json.load(fh)


MIN_ELIGIBLE = 3


def eligible_subjects(directory, reference, subjects=None, flag_filter="off"):
    """
    Subjects the elastic run would register now, in name order, using
    ElasticRegistrationView's own rules: not the reference, not faulty, voxel volumes only
    (preserved meshes go through mesh elastic), not already elastically registered
    (completed registrations are skipped), the menu's flag filter, no linked children,
    and a NIfTI volume on the reference grid. ``subjects`` (the file explorer's current
    filtered list) only narrows that set, exactly like the run's ``subjects`` parameter.
    Read-only: unlike the run, interrupted registrations are not scrubbed here.
    Returns (names, ref_path, ref_shape, counts).
    """
    import nibabel as nib

    from .batch_flag_filter import apply_flag_filter, load_flagged_subject_names
    from .coordinateFrames import list_extracted_scan_names, partition_voxel_and_preserved_mesh_scans
    from .linkedScans import filter_out_linked_children
    from .views import _has_complete_voxel_elastic_registration, _latest_registration_volume

    ref_path = _latest_registration_volume(directory, reference)
    if not ref_path:
        raise AutoBenchmarkError(f"No volume found for the reference {reference}.")
    ref_shape = tuple(int(n) for n in nib.load(ref_path).header.get_data_shape()[:3])

    names = [s for s in list_extracted_scan_names(directory) if s != reference]
    names = [s for s in names if not _faulty(directory, s)]
    names, _meshes = partition_voxel_and_preserved_mesh_scans(directory, names)
    n_unregistered_before = len(names)
    names = [s for s in names if not _has_complete_voxel_elastic_registration(directory, s)]
    n_registered = n_unregistered_before - len(names)
    names = apply_flag_filter(names, load_flagged_subject_names(directory), flag_filter or "off")
    names = filter_out_linked_children(directory, names)
    n_project = len(names)
    in_filter = None
    if isinstance(subjects, (list, tuple)):
        wanted = {s for s in subjects if isinstance(s, str)}
        in_filter = len(wanted)
        names = [s for s in names if s in wanted]
    out = []
    for scan in names:
        path = _latest_registration_volume(directory, scan)
        if not path:
            continue
        try:
            shape = tuple(int(n) for n in nib.load(path).header.get_data_shape()[:3])
        except Exception:  # noqa: BLE001 - unreadable volume: not eligible
            continue
        if shape == ref_shape:
            out.append(scan)
    counts = {"eligible": len(out), "unregistered_in_project": n_project, "already_registered": n_registered,
              "in_filter": in_filter, "flag_filter": flag_filter or "off"}
    return sorted(out), ref_path, ref_shape, counts


def _faulty(directory, scan):
    try:
        return bool(_scan_json(directory, scan).get("faulty", False))
    except (OSError, ValueError):
        return True


def load_scan(directory, scan):
    """
    (ANTs image of the latest non-elastic edit, that edit's threshold, path, voxel size).

    The threshold is the project's own per-edit value (editThresholds.resolve_edit_threshold,
    the backend twin of what the UI shows for that edit), so the foreground is whatever
    tissue the project thresholds; nothing here assumes a tissue type.
    """
    import ants

    from .editThresholds import resolve_edit_threshold
    from .views import _latest_registration_volume

    path = _latest_registration_volume(directory, scan)
    meta = _scan_json(directory, scan)
    scan_dir = os.path.join(directory, "extracted", scan)
    thr = resolve_edit_threshold(meta, scan_dir, scan, os.path.basename(path))
    if thr is None:
        thr = meta.get("threshold")
    img = ants.image_read(path)
    voxel = meta.get("voxel_size") or float(img.spacing[0])
    return img, float(thr), path, float(voxel)


def _shrink_array(arr, max_voxels, order=1):
    from scipy.ndimage import zoom

    n = int(np.prod(arr.shape))
    if n <= max_voxels:
        return arr.astype(np.float32), 1.0
    f = float(np.cbrt(max_voxels / float(n)))
    return zoom(arr.astype(np.float32), f, order=order, grid_mode=True), f


# ---------------------------------------------------------------------------
# Stage 1: measurements
# ---------------------------------------------------------------------------

def _nmi(a, b, bins=64):
    h, _, _ = np.histogram2d(a, b, bins=bins)
    p = h / max(h.sum(), 1)
    px, py = p.sum(1), p.sum(0)
    ent = lambda q: -float(np.sum(q[q > 0] * np.log(q[q > 0])))
    hxy = ent(p)
    return (ent(px) + ent(py)) / hxy if hxy > 0 else 1.0


# Stage-1 measurements cached for the engine's lifetime, keyed by both volumes' paths,
# modification times and thresholds (and the measurement grid), so the run reuses what
# the menu's dry run already measured and an edit (new file / mtime) invalidates it.
_MEASURE_CACHE: Dict[tuple, dict] = {}
_MEASURE_CACHE_MAX = 512


def _measure_key(ref_path, ref_thr, mov_path, mov_thr):
    def stamp(path):
        try:
            return os.path.getmtime(path)
        except OSError:
            return None
    return (ref_path, stamp(ref_path), float(ref_thr), mov_path, stamp(mov_path), float(mov_thr), MEASURE_MAX_VOXELS)


def measure_subject(ref_arr, ref_thr, mov_arr, mov_thr):
    """Stage-1 measurements of one rigidly aligned subject vs the reference (same grid)."""
    from scipy import ndimage

    ref_fg = ref_arr > ref_thr
    mov_fg = mov_arr > mov_thr
    a, b = ref_arr[ref_fg].astype(np.float64), mov_arr[ref_fg].astype(np.float64)
    if a.size < 100:
        raise AutoBenchmarkError("reference foreground too small on the measurement grid")
    ac, bc = a - a.mean(), b - b.mean()
    ncc = float((ac * bc).sum() / max(np.sqrt((ac * ac).sum() * (bc * bc).sum()), 1e-12))
    inter = np.logical_and(ref_fg, mov_fg).sum()
    dice = float(2.0 * inter / max(ref_fg.sum() + mov_fg.sum(), 1))
    q = np.linspace(5, 95, 19)
    qa = np.percentile(ref_arr[ref_fg], q)
    qb = np.percentile(mov_arr[mov_fg], q) if mov_fg.sum() > 100 else qa
    slope, offset = np.polyfit(qa, qb, 1)
    ref_range = max(float(qa[-1] - qa[0]), 1e-6)
    dil = 3
    ref_dil = ndimage.binary_dilation(ref_fg, iterations=dil)
    mov_dil = ndimage.binary_dilation(mov_fg, iterations=dil)
    extra = float(np.logical_and(mov_fg, ~ref_dil).sum() / max(mov_fg.sum(), 1))
    missing = float(np.logical_and(ref_fg, ~mov_dil).sum() / max(ref_fg.sum(), 1))
    # Noise from the high-pass (Laplacian) residual inside the subject's own foreground
    # (dilated): over the whole volume, extracted scans with a zero background give MAD 0.
    lap = ndimage.laplace(mov_arr.astype(np.float32))
    region = mov_dil if mov_dil.sum() > 100 else np.ones_like(mov_fg)
    lap_r = lap[region]
    mad = float(np.median(np.abs(lap_r - np.median(lap_r))))
    spread = max(float(np.percentile(mov_arr[mov_fg], 95) - np.percentile(mov_arr[mov_fg], 5)), 1e-6) \
        if mov_fg.sum() > 100 else ref_range
    return {
        "start_ncc": ncc,
        "start_nmi": _nmi(a, b),
        "start_dice": dice,
        "slope": float(slope),
        "offset_rel": float(offset / ref_range),
        "extra_frac": extra,
        "missing_frac": missing,
        "noise_rel": 1.4826 * mad / spread,
    }


def _ci_halfwidth(values):
    n = len(values)
    if n < 2:
        return float("inf")
    from scipy import stats

    return float(stats.t.ppf(0.975, n - 1) * np.std(values, ddof=1) / math.sqrt(n))


def sampling_settled(per_subject):
    """True when every measurement is precise enough or clearly on one side of its thresholds."""
    status = {}
    for key, tol in TOLERANCES.items():
        vals = [m[key] for m in per_subject]
        mean, hw = float(np.mean(vals)), _ci_halfwidth(vals)
        clear = all(abs(mean - THRESHOLDS[t]) > hw for t in DECISION_MEASURES.get(key, ()))
        status[key] = {"mean": round(mean, 4), "ci95_halfwidth": round(hw, 4), "tolerance": tol,
                       "settled": bool(hw <= tol or (key in DECISION_MEASURES and clear))}
    return all(s["settled"] for s in status.values()), status


def facts_from_measurements(means, priority=None):
    """Questionnaire answers (elasticDecisionTree.js facts) from the mean measurements."""
    t = THRESHOLDS
    f = {}
    f["contrast"] = "different" if (means["start_ncc"] < t["contrast_ncc_max"]
                                    and means["start_nmi"] > t["contrast_nmi_min"]) else "same"
    if f["contrast"] == "same":
        f["intensity"] = "identical" if (abs(means["slope"] - 1) < t["identical_slope_dev"]
                                         and abs(means["offset_rel"]) < t["identical_offset_rel"]) else "related"
        if f["intensity"] == "identical":
            f["clean"] = means["noise_rel"] < t["clean_noise_rel"]
    d = means["start_dice"]
    f["variability"] = "low" if d >= t["variability_low_dice"] else ("high" if d < t["variability_high_dice"] else "moderate")
    if f["variability"] == "high":
        f["highKind"] = "unrecognizable" if max(means["extra_frac"], means["missing_frac"]) > t["unrecognizable_frac"] \
            else "local"
    f["maskNeeded"] = bool(means["extra_frac"] > t["mask_extra_frac"])
    f["priority"] = priority if priority in ("speed", "balanced", "accuracy") else "balanced"
    return f


def resolve_from_facts(f):
    """resolveElasticDecision (elasticDecisionTree.js) for FireANTs: loss family, level, affine."""
    if f.get("contrast") == "different":
        family = "mattes"
    elif f.get("intensity") == "identical" and f.get("clean") and f.get("priority") == "speed":
        family = "demons"
    else:
        family = "cc"
    level = 4 if f.get("variability") == "high" else 3
    if f.get("variability") == "high" and f.get("highKind") == "size":
        level = 3
    if f.get("priority") == "speed":
        level -= 1
    if f.get("priority") == "accuracy":
        level += 1
    level = max(1, min(5, level))
    affine = not (f.get("variability") == "low" and f.get("priority") == "speed")
    return {"loss_type": LOSS_BY_FAMILY[family], "level": level, "affine": affine}


# ---------------------------------------------------------------------------
# Stage 2: candidates
# ---------------------------------------------------------------------------

def _candidate(level, loss, affine, mask, fused, label, double_pass=False):
    return {"label": label, "level": int(level), "loss_type": loss, "affine_initialization": bool(affine),
            "use_mask": bool(mask), "use_fused_kernels": bool(fused), "double_pass": bool(double_pass)}


def build_candidates(facts, fused_available):
    """Base configuration from the questionnaire rules plus up to three one-step neighbours."""
    from .gpuElastic import FUSED_KERNELS_DEFAULT_ON, masked_fused_supported

    r = resolve_from_facts(facts)
    mask = bool(facts.get("maskNeeded"))
    fused_ok = fused_available and r["loss_type"] == "cc"
    # The base follows the app's default (gpuElastic.FUSED_KERNELS_DEFAULT_ON, on since
    # 2026-12-01; else only for the Speed priority); a "fused kernels on" neighbour below
    # still pilots the other path. With or without "Use mask" since 2026-12-03 (masked fused
    # CC fixed by the PR #117 gradient scaling, gpuElastic.masked_fused_supported), so every
    # candidate, the "Use mask on/off" neighbour included, runs the same kernels as the base.
    # Without the fix a masked candidate stays lean (the engine's plan would fall back anyway).
    fused = fused_ok and (FUSED_KERNELS_DEFAULT_ON or facts.get("priority") == "speed")
    mask_fused_ok = masked_fused_supported() if fused_ok else False

    def fused_with(m):
        return fused and (not m or mask_fused_ok)
    base = _candidate(r["level"], r["loss_type"], r["affine"], mask, fused_with(mask), "base (questionnaire rules)")
    out = [base]
    lv = base["level"]
    # Extreme shape differences (measured variability "high", not just size): pilot a FireANTs
    # double pass of the base (gpuElastic.run_gpu_elastic_double_pass), second in the list so
    # the time budget keeps it.
    if facts.get("variability") == "high" and facts.get("highKind") != "size":
        out.append(_candidate(lv, base["loss_type"], base["affine_initialization"], mask, fused_with(mask),
                              "double pass", double_pass=True))
    alt = lv + 1 if facts.get("variability") != "low" else lv - 1
    if alt not in VALIDATED_LEVELS:
        alt = lv - 1 if (lv - 1) in VALIDATED_LEVELS else lv + 1
    if alt in VALIDATED_LEVELS and alt != lv:
        out.append(_candidate(alt, base["loss_type"], base["affine_initialization"], mask, fused_with(mask),
                              f"level {alt}"))
    out.append(_candidate(lv, base["loss_type"], base["affine_initialization"], not mask,
                          fused_with(not mask), "Use mask " + ("off" if mask else "on")))
    # Fused kernels: since the PR #117 gradient fix they are as smooth and accurate as the lean
    # path (gpuElastic.FUSED_KERNELS_DEFAULT_ON, owner's decision 2026-12-01), so a "fused
    # kernels off" pilot would only spend the budget re-measuring that (2026-12-03). The "on"
    # neighbour is still piloted when the base runs lean (default switched off), with the base's
    # mask (masked only when masked_fused_supported, 2026-12-03).
    if fused_ok and not base["use_fused_kernels"] and (not mask or mask_fused_ok):
        out.append(_candidate(lv, base["loss_type"], base["affine_initialization"], mask, True,
                              "fused kernels on"))
    seen, uniq = set(), []
    for c in out:
        key = (c["level"], c["loss_type"], c["affine_initialization"], c["use_mask"], c["use_fused_kernels"],
               c["double_pass"])
        if key not in seen:
            seen.add(key)
            uniq.append(c)
    return uniq[:MAX_CANDIDATES], r


def candidate_options(c, base_opts=None, pilot=True):
    """gpu_elastic_options for a candidate (pilot: Downscale to fit with the PILOT_MAX_VOXELS cap)."""
    from .gpuElastic import normalize_gpu_elastic_options

    raw = dict(base_opts or {})
    raw.update(FIREANTS_RECIPES[c["level"]])
    raw.update({"loss_type": c["loss_type"], "use_fused_kernels": c["use_fused_kernels"]})
    if pilot:
        raw.update({"downscale_to_fit": True, "max_registration_voxels": PILOT_MAX_VOXELS,
                    "plan_note": "benchmark pilot grid"})
    return normalize_gpu_elastic_options({"gpu_elastic_options": raw})


# ---------------------------------------------------------------------------
# Stage 3-4: pilots and scoring (Aurora's own metrics)
# ---------------------------------------------------------------------------

def _warp_to(fixed_grid, moving_raw, fwd):
    """The subject (raw intensities) warped onto ``fixed_grid`` with a pilot's forward warp
    (one path, or the [W2, W1] chain of a double pass)."""
    import ants

    transforms = list(fwd) if isinstance(fwd, (list, tuple)) else [fwd]
    return ants.apply_transforms(fixed=fixed_grid, moving=moving_raw, transformlist=transforms,
                                 interpolator="linear").numpy()


def _run_candidate(c, fixed_n, moving_n, opts, fixed_mask, scan_name, progress=None):
    """One registration of a candidate (single or double pass) with the real engine code.
    progress: optional gpuElastic progress callback (live level / iteration)."""
    from .gpuElastic import run_gpu_elastic_double_pass, run_gpu_elastic_registration

    fn = run_gpu_elastic_double_pass if c.get("double_pass") else run_gpu_elastic_registration
    return fn(fixed_n, moving_n, opts, fixed_mask=fixed_mask if c["use_mask"] else None, moving_mask=None,
              affine_initialization=c["affine_initialization"], scan_name=scan_name, progress=progress)


def _regularity(out, fixed_grid):
    """
    Folding % and SD log|J| of the forward map. Single pass: the engine's own measure. Double
    pass: of the composed [W2, W1] field (ants.apply_transforms compose), so it is comparable.
    """
    er = out["engine_result"]
    if er.get("passes", 1) == 2:
        import ants

        from .gpuElastic import jacobian_statistics

        prefix = os.path.join(os.path.dirname(out["fwdtransforms"][0]), "composed_")
        comp = ants.apply_transforms(fixed=fixed_grid, moving=fixed_grid, transformlist=list(out["fwdtransforms"]),
                                     compose=prefix)
        reg = jacobian_statistics(comp)
    else:
        reg = er["regularity"]
    return round(reg["folding_fraction"] * 100, 4), round(reg["sd_log_jacobian"], 4)


def _cleanup(out):
    if out:
        for path in out["fwdtransforms"]:
            shutil.rmtree(os.path.dirname(path), ignore_errors=True)


def ncc_in_reference(ref_arr, ref_thr, warped):
    """Pearson NCC of the intensities inside the reference foreground (reference > its threshold)."""
    fg = ref_arr > ref_thr
    if int(np.count_nonzero(fg)) <= 1:
        return 0.0
    a = ref_arr[fg].astype(np.float64)
    b = warped[fg].astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def quick_metrics(ref_arr, ref_thr, warped, mov_thr):
    """
    Volume metrics of one pilot: ncc inside the reference foreground (decides, with the
    surface_score) and Dice of the thresholded foregrounds (reported only; biased by extra
    anatomy). The surface part comes from surface_from_reference; combine_quick adds it.
    """
    rf, mf = ref_arr > ref_thr, warped > mov_thr
    dice = float(2.0 * np.logical_and(rf, mf).sum() / max(rf.sum() + mf.sum(), 1))
    return {"dice": round(dice, 4), "ncc": round(ncc_in_reference(ref_arr, ref_thr, warped), 4)}


_ALPACA = None


def _alpaca():
    """One ALPACA instance for the surface scores (pipeline/ALPACA.py, the class the view uses),
    imported directly so standalone scripts need no Django settings (2026-12-03)."""
    global _ALPACA
    if _ALPACA is None:
        from .ALPACA import ALPACA
        _ALPACA = ALPACA()
    return _ALPACA


def _surface_mesh(volume, threshold, spacing_mm):
    """The app's surface: marching cubes of the Gaussian-smoothed (sigma 0.3) volume at its threshold."""
    from scipy.ndimage import gaussian_filter
    from skimage import measure

    spacing = (float(spacing_mm),) * 3 if np.isscalar(spacing_mm) else tuple(float(x) for x in spacing_mm)
    v, f, _, _ = measure.marching_cubes(gaussian_filter(volume, sigma=0.3), level=threshold, spacing=spacing)
    return v, f[:, ::-1]


def reference_outer_shell(ref_arr, ref_thr, spacing_mm):
    """Vertices of the reference's outer shell (ALPACA.get_outer_mesh), once per grid; None on failure."""
    import contextlib
    import io

    alpaca = _alpaca()

    try:
        # ALPACA's outer-shell extraction prints its visibility votes (hundreds of lines).
        with contextlib.redirect_stdout(io.StringIO()):
            v, f = _surface_mesh(ref_arr, ref_thr, spacing_mm)
            ov, _of = alpaca.get_outer_mesh(v, f)
        return np.asarray(ov, dtype=np.float64)
    except Exception as exc:  # noqa: BLE001 - scored as 0 below, and logged
        log(f"reference outer shell failed: {exc}")
        return None


def surface_from_reference(ref_shell, warped, mov_thr, spacing_mm, subject_voxel_mm):
    """
    Reference-side surface agreement of one warped subject: distance of every reference
    outer-shell vertex to the subject's whole surface. Returns {"surface": share of the
    reference vertices within 6 subject voxels (reported only), "surface_mean_mm": mean
    distance, "surface_score": 1 / (1 + surface_mean_mm / subject_voxel_mm) (main score,
    2026-12-03)}; {"surface": 0.0, "surface_mean_mm": None, "surface_score": 0.0} on failure
    (as the app scores a failure).

    surface_score (2026-12-03): 1 = perfect, 0.5 at a mean distance of one subject voxel,
    -> 0 as the distance grows. Measured in subject voxels so pilots on a downscaled grid and
    the full-resolution confirmation are on the same footing. Replaced the 6-voxel share in
    the main score because that share saturated at 1.0 on every run.
    """
    alpaca = _alpaca()

    try:
        if ref_shell is None or not len(ref_shell):
            raise ValueError("no reference shell")
        v, f = _surface_mesh(warped, mov_thr, spacing_mm)
        d = np.asarray(alpaca.calculate_landmark_distances(ref_shell, v, f), dtype=np.float64)
        mean_mm = float(np.mean(d))
        return {"surface": round(1.0 - float(np.mean(d > 6.0 * float(subject_voxel_mm))), 4),
                "surface_mean_mm": round(mean_mm, 5),
                "surface_score": round(1.0 / (1.0 + mean_mm / float(subject_voxel_mm)), 4)}
    except Exception as exc:  # noqa: BLE001
        log(f"surface score failed: {exc}")
        return {"surface": 0.0, "surface_mean_mm": None, "surface_score": 0.0}


def combine_quick(q):
    """
    The main score: (ncc inside the reference foreground + reference surface_score) / 2.
    Since 2026-12-03 surface_score (mean reference-surface distance in subject voxels, see
    surface_from_reference) instead of the 6-voxel share ("surface", reported only).
    """
    q["quick"] = round((q["ncc"] + q.get("surface_score", 0.0)) / 2.0, 4)
    return q


def _paired(results, a_idx, b_idx, key):
    """Per-subject differences key(a) - key(b) over the subjects both candidates finished."""
    diffs = []
    for s in sorted({r["subject"] for r in results}):
        a = [r for r in results if r["candidate"] == a_idx and r["subject"] == s and r.get("metrics")]
        b = [r for r in results if r["candidate"] == b_idx and r["subject"] == s and r.get("metrics")]
        if a and b and a[0]["metrics"].get(key) is not None and b[0]["metrics"].get(key) is not None:
            diffs.append(a[0]["metrics"][key] - b[0]["metrics"][key])
    mean_d = float(np.mean(diffs)) if diffs else 0.0
    sd_d = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else float("inf")
    return mean_d, sd_d, len(diffs)


def summarize(results, candidates):
    """One row per candidate: mean metrics over its pilots, regularity guard."""
    table = []
    for ci, c in enumerate(candidates):
        rows = [r for r in results if r["candidate"] == ci and r.get("metrics")]
        if not rows:
            errs = [r.get("error") for r in results if r["candidate"] == ci and r.get("error")]
            table.append({**c, "index": ci, "n": 0, "disqualified": errs[0] if errs else "no pilot finished"})
            continue
        m = lambda k: round(float(np.mean([r["metrics"][k] for r in rows])), 4)
        fold = float(np.max([r["folding_pct"] for r in rows]))
        dists = [r["metrics"].get("surface_mean_mm") for r in rows if r["metrics"].get("surface_mean_mm") is not None]
        table.append({**c, "index": ci, "n": len(rows), "quick": m("quick"), "dice": m("dice"), "ncc": m("ncc"),
                      "surface": m("surface"),
                      # main-score surface term since 2026-12-03 (mean over the pilots)
                      "surface_score": m("surface_score"),
                      "surface_mean_mm": round(float(np.mean(dists)), 5) if dists else None,
                      "max_folding_pct": round(fold, 4),
                      "sd_log_jacobian": round(float(np.mean([r["sd_log_jacobian"] for r in rows])), 4),
                      "seconds_per_subject": round(float(np.mean([r["seconds"] for r in rows])), 1),
                      "disqualified": f"folding {fold:.2f}% > {MAX_FOLDING_PCT}%" if fold > MAX_FOLDING_PCT else None})
    return table


def decide_quick(table, results):
    """(winner row or None, top-2 rows, reason): clear winner by the quick score, else None."""
    ok = sorted([t for t in table if t.get("quick") is not None and not t["disqualified"]],
                key=lambda t: -t["quick"])
    if not ok:
        return None, [], "no candidate finished without disqualification"
    if len(ok) == 1:
        return ok[0], ok, "only one valid candidate"
    best, runner = ok[0], ok[1]
    mean_d, sd_d, n = _paired(results, best["index"], runner["index"], "quick")
    if n and mean_d > 0 and mean_d > sd_d:
        return best, ok[:2], (f"'{best['label']}' beat '{runner['label']}' on NCC + surface beyond the between-subject "
                              f"spread (paired difference {mean_d:.4f} > SD {sd_d:.4f}, n={n})")
    return None, ok[:2], (f"NCC + surface did not separate '{best['label']}' and '{runner['label']}' "
                          f"(paired difference {mean_d:.4f}, SD {sd_d if math.isfinite(sd_d) else float('nan'):.4f}, n={n})")


def decide_surface(table, results, top2):
    """
    Tie-break of the top 2 by the mean distance of the reference's outer shell to the warped
    subject surface (surface_mean_mm, lower is better), same paired rule: (winner, note) when
    it separates them beyond the between-subject spread, else (None, note).
    """
    a, b = top2
    mean_d, sd_d, n = _paired(results, a["index"], b["index"], "surface_mean_mm")
    if n and abs(mean_d) > 0 and abs(mean_d) > sd_d:
        win, lose = (a, b) if mean_d < 0 else (b, a)
        return win, (f"surface-distance tie-break: '{win['label']}' closer than '{lose['label']}' by "
                     f"{abs(mean_d):.4f} mm on average (> SD {sd_d:.4f}, n={n})")
    return None, (f"surface-distance tie-break not clear either (paired difference {mean_d:.4f} mm, "
                  f"SD {sd_d if math.isfinite(sd_d) else float('nan'):.4f}, n={n})")


def accuracy_tied(table, results):
    """
    Candidates statistically tied with the best on accuracy: not disqualified, and not
    worse than the best on the quick score beyond the between-subject spread (paired
    mean difference <= SD). The best itself is first.
    """
    ok = sorted([t for t in table if t.get("quick") is not None and not t["disqualified"]],
                key=lambda t: -t["quick"])
    if not ok:
        return []
    best = ok[0]
    tied = [best]
    for t in ok[1:]:
        mean_d, sd_d, n = _paired(results, best["index"], t["index"], "quick")
        if not (n and mean_d > 0 and mean_d > sd_d):
            tied.append(t)
    return tied


def final_tiebreak(tied, priority):
    """
    Choice among accuracy-tied candidates (NCC + surface and the surface distance could not
    separate them), by the user's priority. Rows carry predicted_full_seconds and
    fits_full_resolution (attached by the driver).
      hard preference: a candidate that runs at full resolution on this machine
      speed      the fastest (predicted full-resolution time)
      balanced   the fastest, unless another is materially more regular
                 (SD log|J| lower by more than BALANCED_REGULARITY_MARGIN)
      accuracy   the most regular (SD log|J| lower by more than REGULARITY_MARGIN),
                 else the simpler configuration (base first)
    Returns (row, reason).
    """
    notes = []
    fit = [t for t in tied if t.get("fits_full_resolution")]
    if fit and len(fit) < len(tied):
        dropped = [t["label"] for t in tied if not t.get("fits_full_resolution")]
        notes.append(f"preferred candidates that run at full resolution on this GPU (not {', '.join(dropped)})")
        tied = fit
    if len(tied) == 1:
        return tied[0], "; ".join(notes + [f"'{tied[0]['label']}' is the only one left"])
    fastest = min(tied, key=lambda t: t.get("predicted_full_seconds") or float("inf"))
    regular = min(tied, key=lambda t: t.get("sd_log_jacobian") if t.get("sd_log_jacobian") is not None else float("inf"))
    sec = lambda t: f"~{int(round(t.get('predicted_full_seconds') or 0))} s/scan"
    if priority == "speed":
        return fastest, "; ".join(notes + [f"Speed priority: the fastest of the equally accurate candidates, "
                                           f"'{fastest['label']}' ({sec(fastest)})"])
    rf, rr = fastest.get("sd_log_jacobian"), regular.get("sd_log_jacobian")
    if priority == "accuracy":
        others = [t for t in tied if t is not regular]
        nxt = min((t.get("sd_log_jacobian") for t in others if t.get("sd_log_jacobian") is not None), default=None)
        if rr is not None and nxt is not None and nxt > 0 and (nxt - rr) / nxt > REGULARITY_MARGIN:
            return regular, "; ".join(notes + [f"Accuracy priority: equal accuracy, so the more regular deformation, "
                                               f"'{regular['label']}' (SD log|J| {rr} vs {nxt})"])
        simplest = min(tied, key=lambda t: t["index"])
        return simplest, "; ".join(notes + [f"Accuracy priority: regularity similar too, kept the simpler "
                                            f"'{simplest['label']}'"])
    # balanced (default)
    if regular is not fastest and rr is not None and rf and (rf - rr) / rf > BALANCED_REGULARITY_MARGIN:
        return regular, "; ".join(notes + [
            f"Balanced priority: the fastest, '{fastest['label']}' ({sec(fastest)}), gives a materially rougher "
            f"deformation (SD log|J| {rf} vs {rr}, > {int(BALANCED_REGULARITY_MARGIN * 100)}% higher), so the more "
            f"regular '{regular['label']}' ({sec(regular)})"])
    return fastest, "; ".join(notes + [f"Balanced priority: equal accuracy and similar regularity, so the fastest, "
                                       f"'{fastest['label']}' ({sec(fastest)})"])


def decided_by(stage, metric, winner, other, results, **extra):
    """
    Which rule of the decision order chose the winner, for the menu (2026-12-03): stage
    'quick' (NCC + surface separated the top 2), 'only' (one valid candidate), 'surface' (the
    mean surface distance separated them) or 'priority' (accuracy tied: the user's priority, see
    final_tiebreak). For 'quick' and 'surface', the deciding metric's paired per-subject
    difference winner - other, its SD and n (the same statistics the rule compared).
    """
    out = {"stage": stage, "metric": metric, "winner": winner["label"],
           "runner_up": other["label"] if other is not None else None, **extra}
    if other is not None and metric:
        mean_d, sd_d, n = _paired(results, winner["index"], other["index"], metric)
        out.update({"paired_difference": round(mean_d, 4),
                    "paired_sd": round(sd_d, 4) if math.isfinite(sd_d) else None, "n": n})
    return out


def same_level_fused_vs_lean(table):
    """Fused vs lean at the same level, mask and affine (when both were piloted), for the reason text."""
    for a in table:
        for b in table:
            if (a.get("quick") is not None and b.get("quick") is not None and a["use_fused_kernels"]
                    and not b["use_fused_kernels"] and a["level"] == b["level"] and a["use_mask"] == b["use_mask"]
                    and a["affine_initialization"] == b["affine_initialization"] and a["loss_type"] == b["loss_type"]
                    and a.get("double_pass") == b.get("double_pass")):
                return {
                    "level": a["level"],
                    "fused": {k: a.get(k) for k in ("label", "quick", "surface_score", "surface", "sd_log_jacobian",
                                                "predicted_full_seconds")},
                    "lean": {k: b.get(k) for k in ("label", "quick", "surface_score", "surface", "sd_log_jacobian",
                                                "predicted_full_seconds")},
                    "text": (f"same level {a['level']}: fused quick {a['quick']} vs lean {b['quick']}, SD log|J| "
                             f"{a.get('sd_log_jacobian')} vs {b.get('sd_log_jacobian')}, "
                             f"~{int(round(a.get('predicted_full_seconds') or 0))} vs "
                             f"~{int(round(b.get('predicted_full_seconds') or 0))} s/scan at full resolution"),
                }
    return None


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _fixed_mask_like_view(ref_img, ref_thr):
    """ElasticRegistrationView's fixed mask without a mask file: foreground dilated 20 voxels."""
    import ants
    from scipy import ndimage

    m = ndimage.binary_dilation(ref_img.numpy() > ref_thr, iterations=20).astype(np.float32)
    return ants.from_numpy(m, spacing=ref_img.spacing, origin=ref_img.origin, direction=ref_img.direction)


def _normalized(img):
    """Min-max to [-1, 1] on the same grid (ElasticRegistrationView's registration input)."""
    import ants

    a = img.numpy().astype(np.float32)
    lo, hi = float(a.min()), float(a.max())
    a = (a - lo) / max(hi - lo, 1e-12) * 2.0 - 1.0
    return ants.from_numpy(a, spacing=img.spacing, origin=img.origin, direction=img.direction)


# ---------------------------------------------------------------------------
# Time model, per-machine calibration and live progress (2026-11-30)
# ---------------------------------------------------------------------------
# The first estimate (tier rate x pilot voxels + flat overheads + a flat 60 s confirmation
# in the UI) was wrong both ways on the adult-skull project: the pilots were overestimated
# (8 s scoring overhead per pilot vs ~1 s measured) and the full-resolution confirmation
# (112 s registration + 17 s scoring at 62 M voxels) and the surface tie-break were missing
# or underestimated. Every stage is now modelled from measured rates, in seconds per
# million voxels of the grid it runs on:
#
#   load        loading + normalizing one scan (s per scan; ref and each pilot subject)
#   measure     stage-1 measurements of one uncached subject (s per subject)
#   pilot       registration, s per Mvox per unit of work, per tier (lean / fused); the
#               work of a candidate is work_factor(): its level's sum of iterations /
#               scale^3 relative to level 3, applied to the optimizing share of the time
#               (export, inverse and Jacobian scale with the grid only), x1.75 for a
#               double pass
#   eval        warping + Dice / NCC + Jacobian of one pilot (s per Mvox)
#   surface     one surface score on the pilot grid (s per Mvox); since 2026-12-03 every
#               pilot (reference shell built once, subject mesh only), no separate stage
#   confirm     the full-resolution registration, s per Mvox per unit of work, per tier
#   confirm_eval  scoring the confirmation on the full grid, surface included (s per Mvox)
#
# Defaults come from that run on this lab's RTX workstation (pilots 8 M voxels: lean 15.5 s,
# fused 12 s; eval ~1 s; surface ~3.8 s; confirmation lean 62 M voxels: 112 s + 17 s).
# After each run the measured rates update a small calibration file keyed by the GPU name
# and the grid size bucket (power of two in Mvox), so the estimate converges on each machine.
# Estimates are shown as a range: +-20 % once calibrated, +-40 % on defaults; the surface
# tie-break (only when the quick score cannot separate the top 2) sits inside the range.

TIMING_FILE = os.path.join(os.path.expanduser("~"), ".aurora", "elastic_benchmark_timing.json")
TIMING_EMA_ALPHA = 0.5          # weight of the newest run in the calibration
TIMING_RANGE_CALIBRATED = 0.20
TIMING_RANGE_DEFAULT = 0.40
WORK_FIXED_SHARE = 0.30         # share of a registration that does not scale with iterations
PROGRESS_MIN_INTERVAL = 1.0     # s between live progress messages (stage changes always send)
ETA_PRIOR_SECONDS = 30.0        # how much the model is trusted before the live pace takes over
DEFAULT_RATES = {
    "load": 2.0,
    "measure": 1.0,
    "pilot:lean": 1.95,
    "pilot:fused": 1.50,
    "eval": 0.15,
    "surface": 0.47,
    "confirm:lean": 1.80,
    "confirm:fused": 1.40,
    "confirm_eval": 0.28,
}
_PER_SCAN_RATES = ("load", "measure")   # not per Mvox, no grid bucket


def _grid_bucket(n_voxels):
    """Grid size bucket for the calibration: nearest power of two in Mvox ("8M", "64M")."""
    mvox = max(float(n_voxels) / 1e6, 0.125)
    return f"{2 ** int(round(math.log2(mvox))):g}M"


def gpu_timing_key(device=None):
    try:
        import torch

        return torch.cuda.get_device_name(device)
    except Exception:  # noqa: BLE001
        return "unknown GPU"


def load_timing_calibration():
    try:
        import json

        with open(TIMING_FILE, "r") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001 - no file yet: defaults
        return {}


def timing_rate(calib, gpu, kind, n_voxels=None):
    """
    Rate for one stage kind on this GPU: the calibrated value for the grid bucket, else the
    calibrated value of the nearest bucket of the same kind, else the default.
    Returns (rate, calibrated).
    """
    entries = ((calib.get("machines") or {}).get(gpu) or {})
    if kind in _PER_SCAN_RATES or n_voxels is None:
        e = entries.get(kind)
        return (float(e["value"]), True) if e else (DEFAULT_RATES[kind], False)
    key = f"{kind}:{_grid_bucket(n_voxels)}"
    if key in entries:
        return float(entries[key]["value"]), True
    target = math.log2(max(float(n_voxels) / 1e6, 0.125))
    near = [(abs(math.log2(float(k.rsplit(":", 1)[1][:-1])) - target), e["value"])
            for k, e in entries.items() if k.rsplit(":", 1)[0] == kind and k.rsplit(":", 1)[1].endswith("M")]
    if near:
        return float(min(near)[1]), True
    return DEFAULT_RATES[kind], False


def save_timing_calibration(gpu, samples):
    """
    samples: {(kind, n_voxels or None): [measured rates]} from one run. Each key's mean
    updates its entry by an exponential moving average. Best effort, written atomically.
    """
    if not samples:
        return
    calib = load_timing_calibration()
    machine = calib.setdefault("machines", {}).setdefault(gpu, {})
    for (kind, n_voxels), values in samples.items():
        values = [float(v) for v in values if v is not None and np.isfinite(v) and v > 0]
        if not values:
            continue
        key = kind if (kind in _PER_SCAN_RATES or n_voxels is None) else f"{kind}:{_grid_bucket(n_voxels)}"
        new = float(np.mean(values))
        old = machine.get(key)
        value = new if not old else (1 - TIMING_EMA_ALPHA) * float(old["value"]) + TIMING_EMA_ALPHA * new
        machine[key] = {"value": round(value, 4), "runs": int((old or {}).get("runs", 0)) + 1,
                        "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}
    calib["version"] = 1
    calib["note"] = ("Aurora elastic auto-benchmark stage rates on this machine (s per scan for "
                     "load/measure, else s per million voxels; pilot/confirm per unit of work).")
    try:
        from .crashSafety import atomic_write_json

        os.makedirs(os.path.dirname(TIMING_FILE), exist_ok=True)
        atomic_write_json(TIMING_FILE, calib, indent=2)
    except Exception as exc:  # noqa: BLE001 - calibration is advisory
        log(f"could not save the timing calibration ({exc})")


def _level_work(level):
    r = FIREANTS_RECIPES.get(int(level or 3), FIREANTS_RECIPES[3])
    return sum(i / float(s) ** 3 for s, i in zip(r["scales"], r["iterations"]))


def work_factor(c):
    """Relative work of a candidate vs a level-3 single pass (see the time model above)."""
    ratio = _level_work(c.get("level")) / _level_work(3)
    f = WORK_FIXED_SHARE + (1.0 - WORK_FIXED_SHARE) * ratio
    return f * (DOUBLE_PASS_TIME_FACTOR if c.get("double_pass") else 1.0)


def work_factor_for(scales, iterations, double_pass=False):
    """work_factor() for any recipe (the menu's scales / iterations), relative to level 3."""
    try:
        work = sum(int(i) / float(max(1, int(sc))) ** 3 for sc, i in zip(scales, iterations))
    except Exception:  # noqa: BLE001 - malformed recipe: level 3
        work = _level_work(3)
    f = WORK_FIXED_SHARE + (1.0 - WORK_FIXED_SHARE) * work / _level_work(3)
    return f * (DOUBLE_PASS_TIME_FACTOR if double_pass else 1.0)


def registration_rate(calib, gpu, tier, swap_level, n_voxels):
    """
    Full-resolution registration rate (s per Mvox per unit of work) for a tier and RAM swap
    level: the calibrated "confirm:<tier>:swap<L>" rate when this machine has one, else the
    in-VRAM rate x gpuElastic.SWAP_TIME_FACTOR. Returns (rate, calibrated).
    """
    base, ok = timing_rate(calib, gpu, f"confirm:{tier}", n_voxels)
    if not swap_level:
        return base, ok
    key = f"confirm:{tier}:swap{int(swap_level)}"
    entries = ((calib.get("machines") or {}).get(gpu) or {})
    if any(k.rsplit(":", 1)[0] == key for k in entries):
        DEFAULT_RATES.setdefault(key, base)
        return timing_rate(calib, gpu, key, n_voxels)
    from .gpuElastic import SWAP_TIME_FACTOR
    return base * SWAP_TIME_FACTOR.get((tier, int(swap_level)), 1.5), False


def estimate_scan_seconds(device, tier, grid_voxels, full_voxels, scales, iterations, double_pass=False,
                          swap_level=0):
    """
    Expected seconds per scan of a real FireANTs elastic run, for the elastic menu:
    registration (this machine's calibrated full-resolution rate for the tier, the benchmark's
    "confirm" rate, x optimization-grid voxels x the recipe's work, x1.75 for a double pass;
    the rate is measured with the run's affine initialization included) + the per-scan work
    on the full grid (warp applied, metrics; the benchmark's "confirm_eval" rate). RAM swap
    levels use registration_rate. Falls back to DEFAULT_RATES on a machine without a benchmark
    run. Returns {seconds, low, high, calibrated}; low / high are the same +-20 % / +-40 % as
    the benchmark estimate.
    """
    calib = load_timing_calibration()
    gpu = gpu_timing_key(device)
    reg_rate, ok_r = registration_rate(calib, gpu, tier, swap_level, grid_voxels)
    eval_rate, ok_e = timing_rate(calib, gpu, "confirm_eval", full_voxels)
    sec = (reg_rate * grid_voxels / 1e6 * work_factor_for(scales, iterations, double_pass)
           + eval_rate * full_voxels / 1e6)
    calibrated = ok_r and ok_e
    spread = TIMING_RANGE_CALIBRATED if calibrated else TIMING_RANGE_DEFAULT
    return {"seconds": int(round(sec)), "low": int(round(sec * (1 - spread))),
            "high": int(round(sec * (1 + spread))), "calibrated": bool(calibrated)}


def _tier_of(c):
    return "fused" if c.get("use_fused_kernels") else "lean"


def estimate_stages(calib, gpu, candidates, n_pilot_subjects, pilot_voxels, full_voxels,
                    n_measure=0, confirm=True, confirm_shrink=1.0, confirm_swap=0):
    """
    Expected seconds per stage of a full run (after the dry run: measurements are cached).
    Returns (stages, calibrated): stages = {name: seconds} in run order, calibrated = every
    rate used came from this machine's calibration.
    """
    used = []

    def rate(kind, n=None):
        v, ok = timing_rate(calib, gpu, kind, n)
        used.append(ok)
        return v

    mv_p = pilot_voxels / 1e6
    pilot_reg = sum(rate(f"pilot:{_tier_of(c)}", pilot_voxels) * mv_p * work_factor(c) for c in candidates)
    stages = {
        "load": rate("load") * (1 + n_pilot_subjects),
        "measure": rate("measure") * n_measure,
        "pilots": n_pilot_subjects * (pilot_reg + len(candidates) * (rate("eval", pilot_voxels)
                                                                     + rate("surface", pilot_voxels)) * mv_p),
        # The surface score is part of every pilot since 2026-12-03 (main score); the key stays
        # for the stage bookkeeping (live progress, saved calibrations).
        "surface": 0.0,
        "confirm": 0.0,
    }
    if confirm and candidates:
        c0 = candidates[0]   # the base: the most likely winner; its tier and level set the cost
        conf_vox = full_voxels * float(confirm_shrink) ** 3
        r_conf, ok_conf = registration_rate(calib, gpu, _tier_of(c0), confirm_swap, conf_vox)
        used.append(ok_conf)
        stages["confirm"] = (r_conf * conf_vox / 1e6 * work_factor(c0)
                             + rate("confirm_eval", full_voxels) * full_voxels / 1e6)
    return stages, all(used)


def eta_summary(stages, calibrated):
    total = float(sum(stages.values()))
    spread = TIMING_RANGE_CALIBRATED if calibrated else TIMING_RANGE_DEFAULT
    low = (total - stages.get("surface", 0.0)) * (1 - spread)
    return {"eta_total_seconds": int(round(total)),
            "eta_range_seconds": [int(round(low)), int(round(total * (1 + spread)))],
            "eta_breakdown": {k: round(v, 1) for k, v in stages.items()},
            "eta_calibrated": bool(calibrated)}


def fmt_left(seconds):
    s = max(0.0, float(seconds))
    if s < 15:
        return "almost done"
    if s < 90:
        return f"~{int(round(s / 10.0)) * 10} s left"
    return f"~{int(round(s / 60.0))} min left"


class LiveProgress:
    """
    Smooth progress for one benchmark run: an ordered plan of expected stage seconds, a
    fraction weighted by expected time (monotone), and a remaining time refined from the
    pace so far: remaining = expected remaining x (elapsed + prior) / (expected so far +
    prior), clamped to 0.5-2x, so a machine that is slower than the model is caught up
    within the first minute. Messages are throttled to PROGRESS_MIN_INTERVAL except when
    the status line's stage changes.
    """

    def __init__(self, send, plan):
        self.send = send
        self.t0 = time.time()
        self.plan = dict(plan)
        self.done_expected = 0.0      # expected seconds of the finished steps
        self.step_expected = 0.0      # expected seconds of the running step
        self.step_name = None
        self.last_sent = 0.0
        self.last_head = None
        self.fraction = 0.0

    def replan(self, plan):
        """New expected seconds for the stages still ahead (after stage 1 / the pilots)."""
        self.plan.update(plan)

    def total_expected(self):
        return max(1e-6, self.done_expected + sum(self.plan.values()))

    def begin(self, stage, expected, head, current=0, total=0):
        """A step of `expected` seconds starts; it is taken out of the plan of `stage`."""
        self.done_expected += self.step_expected
        expected = max(0.0, float(expected))
        self.plan[stage] = max(0.0, self.plan.get(stage, 0.0) - expected)
        self.step_expected = expected
        self.update(0.0, head, current, total, force=True)

    def finish_stage(self, stage):
        """Whatever the plan still holds for `stage` did not happen (early stop, no tie-break)."""
        self.plan[stage] = 0.0

    def remaining(self, within):
        exp_so_far = self.done_expected + self.step_expected * within
        exp_left = self.total_expected() - exp_so_far
        elapsed = time.time() - self.t0
        pace = (elapsed + ETA_PRIOR_SECONDS) / (exp_so_far + ETA_PRIOR_SECONDS)
        return exp_left * min(2.0, max(0.5, pace))

    def update(self, within, head, current=0, total=0, detail="", force=False):
        now = time.time()
        if not force and head == self.last_head and now - self.last_sent < PROGRESS_MIN_INTERVAL:
            return
        within = min(1.0, max(0.0, float(within)))
        frac = (self.done_expected + self.step_expected * within) / self.total_expected()
        self.fraction = max(self.fraction, min(0.99, frac))
        parts = [head] + ([detail] if detail else []) + [fmt_left(self.remaining(within))]
        self.last_sent, self.last_head = now, head
        self.send(self.fraction, " · ".join(parts), current, total, quiet=not force)

    def engine_callback(self, head, current=0, total=0, passes=1):
        """Progress callback for gpuElastic (ProgressLoss state: fraction, level, levels, ...)."""
        def cb(state):
            frac = float(state.get("fraction", 0.0))
            detail = ""
            if state.get("level") and state.get("levels"):
                detail = f"level {int(state['level'])}/{int(state['levels'])}"
                if passes > 1:  # double pass: halves of the fraction are the two passes
                    detail = f"pass {1 if frac < 0.5 else 2}/2 · {detail}"
            self.update(frac, head, current, total, detail)
        return cb


def run_auto_benchmark(directory, reference, subjects=None, priority=None, time_budget=DEFAULT_TIME_BUDGET,
                       seed=DEFAULT_SEED, base_opts=None, confirm_full_resolution=True,
                       progress: ProgressCallback = None, dry_run=False, flag_filter="off"):
    """
    Run stages 1-5 (dry_run: stages 1-2 only, plus the ETA of the pilots). Read-only on the
    project; returns the report dict (see the module docstring).
    """
    from .gpuElastic import (ensure_gpu_elastic_cuda, fused_kernels_available, run_gpu_elastic_registration,
                             shrink_ants_image)

    t_start = time.time()

    def report(fraction, message, current=0, total=0, quiet=False):
        # current / total: step counts for the progress bar's "n / N" (the progress
        # consumer, AuroraClient/consumers.py, requires both keys in every message).
        if progress is not None:
            try:
                progress({"fraction": float(fraction), "message": message,
                          "current": int(current), "total": int(total)})
            except Exception:  # noqa: BLE001 - progress is advisory
                pass
        if not quiet:   # live level updates (~1/s) go to the bar only, not the engine log
            log(message)

    device = ensure_gpu_elastic_cuda("Elastic auto-benchmark (FireANTs)")
    gpu = gpu_timing_key(device)
    calib = load_timing_calibration()
    timing_samples = {}   # (kind, n_voxels) -> measured rates of this run, saved at the end

    def sample(kind, value, n_voxels=None):
        timing_samples.setdefault((kind, n_voxels), []).append(value)

    names, ref_path, ref_shape, counts = eligible_subjects(directory, reference, subjects, flag_filter)
    if len(names) < MIN_ELIGIBLE:
        where = "in the current filter" if counts.get("in_filter") is not None else "in this project"
        raise AutoBenchmarkError(
            f"Benchmark needs at least {MIN_ELIGIBLE} unregistered scans {where}; {len(names)} found "
            f"({counts['already_registered']} already registered are skipped).")
    order = list(names)
    random.Random(int(seed)).shuffle(order)
    cap = min(MAX_SAMPLE, max(MIN_SAMPLE, int(math.ceil(SAMPLE_FRACTION * len(names)))), len(names))

    # Live progress plan. Until stage 1 has chosen the candidates, the pilots are planned as
    # MAX_CANDIDATES level-3 lean candidates (replanned right after), so the bar's scale is
    # roughly right from the start; the plan is only a weighting, the fraction never goes back.
    n_vox = int(np.prod(ref_shape))
    pilot_factor = min(1.0, float(np.cbrt(PILOT_MAX_VOXELS / float(n_vox))))
    pilot_voxels = int(n_vox * pilot_factor ** 3)
    placeholder = [_candidate(3, "cc", True, False, False, "plan")] * MAX_CANDIDATES
    plan0, _ = estimate_stages(calib, gpu, placeholder, min(PILOT_SUBJECTS, len(names)), pilot_voxels, n_vox,
                               n_measure=cap, confirm=confirm_full_resolution and not dry_run)
    if dry_run:
        plan0 = {"load": plan0["load"], "measure": plan0["measure"]}
    live = LiveProgress(report, plan0)

    t_load = time.time()
    live.begin("load", timing_rate(calib, gpu, "load")[0], "Loading the reference")
    ref_img, ref_thr, ref_path_loaded, ref_voxel = load_scan(directory, reference)
    sample("load", time.time() - t_load)
    ref_small = None   # shrunk on first need (cached measurements skip it)

    # Stage 1: sequential measurements.
    per_subject, sampled = [], []
    settled, status = False, {}
    n_measured = 0
    t1 = time.time()
    measure_rate = timing_rate(calib, gpu, "measure")[0]
    for i, scan in enumerate(order[:cap]):
        live.begin("measure", measure_rate, f"Measuring scan {i + 1} of up to {cap}", i + 1, cap)
        from .views import _latest_registration_volume

        mov_path = _latest_registration_volume(directory, scan)
        mov_thr = None
        cached = None
        try:
            from .editThresholds import resolve_edit_threshold

            meta = _scan_json(directory, scan)
            mov_thr = resolve_edit_threshold(meta, os.path.join(directory, "extracted", scan), scan,
                                             os.path.basename(mov_path))
            mov_thr = float(mov_thr if mov_thr is not None else meta.get("threshold"))
            cached = _MEASURE_CACHE.get(_measure_key(ref_path_loaded, ref_thr, mov_path, mov_thr))
        except Exception:  # noqa: BLE001 - no cache hit: measure
            cached = None
        if cached is not None:
            m = dict(cached)
        else:
            t_m = time.time()
            mov_img, mov_thr, _, _ = load_scan(directory, scan)
            if ref_small is None:
                ref_small, _ = _shrink_array(ref_img.numpy(), MEASURE_MAX_VOXELS)
            mov_small, _ = _shrink_array(mov_img.numpy(), MEASURE_MAX_VOXELS)
            m = measure_subject(ref_small, ref_thr, mov_small, mov_thr)
            sample("measure", time.time() - t_m)
            n_measured += 1
            if len(_MEASURE_CACHE) >= _MEASURE_CACHE_MAX:
                _MEASURE_CACHE.clear()
            _MEASURE_CACHE[_measure_key(ref_path_loaded, ref_thr, mov_path, mov_thr)] = dict(m)
        per_subject.append({"subject": scan, "threshold": mov_thr, **{k: round(v, 5) for k, v in m.items()}})
        sampled.append(scan)
        if len(per_subject) >= MIN_SAMPLE:
            settled, status = sampling_settled(per_subject)
            if settled:
                break
    measure_seconds = round(time.time() - t1, 1)
    means = {k: float(np.mean([m[k] for m in per_subject])) for k in TOLERANCES}
    facts = facts_from_measurements(means, priority)
    fused_available, fused_status = fused_kernels_available(device)
    candidates, base_rule = build_candidates(facts, fused_available)

    live.finish_stage("measure")   # sampling may have settled before the cap

    # Pilot grid (computed above): the engine's Downscale to fit with the pilot cap, the
    # same for every candidate. The time budget limits the trials (pilots + tie-break).
    pilot_subjects = sampled[:PILOT_SUBJECTS]
    budget_s = TIME_BUDGETS.get(str(time_budget), TIME_BUDGETS[DEFAULT_TIME_BUDGET])

    # Full-resolution confirmation: the plan a real run would get (gpuElastic.solve_gpu_elastic_plan:
    # full resolution in GPU memory or with RAM swap; if even that does not fit, the run's
    # fallback below turns on Downscale to fit, the minimal shrink), for the estimate only.
    confirm_shrink, confirm_swap = 1.0, 0
    try:
        from .gpuElastic import (VRAM_RESERVE_BYTES, gpu_free_vram, host_ram_budget, solve_gpu_elastic_plan,
                                 zoomed_shape)

        if candidates:
            free_b, _ = gpu_free_vram(device)
            budget_b = max(0, int(free_b or 0) - VRAM_RESERVE_BYTES)
            _a, ram_b, pin_b = host_ram_budget()
            c_opts = candidate_options(candidates[0], base_opts, pilot=False)
            sol = solve_gpu_elastic_plan(ref_shape, dict(c_opts, downscale_to_fit=False), candidates[0].get("use_mask"),
                                         _tier_of(candidates[0]), budget_b, ram_b, pin_b)
            if sol["status"] != "ok":
                sol = solve_gpu_elastic_plan(ref_shape, dict(c_opts, downscale_to_fit=True),
                                             candidates[0].get("use_mask"), _tier_of(candidates[0]), budget_b, ram_b, pin_b)
            if sol["status"] == "ok":
                confirm_shrink, confirm_swap = float(sol["factor"]), int(sol["swap_level"] or 0)
    except Exception:  # noqa: BLE001 - estimate only
        pass

    def stages_now():
        return estimate_stages(calib, gpu, candidates, len(pilot_subjects), pilot_voxels, n_vox,
                               n_measure=0, confirm=confirm_full_resolution, confirm_shrink=confirm_shrink,
                               confirm_swap=confirm_swap)

    stages, calibrated = stages_now()
    while budget_s is not None and stages["pilots"] + stages["surface"] > budget_s \
            and (len(candidates) > 2 or len(pilot_subjects) > 2):
        if len(candidates) > 2:
            candidates = candidates[:-1]
        else:
            pilot_subjects = pilot_subjects[:-1]
        stages, calibrated = stages_now()
    eta = eta_summary(stages, calibrated)
    live.replan({k: v for k, v in stages.items() if k not in ("load", "measure")})
    live.plan["load"] = timing_rate(calib, gpu, "load")[0] * len(pilot_subjects)

    result = {
        "method": "fireants",
        "reference": reference,
        "reference_threshold": ref_thr,
        "seed": int(seed),
        "eligible_subjects": len(names),
        "eligibility": counts,
        "subjects_filter": list(subjects) if isinstance(subjects, (list, tuple)) else None,
        "sample_cap": cap,
        "sampled_subjects": sampled,
        "sampling_settled": bool(settled),
        "sampling_status": status,
        "measurements": per_subject,
        "measurement_means": {k: round(v, 5) for k, v in means.items()},
        "measure_seconds": measure_seconds,
        "facts": facts,
        "base_rule": base_rule,
        "candidates": candidates,
        "pilot_subjects": pilot_subjects,
        "pilot_grid_voxels": pilot_voxels,
        "pilot_shrink": round(pilot_factor, 4),
        "time_budget": str(time_budget),
        # Estimate of a full run on this machine (stage time model + calibration, see above).
        # eta_pilot_seconds: the trials only (pilots + tie-break), what the budget limits.
        "eta_pilot_seconds": int(round(stages["pilots"] + stages["surface"])),
        **eta,
        "timing_gpu": gpu,
        "timing_pilot_bucket": _grid_bucket(pilot_voxels),
        "confirm_shrink_estimate": round(confirm_shrink, 4),
        "fused_kernels": {"available": bool(fused_available), "reason": fused_status.get("reason"),
                          # fused pilots run with the Gaussian image pyramid (2026-11-30)
                          "mode": "fused kernels, Gaussian pyramid"},
        "thresholds": dict(THRESHOLDS),
        "tolerances": dict(TOLERANCES),
        "scoring": ("quick = (NCC inside the reference foreground + reference surface score) / 2 on every pilot; "
                    "reference surface score = 1 / (1 + mean distance of the reference outer-shell vertices to "
                    "the warped subject surface / subject voxel size) (1 = perfect); the share of those "
                    "vertices within 6 subject voxels is reported only; tie-break of the top 2 = mean "
                    f"reference-surface distance (mm); Dice reported only; folding > {MAX_FOLDING_PCT}% disqualifies; a winner "
                    "must beat the runner-up by more than the between-subject SD of the paired differences, "
                    "else the user's priority among the equally accurate setups"),
        "computed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if dry_run:
        save_timing_calibration(gpu, timing_samples)
        result["seconds"] = round(time.time() - t_start, 1)
        return result

    # Stage 3: pilots (same code path as a real run). Warps stay in their temp run folders
    # until scoring is done, then every one is deleted.
    fixed_n = _normalized(ref_img)
    fixed_mask = _fixed_mask_like_view(ref_img, ref_thr)
    fixed_eval = shrink_ants_image(ref_img, pilot_factor)
    ref_eval = fixed_eval.numpy()
    eval_spacing = tuple(float(s) for s in fixed_eval.spacing)
    ref_shell_eval = reference_outer_shell(ref_eval, ref_thr, eval_spacing)   # once for every pilot
    runs, warp_dirs, subject_info = [], [], {}
    total = len(candidates) * len(pilot_subjects)
    k = 0
    mv_p = pilot_voxels / 1e6
    n_c, n_s = len(candidates), len(pilot_subjects)
    try:
        for si, scan in enumerate(pilot_subjects):
            t_load = time.time()
            live.begin("load", timing_rate(calib, gpu, "load")[0], f"Loading scan {si + 1} of {n_s}", k, total)
            mov_img, mov_thr, _, mov_voxel = load_scan(directory, scan)
            subject_info[scan] = (mov_img, mov_thr, mov_voxel)
            moving_n = _normalized(mov_img)
            sample("load", time.time() - t_load)
            for ci, c in enumerate(candidates):
                k += 1
                head = f"Testing setup {ci + 1} of {n_c} · scan {si + 1} of {n_s}"
                reg_expected = timing_rate(calib, gpu, f"pilot:{_tier_of(c)}", pilot_voxels)[0] * mv_p * work_factor(c)
                eval_expected = timing_rate(calib, gpu, "eval", pilot_voxels)[0] * mv_p
                live.begin("pilots", reg_expected, head, k, total)
                log(f"pilot {k}/{total}: {c['label']} on {scan}")
                opts = candidate_options(c, base_opts, pilot=True)
                t0 = time.time()
                row = {"subject": scan, "candidate": ci}
                try:
                    out = _run_candidate(c, fixed_n, moving_n, opts, fixed_mask, f"auto-benchmark {scan}",
                                         progress=live.engine_callback(head, k, total,
                                                                       passes=2 if c.get("double_pass") else 1))
                    warp_dirs.extend(os.path.dirname(p) for p in out["fwdtransforms"])
                    er = out["engine_result"]
                    seconds = round(time.time() - t0, 1)
                    sample(f"pilot:{er.get('tier') or _tier_of(c)}", seconds / (mv_p * work_factor(c)), pilot_voxels)
                    live.begin("pilots", eval_expected, f"Scoring setup {ci + 1} of {n_c} · scan {si + 1} of {n_s}",
                               k, total)
                    t_e = time.time()
                    warped = _warp_to(fixed_eval, mov_img, out["fwdtransforms"])
                    fold_pct, sdlogj = _regularity(out, fixed_eval)
                    row.update({
                        "seconds": seconds,
                        "grid": er["optimization_grid"],
                        "tier": er["tier"],
                        "passes": er.get("passes", 1),
                        "folding_pct": fold_pct,
                        "sd_log_jacobian": sdlogj,
                        "fwd": list(out["fwdtransforms"]),
                        "metrics": quick_metrics(ref_eval, ref_thr, warped, mov_thr),
                    })
                    row["eval_seconds"] = round(time.time() - t_e, 1)
                    sample("eval", row["eval_seconds"] / mv_p, pilot_voxels)
                    t_s = time.time()
                    row["metrics"].update(surface_from_reference(ref_shell_eval, warped, mov_thr,
                                                                 eval_spacing, mov_voxel))
                    combine_quick(row["metrics"])
                    sample("surface", (time.time() - t_s) / mv_p, pilot_voxels)
                    del warped
                except Exception as exc:  # noqa: BLE001 - one failed pilot must not stop the benchmark
                    row.update({"seconds": round(time.time() - t0, 1), "error": str(exc)[:300]})
                runs.append(row)
                log(f"pilot {k}/{total} {c['label']} on {scan}: {row.get('metrics') or row.get('error')}")
        live.finish_stage("pilots")

        table = summarize(runs, candidates)
        # Full-resolution predictions per candidate: time (this machine's calibrated
        # full-resolution rate for its tier x grid voxels x the candidate's work, see the time
        # model; double pass x1.75; corrected below by the confirmation run) and whether it
        # fits this GPU (gpuElastic planner figures vs free VRAM - VRAM_RESERVE_BYTES).
        from .gpuElastic import TIER_FUSED, TIER_LEAN, VRAM_RESERVE_BYTES, gpu_elastic_memory, gpu_free_vram
        free_b, _total_b = gpu_free_vram(device)
        budget_b = max(0, int(free_b or 0) - VRAM_RESERVE_BYTES)
        for t in table:
            tier = TIER_FUSED if t.get("use_fused_kernels") else TIER_LEAN
            t["predicted_full_seconds"] = round(timing_rate(calib, gpu, f"confirm:{_tier_of(t)}", n_vox)[0]
                                                * n_vox / 1e6 * work_factor(t), 1)
            # Fits at full resolution in GPU memory alone (no RAM swap: the fast path).
            need = gpu_elastic_memory(n_vox, tier, candidate_options(t, base_opts, pilot=False), t.get("use_mask"), 0)
            t["fits_full_resolution"] = bool(free_b) and need["vram"] <= budget_b
        priority = facts.get("priority", "balanced")
        winner, top2, why = decide_quick(table, runs)
        decision_rule = None   # decided_by(): which rule chose the winner (menu summary)
        if winner is not None:
            decision_rule = (decided_by("quick", "quick", winner, top2[1], runs) if len(top2) == 2
                             else decided_by("only", None, winner, None, runs))
        if winner is None and len(top2) == 2:
            # Tie-break: mean reference-surface distance of the top 2 (already measured).
            log(f"Surface-distance tie-break: {top2[0]['label']} vs {top2[1]['label']}")
            winner, why2 = decide_surface(table, runs, top2)
            why = f"{why}; {why2}"
            if winner is not None:
                decision_rule = decided_by("surface", "surface_mean_mm", winner,
                                           top2[1] if winner is top2[0] else top2[0], runs)
        live.finish_stage("surface")   # no tie-break needed: its share of the plan is dropped
        if winner is None:
            tied = accuracy_tied(table, runs)
            if tied:
                winner, why3 = final_tiebreak(tied, priority)
                why = f"{why}; {why3}"
                decision_rule = decided_by("priority", None, winner, None, runs, priority=priority,
                                           tied=[t["label"] for t in tied], reason=why3)
                result["accuracy_tied"] = [t["label"] for t in tied]
        pair = same_level_fused_vs_lean(table)
        if pair:
            result["fused_vs_lean"] = pair
            why = f"{why}. For reference, {pair['text']}"
    finally:
        for d in warp_dirs:
            shutil.rmtree(d, ignore_errors=True)
        for row in runs:
            row.pop("fwd", None)

    result.update({"priority": priority,
                   "rules": {"balanced_regularity_margin": BALANCED_REGULARITY_MARGIN,
                             "regularity_margin": REGULARITY_MARGIN, "max_folding_pct": MAX_FOLDING_PCT,
                             "order": "quick (NCC in reference foreground + reference surface score from the mean distance) "
                                      "> mean surface distance (top 2) "
                                      "> full-resolution fit > priority "
                                      "(speed: fastest; balanced: fastest unless materially rougher; "
                                      "accuracy: most regular) > simpler"},
                   "pilots": runs, "table": table, "decision": why, "decided_by": decision_rule,
                   "winner": None if winner is None else {key: winner[key] for key in
                                                          ("label", "level", "loss_type", "affine_initialization",
                                                           "use_mask", "use_fused_kernels", "double_pass")}})

    # Stage 5: one confirmation of the winner at full resolution, scored exactly like the app.
    if winner is not None and confirm_full_resolution and pilot_subjects:
        scan = pilot_subjects[0]
        mov_img, mov_thr, mov_voxel = subject_info[scan]
        opts = candidate_options(winner, base_opts, pilot=False)
        # Replan with the winner (the plan assumed the base candidate).
        conf_vox = n_vox * confirm_shrink ** 3
        conf_reg_expected = (registration_rate(calib, gpu, _tier_of(winner), confirm_swap, conf_vox)[0]
                             * conf_vox / 1e6 * work_factor(winner))
        conf_eval_expected = timing_rate(calib, gpu, "confirm_eval", n_vox)[0] * n_vox / 1e6
        live.plan["confirm"] = conf_reg_expected + conf_eval_expected
        head = "Checking the best setup at full resolution"
        live.begin("confirm", conf_reg_expected, head, total, total)
        log(f"Confirming {winner['label']} on {scan} at full resolution")
        out = None
        t0 = time.time()
        try:
            def _run(o):
                return _run_candidate(winner, fixed_n, _normalized(mov_img), o, fixed_mask,
                                      f"auto-benchmark confirm {scan}",
                                      progress=live.engine_callback(head, total, total,
                                                                    passes=2 if winner.get("double_pass") else 1))
            try:
                out = _run(opts)
            except Exception as exc:  # noqa: BLE001 - full resolution does not fit: downscale
                if "Downscale to fit" not in str(exc):
                    raise
                out = _run(dict(opts, downscale_to_fit=True))
            er = out["engine_result"]
            seconds = round(time.time() - t0, 1)
            grid_vox = int(np.prod(er["optimization_grid"]))
            conf_kind = f"confirm:{er.get('tier') or _tier_of(winner)}"
            if er.get("swap_level"):
                conf_kind = f"{conf_kind}:swap{int(er['swap_level'])}"   # RAM swap: its own rate
            sample(conf_kind, seconds / (grid_vox / 1e6 * work_factor(winner)), grid_vox)
            live.begin("confirm", conf_eval_expected, "Scoring the full-resolution check", total, total)
            t_e = time.time()
            warped = _warp_to(ref_img, mov_img, out["fwdtransforms"])
            ref_full = ref_img.numpy()
            q = quick_metrics(ref_full, ref_thr, warped, mov_thr)
            full_spacing = tuple(float(x) for x in ref_img.spacing)
            q.update(surface_from_reference(reference_outer_shell(ref_full, ref_thr, full_spacing), warped,
                                            mov_thr, full_spacing, mov_voxel))
            combine_quick(q)
            result["confirmation"] = {
                "subject": scan, "seconds": seconds, "grid": er["optimization_grid"],
                "shrink": er["optimization_shrink"], "tier": er["tier"],
                "peak_vram_gb": max(er.get("peak_vram_optimization_gb") or 0, er.get("peak_vram_warp_export_gb") or 0),
                "passes": er.get("passes", 1),
                "folding_pct": _regularity(out, ref_img)[0],
                "metrics_full_grid": q,
                "scoring_seconds": round(time.time() - t0 - seconds, 1),
            }
            sample("confirm_eval", (time.time() - t_e) / (n_vox / 1e6), n_vox)
        except Exception as exc:  # noqa: BLE001
            result["confirmation"] = {"subject": scan, "error": str(exc)[:300]}
        finally:
            _cleanup(out)

    # Predicted full-resolution time per scan and per batch (all eligible subjects) for the
    # winner and the runner-up; calibrated by the confirmation run when it ran at full res.
    if winner is not None and result.get("table"):
        factor, source = 1.0, "tier rate (gpuElastic.SECONDS_PER_MVOXEL)"
        conf = result.get("confirmation") or {}
        if conf.get("seconds") and float(conf.get("shrink", 0)) >= 0.999:
            win_row = next((t for t in result["table"] if t["label"] == winner["label"]), None)
            if win_row and win_row.get("predicted_full_seconds"):
                factor = float(conf["seconds"]) / float(win_row["predicted_full_seconds"])
                source = "calibrated by the full-resolution confirmation run"
        ranked = sorted([t for t in result["table"] if t.get("quick") is not None and not t["disqualified"]],
                        key=lambda t: -t["quick"])
        runner = next((t for t in ranked if t["label"] != winner["label"]), None)
        n_batch = len(names)

        def timing(row):
            sec = float(row.get("predicted_full_seconds") or 0) * factor
            return {"label": row["label"], "fused": bool(row.get("use_fused_kernels")),
                    "seconds_per_scan": int(round(sec)), "batch_minutes": round(sec * n_batch / 60.0, 1),
                    "fits_full_resolution": row.get("fits_full_resolution")}
        win_row = next((t for t in result["table"] if t["label"] == winner["label"]), None)
        result["timing"] = {"subjects": n_batch, "source": source,
                            "winner": timing(win_row) if win_row else None,
                            "runner_up": timing(runner) if runner else None}
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    result["seconds"] = round(time.time() - t_start, 1)
    # How the estimate compared, then this run's measured rates update the calibration.
    result["eta_vs_actual"] = {"estimated_seconds": eta["eta_total_seconds"],
                               "estimated_range_seconds": eta["eta_range_seconds"],
                               "actual_seconds": result["seconds"]}
    save_timing_calibration(gpu, timing_samples)
    report(1.0, f"Auto-benchmark done in {result['seconds']} s: {why}", total, total)
    return result
