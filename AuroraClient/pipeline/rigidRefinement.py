"""
Refining a manual guidepoint alignment with a second rigid method.

A subject aligned with manual guidepoints can be aligned once more with a non-manual
method (ALPACA, ANTs, GPU Rigid, DINO-Reg): a quick start by hand, then a refinement. The
refinement is a normal ``_aligned`` edit on top of the guidepoint one, so the subject then
has two rigid steps:

    native volume --(guidepoints)--> edit N _aligned --(refinement)--> edit N+1 _aligned

The ``alignment_*`` metadata keys describe one step, the newest. The guidepoint step's own
values are kept under RECORD_KEY, which is what lets
  - the transfer of landmarks to pre-alignment space undo both steps,
  - the landmark export re-scale use both scale factors,
  - deleting the refinement bring the guidepoint alignment back exactly.
``alignment_previous_voxel_size`` always stays the native spacing (before the first step).

Only a guidepoint alignment can be refined, only while it is the subject's newest edit, and
only once. Also here: the check of the guidepoints themselves, before a manual alignment,
and the alignment from only two guidepoints (axis_alignment).
Pure helpers: nothing in this module writes to disk.
"""
import copy
import glob
import json
import os

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

from .linkedScans import edit_number_and_kind, list_edit_stems

# Scan JSON key holding the guidepoint step's metadata while a refinement is on top of it.
RECORD_KEY = "alignment_before_refine"

# Metadata of one rigid step (everything the aligners write, except the voxel sizes).
STEP_KEYS = (
    "alignment_to",
    "alignment_shift",
    "alignment_method",
    "alignment_scale",
    "alignment_score",
    "alignment_median_nn",
    "alignment_error",
    "alignment_calculated_parameters",
    "alignment_rigid_provenance",
    "rigid_alignment_quality",  # rigidAlignmentQuality.RECORD_KEY
)

# Three points that are not on one line fix a rigid 3D pose; more points only average out
# placement error. Two points fix all but the turn about their line (a long bone's axis):
# that turn is estimated from the surfaces (axis_alignment) and left open for a refinement.
MIN_GUIDEPOINTS = 2
AXIS_GUIDEPOINTS = 2

# Turn about the axis: surface sampled within these distances of the two points' segment, as
# a fraction of its length (the scan's margin is wider, so every reference point can find its
# counterpart), and point-to-surface distances capped at a fraction of it too.
AXIS_REFERENCE_MARGIN = 0.5
AXIS_SCAN_MARGIN = 0.65
AXIS_DISTANCE_CAP = 0.1
AXIS_TURN_STEP_DEGREES = 5
AXIS_MAX_BLOCKS = 160  # voxels per side after block averaging
AXIS_REFERENCE_POINTS = 3000
AXIS_SCAN_POINTS = 80000

# Spread across the points' main line relative to the spread along it. Below this the
# rotation about that line is decided by placement error, whatever the number of points.
MIN_OFF_LINE_RATIO = 0.05


# ---------------------------------------------------------------------------
# Refinement of a guidepoint alignment
# ---------------------------------------------------------------------------

def is_refinable(directory, scan_name, reference):
    """
    True when the subject's newest edit is its only rigid alignment, made with manual
    guidepoints to this same reference.
    """
    path = os.path.join(directory, "extracted", scan_name, f"{scan_name}.json")
    try:
        with open(path, "r", encoding="utf-8") as jf:
            metadata = json.load(jf)
    except (OSError, json.JSONDecodeError):
        return False
    if str(metadata.get("alignment_method") or "").strip().lower() != "manual-guidepoints":
        return False
    if metadata.get("alignment_to") != reference:
        return False
    kinds = [edit_number_and_kind(scan_name, stem)[1] for stem in list_edit_stems(directory, scan_name)]
    return bool(kinds) and kinds[-1] == "aligned" and kinds.count("aligned") == 1


def size_already_matched(metadata):
    """
    True when a scan's guidepoint alignment already matched its size to the reference. A
    refinement then keeps that size: the other methods measure it on everything in the frame,
    which is wrong when the guidepoints picked one bone out of a larger body.
    """
    metadata = metadata or {}
    return (
        str(metadata.get("alignment_method") or "").strip().lower() == "manual-guidepoints"
        and bool((metadata.get("alignment_rigid_provenance") or {}).get("scaling_enabled"))
    )


def snapshot_step(metadata, edit_stem):
    """The current rigid step's metadata, taken before the refinement overwrites it."""
    return {
        "edit": edit_stem,
        "metadata": {key: copy.deepcopy(metadata[key]) for key in STEP_KEYS if metadata.get(key) is not None},
    }


def store_base_step(metadata, base_step):
    """Record the refined step, or drop a stale record when this is a first alignment."""
    if base_step is not None:
        metadata[RECORD_KEY] = base_step
    else:
        metadata.pop(RECORD_KEY, None)


def base_step(metadata):
    """(edit number, metadata of the guidepoint step) or (None, None) when not refined."""
    record = (metadata or {}).get(RECORD_KEY)
    if not isinstance(record, dict) or not isinstance(record.get("metadata"), dict):
        return None, None
    try:
        number = int(str(record.get("edit")).rsplit("_edit_", 1)[1].split("_")[0])
    except (IndexError, ValueError):
        return None, None
    return number, record["metadata"]


def base_step_view(metadata):
    """A copy of the metadata as it was with the guidepoint step only."""
    _number, step = base_step(metadata)
    view = {key: value for key, value in metadata.items() if key not in STEP_KEYS and key != RECORD_KEY}
    view.update(copy.deepcopy(step or {}))
    return view


def restore_base_step(metadata, remaining_edit_numbers):
    """
    Called after the refinement edit was deleted: put the guidepoint step's metadata back.
    Voxel sizes stay as they are (the guidepoint edit is on the reference spacing too).
    Returns False, changing nothing but a stale record, when there is no step to restore.
    """
    number, step = base_step(metadata)
    metadata.pop(RECORD_KEY, None)
    if step is None or number not in remaining_edit_numbers:
        return False
    metadata.update(copy.deepcopy(step))
    return True


def alignment_scale_at_edit(metadata, edit_number):
    """
    Size factor (vs. the native specimen) carried by an aligned or later edit: the newest
    step's ``alignment_scale``, times the guidepoint step's when both were applied.
    """
    def _factor(value):
        try:
            value = float(value or 1.0)
        except (TypeError, ValueError):
            return 1.0
        return value if np.isfinite(value) and value > 0.0 else 1.0

    number, step = base_step(metadata)
    if step is None:
        return _factor(metadata.get("alignment_scale"))
    base = _factor(step.get("alignment_scale"))
    return base if edit_number <= number else base * _factor(metadata.get("alignment_scale"))


# ---------------------------------------------------------------------------
# Alignment from two guidepoints
# ---------------------------------------------------------------------------

def is_axis_only(points):
    """True when the guidepoints fix an axis but not the turn about it."""
    return len(points) == AXIS_GUIDEPOINTS


def guidepoint_axis(points):
    """Unit vector from the first to the second of two guidepoints."""
    direction = np.asarray(points[1], dtype=np.float64) - np.asarray(points[0], dtype=np.float64)
    return direction / np.linalg.norm(direction)


def free_axis(refine_base):
    """
    Axis (reference frame) about which the guidepoint step left the turn open, or None when
    three or more guidepoints fixed it. refine_base: snapshot_step() of the guidepoint step.
    """
    provenance = ((refine_base or {}).get("metadata") or {}).get("alignment_rigid_provenance") or {}
    axis = provenance.get("guidepoint_axis")
    return None if axis is None else np.asarray(axis, dtype=np.float64)


def _near_segment(points, segment, margin):
    """Points within ``margin`` of the segment between two guidepoints."""
    start, axis = segment[0], guidepoint_axis(segment)
    along = np.clip((points - start) @ axis, 0.0, np.linalg.norm(segment[1] - segment[0]))
    return points[np.linalg.norm(points - start - along[:, None] * axis, axis=1) <= margin]


def _thin_out(points, limit):
    if len(points) <= limit:
        return points
    return points[np.random.default_rng(0).choice(len(points), limit, replace=False)]


def volume_surface_points(volume, threshold, voxel_size, segment, margin_ratio):
    """
    Surface (mm) of the thresholded volume around the segment between two guidepoints. Only
    that box is read, one slab at a time and block-averaged, so the cost does not depend on
    the size of the scan.
    """
    segment = np.asarray(segment, dtype=np.float64)
    voxel_size = float(voxel_size)
    margin = margin_ratio * np.linalg.norm(segment[1] - segment[0])
    low = np.clip(np.floor((segment.min(axis=0) - margin) / voxel_size).astype(int), 0, volume.shape)
    high = np.clip(np.ceil((segment.max(axis=0) + margin) / voxel_size).astype(int) + 1, 0, volume.shape)
    block = max(1, int(np.ceil((high - low).max() / AXIS_MAX_BLOCKS)))
    count = (high - low) // block
    if np.any(count < 3):
        return np.empty((0, 3))
    high = low + count * block
    inside = np.empty(tuple(count), dtype=bool)
    for i in range(count[0]):
        start = low[0] + i * block
        slab = np.asarray(volume[start:start + block, low[1]:high[1], low[2]:high[2]], dtype=np.float32)
        inside[i] = slab.reshape(block, count[1], block, count[2], block).mean(axis=(0, 2, 4)) > threshold
    surface = np.argwhere(inside & ~binary_erosion(inside, border_value=1))
    points = (low + surface * block + (block - 1) / 2.0) * voxel_size
    return _near_segment(points, segment, margin)


def mesh_surface_points(vertices, segment, margin_ratio):
    """Mesh vertices around the segment between two guidepoints."""
    segment = np.asarray(segment, dtype=np.float64)
    margin = margin_ratio * np.linalg.norm(segment[1] - segment[0])
    return _near_segment(_thin_out(np.asarray(vertices, dtype=np.float64), 1000000), segment, margin)


def _turn(axis, degrees):
    """Column-vector rotation matrix about a unit axis."""
    angle = np.radians(degrees)
    x, y, z = axis
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * cross + (1.0 - np.cos(angle)) * (cross @ cross)


def axis_alignment(scan_points, reference_points, scan_surface, reference_surface, scan_name=""):
    """
    Rotation from two guidepoints per scan, as the row-vector matrix the guidepoint method
    uses: ``aligned = (p - mean(scan_points)) @ rotation + mean(reference_points)``.

    The smallest rotation that brings the scan's axis onto the reference's, followed by the
    turn about it that puts the reference surface closest to the scan's. Distances go from the
    reference to the scan only, so whatever else the scan contains (the rest of the body
    around one bone) does not count against a turn.
    """
    scan_points = np.asarray(scan_points, dtype=np.float64)
    reference_points = np.asarray(reference_points, dtype=np.float64)
    scan_axis, axis = guidepoint_axis(scan_points), guidepoint_axis(reference_points)
    normal = np.cross(scan_axis, axis)
    if np.linalg.norm(normal) > 1e-9:
        tilt = np.degrees(np.arctan2(np.linalg.norm(normal), scan_axis @ axis))
        swing = _turn(normal / np.linalg.norm(normal), tilt)
    elif scan_axis @ axis > 0:
        swing = np.eye(3)
    else:  # opposite directions: half a turn about any perpendicular
        perpendicular = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
        swing = _turn(perpendicular / np.linalg.norm(perpendicular), 180.0)

    if min(len(scan_surface), len(reference_surface)) < 50:
        print(f"Two guidepoints for {scan_name}: not enough surface around them to estimate the "
              f"turn about their line ({len(reference_surface)} reference and {len(scan_surface)} "
              "scan points); the scan keeps its own turn.")
        return swing.T

    tree = cKDTree((_thin_out(scan_surface, AXIS_SCAN_POINTS) - scan_points.mean(axis=0)) @ swing.T)
    surface = _thin_out(reference_surface, AXIS_REFERENCE_POINTS) - reference_points.mean(axis=0)
    cap = AXIS_DISTANCE_CAP * np.linalg.norm(reference_points[1] - reference_points[0])

    def distance(degrees):
        # Turning the reference back is the same as turning the scan (one tree for all turns).
        found, _ = tree.query(surface @ _turn(axis, degrees), distance_upper_bound=cap)
        return float(np.minimum(found, cap).mean())

    distances = {turn: distance(turn) for turn in range(0, 360, AXIS_TURN_STEP_DEGREES)}
    coarse = min(distances, key=distances.get)
    for turn in range(coarse - AXIS_TURN_STEP_DEGREES + 1, coarse + AXIS_TURN_STEP_DEGREES):
        distances.setdefault(turn, distance(turn))
    best = min(distances, key=distances.get)
    # Best turn on the other side (more than 45 degrees away): how clear the choice was.
    others = [value for turn, value in distances.items() if abs((turn - best + 180) % 360 - 180) > 45]
    print(f"Two guidepoints for {scan_name}: turned {best % 360} degrees about their line, mean "
          f"distance to the reference surface {distances[best]:.4f} mm (next best turn elsewhere "
          f"{min(others):.4f} mm). A refinement settles this turn.")
    return (_turn(axis, best) @ swing).T


# ---------------------------------------------------------------------------
# Guidepoint check before a manual alignment
# ---------------------------------------------------------------------------

def load_guidepoints(base_path, scan_name, latest_edit):
    """Guidepoints (N x 3) the alignment would use for this scan; empty when there are none."""
    stem = glob.escape(os.path.join(base_path, scan_name))
    pattern = f"{stem}_edit_{latest_edit}_*_guidepoints.json" if latest_edit >= 0 else f"{stem}_guidepoints.json"
    paths = glob.glob(pattern)
    if not paths:
        return np.empty((0, 3))
    try:
        with open(paths[0], "r", encoding="utf-8") as jf:
            points = np.asarray(json.load(jf), dtype=np.float64)
    except (OSError, ValueError, TypeError):
        return np.empty((0, 3))
    if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
        return np.empty((0, 3))
    return points


def points_on_a_line(points):
    """True when the points are (almost) on one line, or all in the same place."""
    spread = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    return bool(spread[0] <= 0 or spread[1] < MIN_OFF_LINE_RATIO * spread[0])


def _short_list(items, limit=4):
    if len(items) <= limit:
        return ", ".join(items)
    return f"{', '.join(items[:limit])} and {len(items) - limit} more"


def guidepoint_problem(reference, reference_points, points_by_scan):
    """
    Why a manual alignment cannot run, in one short text, or None when it can: at least
    MIN_GUIDEPOINTS on the reference, the same number on every scan, three or more never in
    a line and two never in the same place.
    """
    expected = len(reference_points)
    if expected < MIN_GUIDEPOINTS:
        return (f"Manual alignment needs at least {MIN_GUIDEPOINTS} guidepoints per scan. "
                f"The reference {reference} has {expected}.")
    different = [f"{name} ({len(points)})" for name, points in points_by_scan.items() if len(points) != expected]
    if different:
        return (f"Every scan needs the same number of guidepoints as the reference {reference} ({expected}). "
                f"Different: {_short_list(different)}.")
    if is_axis_only(reference_points):
        same_place = [name for name, points in {reference: reference_points, **points_by_scan}.items()
                      if np.linalg.norm(points[1] - points[0]) <= 1e-6]
        if same_place:
            return f"The two guidepoints are in the same place in: {_short_list(same_place)}."
        return None
    in_line = [name for name, points in {reference: reference_points, **points_by_scan}.items()
               if points_on_a_line(points)]
    if in_line:
        return f"Guidepoints must not be in a straight line. Move or add points in: {_short_list(in_line)}."
    return None
