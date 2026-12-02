"""
Rigid alignment quality score shown in the working-directory explorer.

What it measures
----------------
After every rigid alignment (ALPACA, ANTs, DINO-Reg, GPU Rigid, guidepoints, ...) the
aligned volume sits on the reference's voxel grid. We measure, once per subject, the
Dice overlap of the two thresholded foregrounds on that grid:

    Dice = 2 |R & S| / (|R| + |S|)
    R = reference voxels > reference threshold   (the reference's global threshold,
                                                  as AlignToReferenceView reads it)
    S = aligned voxels   > subject threshold     (the threshold of the aligned edit,
                                                  per-edit thresholds, editThresholds.py)

This is the convention of `elastic_dice` (ElasticRegistrationView): raw voxels, each
volume at its own threshold, no smoothing, so rigid and elastic Dice can be compared.
It is algorithm-agnostic: it only looks at the saved result, never at how the
alignment was found.

Measurement grid: volumes above MEASURE_MAX_VOXELS are measured on a regular sub-grid
(every `stride`-th voxel along each axis, the same sub-grid for both volumes; stride is
recorded). Dice is a ratio of voxel counts, so a regular sub-sample estimates it without
bias; at the sizes involved (>= ~8M voxels sampled) the difference from the full grid is
far below the between-subject spread the score is built on.

What is stored
--------------
One record per subject, in the subject JSON under RECORD_KEY, tagged with what it was
measured against (reference name, reference volume file and shape, both thresholds and
the aligned edit). A record is only used while all of those still hold (see
`_record_is_current`); otherwise it is ignored, never deleted, and the subject shows no
score until it is re-measured. So older projects are never broken or rewritten: a
subject without a record simply shows no score, and the explorer may ask for a lazy
backfill (one subject at a time, only while the engine is idle, see `backfill_subject`).

What is never stored
--------------------
The cohort score (0-100 %) is computed live on every request from the Dice values of all
subjects currently aligned to the same reference (`cohort_scores`), so adding, removing
or re-aligning scans re-ranks everybody at once:
  - Dice at or above the cohort median -> 100 %
  - below the median, the score falls linearly with the distance below the median in
    units of robust spread (1.4826 x MAD, the normal-consistent MAD, floored at
    SPREAD_FLOOR Dice so a very tight cohort does not punish negligible differences),
    reaching 0 % at ZERO_AT_SPREADS spreads below the median.
The tooltip also gets the raw Dice and the rank (1 = highest Dice) in the cohort.

CRASH-SAFE PROTOCOL (see pipeline/crashSafety.py): the record written during alignment
is part of the subject JSON written inside the alignment's subject transaction. The
backfill writes one key with atomic_write_json, only while no transaction is open on the
subject and no engine job runs, re-reading the JSON right before the write.
"""

import glob
import json
import math
import os
import re
import threading
from datetime import datetime, timezone

import nibabel as nib
import numpy as np
from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView

from . import engineJobs
from .coordinateFrames import is_preserved_mesh_metadata, list_extracted_scan_names
from .crashSafety import atomic_write_json, is_subject_active, load_nifti_readonly
from .editThresholds import resolve_edit_threshold
from .niftiVoxels import nifti_voxels

# Subject JSON key of the stored measurement.
RECORD_KEY = 'rigid_alignment_quality'
# Bump when the measurement changes; records of another version are re-measured.
METRIC_VERSION = 1
# Largest number of voxels measured per volume (see "Measurement grid" above).
MEASURE_MAX_VOXELS = 64_000_000
# Cohort score shape (see "What is never stored" above).
MAD_TO_SIGMA = 1.4826
SPREAD_FLOOR = 0.01
ZERO_AT_SPREADS = 3.0

_ALIGNED_EDIT_RE = re.compile(r'_edit_(\d+)_aligned\.nii\.gz$')
_THRESHOLD_TOL = 1e-6


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------

def measurement_stride(shape):
    """Sub-grid step so that at most MEASURE_MAX_VOXELS voxels are measured (1 = full grid)."""
    voxels = float(np.prod([int(v) for v in shape[:3]]))
    if voxels <= MEASURE_MAX_VOXELS:
        return 1
    return int(math.ceil((voxels / MEASURE_MAX_VOXELS) ** (1.0 / 3.0)))


def _sub_grid(array, stride):
    return array if stride == 1 else array[::stride, ::stride, ::stride]


class ReferenceForeground:
    """The reference's thresholded foreground on the measurement grid (small: bool, <= 64 MB)."""

    def __init__(self, reference, volume_path, voxels, threshold):
        self.reference = reference
        self.volume_name = os.path.basename(volume_path)
        self.shape = [int(v) for v in voxels.shape[:3]]
        self.threshold = float(threshold)
        self.stride = measurement_stride(self.shape)
        self.mask = np.ascontiguousarray(_sub_grid(voxels, self.stride) > self.threshold)
        self.count = int(np.count_nonzero(self.mask))


def reference_foreground(reference, volume_path, voxels, threshold):
    """
    ReferenceForeground from the raw (unsmoothed) reference voxels, or None when it
    cannot be measured (no voxels, empty foreground). Never raises: a quality score must
    never stop an alignment.
    """
    try:
        if voxels is None or getattr(voxels, 'ndim', 0) < 3 or threshold is None:
            return None
        foreground = ReferenceForeground(reference, volume_path, voxels, threshold)
        return foreground if foreground.count > 0 else None
    except Exception as exc:  # noqa: BLE001 - the score is optional
        print(f"[rigid quality] reference foreground not available: {exc}")
        return None


def measure_record(foreground, aligned_voxels, subject_threshold, subject_edit, measured='alignment'):
    """
    The stored record for one subject, or None when it cannot be measured (no
    reference foreground, aligned volume not on the reference grid). Never raises.
    """
    try:
        if foreground is None or aligned_voxels is None or subject_threshold is None:
            return None
        if [int(v) for v in aligned_voxels.shape[:3]] != foreground.shape:
            print(f"[rigid quality] {subject_edit}: not on the reference grid, not measured")
            return None
        subject_mask = _sub_grid(aligned_voxels, foreground.stride) > float(subject_threshold)
        return _record(foreground, subject_mask, subject_threshold, subject_edit, measured)
    except Exception as exc:  # noqa: BLE001 - the score is optional
        print(f"[rigid quality] {subject_edit}: not measured: {exc}")
        return None


def _record(foreground, subject_mask, subject_threshold, subject_edit, measured):
    overlap = int(np.count_nonzero(np.logical_and(foreground.mask, subject_mask)))
    subject_count = int(np.count_nonzero(subject_mask))
    dice = 2.0 * overlap / max(foreground.count + subject_count, 1)
    return {
        'version': METRIC_VERSION,
        'dice': round(float(dice), 6),
        'reference': foreground.reference,
        'reference_volume': foreground.volume_name,
        'reference_shape': foreground.shape,
        'reference_threshold': foreground.threshold,
        'subject_edit': subject_edit,
        'subject_threshold': float(subject_threshold),
        'stride': int(foreground.stride),
        'measured': measured,
        'measured_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    }


# ---------------------------------------------------------------------------
# Files (same rules as AlignToReferenceView)
# ---------------------------------------------------------------------------

def reference_volume_path(directory, reference):
    """
    The reference volume rigid alignment registers to: the newest consecutive
    `<ref>_edit_<n>_*.nii.gz` (AlignToReferenceView's rule), else `<ref>.nii.gz`.
    """
    base = os.path.join(directory, "extracted", reference)
    n = 0
    while glob.glob(os.path.join(base, f"{reference}_edit_{n}_*.nii.gz")):
        n += 1
    n -= 1
    if n >= 0:
        return sorted(glob.glob(os.path.join(base, f"{reference}_edit_{n}_*.nii.gz")))[0]
    path = os.path.join(base, f"{reference}.nii.gz")
    return path if os.path.isfile(path) else None


def latest_aligned_edit_stem(scan_dir, scan_name):
    """Stem of the newest rigid `_aligned` NIfTI edit (never the lossy one), or None."""
    best = None
    for path in glob.glob(os.path.join(scan_dir, f"{scan_name}_edit_*_aligned.nii.gz")):
        match = _ALIGNED_EDIT_RE.search(os.path.basename(path))
        if match and (best is None or int(match.group(1)) > best):
            best = int(match.group(1))
    return None if best is None else f"{scan_name}_edit_{best}_aligned"


def aligned_edit_stem_after(scan_name, latest_edit):
    """Stem AlignToReferenceView gives the edit it is about to save."""
    return f"{scan_name}_edit_{int(latest_edit) + 1}_aligned"


def _header_shape(path):
    try:
        return [int(v) for v in nib.load(path).header.get_data_shape()[:3]]
    except Exception:  # noqa: BLE001
        return None


def _load_json(path):
    try:
        with open(path, 'r') as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def _same(a, b):
    try:
        return abs(float(a) - float(b)) <= _THRESHOLD_TOL
    except (TypeError, ValueError):
        return False


class _ReferenceInfo:
    """What a record is checked against: the reference's current volume, shape and threshold."""

    def __init__(self, directory, reference):
        self.reference = reference
        self.usable = False
        self.volume_path = None
        self.shape = None
        self.threshold = None
        metadata = _load_json(os.path.join(directory, "extracted", reference, f"{reference}.json"))
        if not metadata or is_preserved_mesh_metadata(metadata) or metadata.get('threshold') is None:
            return  # no voxel grid to measure against (preserved-mesh reference, missing)
        self.volume_path = reference_volume_path(directory, reference)
        self.shape = _header_shape(self.volume_path) if self.volume_path else None
        self.threshold = metadata.get('threshold')
        self.usable = self.shape is not None


def _subject_edit_threshold(metadata, scan_dir, scan_name, edit_stem):
    return resolve_edit_threshold(metadata, scan_dir, scan_name, edit_stem)


def _record_is_current(record, metadata, scan_dir, scan_name, ref_info, aligned_stem):
    """True while the stored measurement still describes this subject's current alignment."""
    return (
        isinstance(record, dict)
        and record.get('version') == METRIC_VERSION
        and isinstance(record.get('dice'), (int, float))
        and record.get('reference') == metadata.get('alignment_to')
        and record.get('subject_edit') == aligned_stem
        and record.get('reference_volume') == os.path.basename(ref_info.volume_path or '')
        and record.get('reference_shape') == ref_info.shape
        and _same(record.get('reference_threshold'), ref_info.threshold)
        and _same(record.get('subject_threshold'),
                  _subject_edit_threshold(metadata, scan_dir, scan_name, aligned_stem))
    )


def _subject_state(directory, scan_name, metadata, references):
    """
    ('current', record) | ('pending', None) | (None, None) for one subject.
    pending = rigidly aligned on the current reference grid but without a current record
    (older projects, or the thresholds / reference changed since): can be backfilled.
    """
    reference = metadata.get('alignment_to')
    if not reference or not isinstance(reference, str) or is_preserved_mesh_metadata(metadata):
        return None, None
    linked_to = metadata.get('linked_to')
    if isinstance(linked_to, str) and linked_to and linked_to != scan_name:
        return None, None  # linked child (another channel): shares the main's alignment
    if reference not in references:
        references[reference] = _ReferenceInfo(directory, reference)
    ref_info = references[reference]
    if not ref_info.usable:
        return None, None
    scan_dir = os.path.join(directory, "extracted", scan_name)
    aligned_stem = latest_aligned_edit_stem(scan_dir, scan_name)
    if not aligned_stem:
        return None, None
    record = metadata.get(RECORD_KEY)
    if _record_is_current(record, metadata, scan_dir, scan_name, ref_info, aligned_stem):
        return 'current', record
    # Only volumes still on the reference grid can be measured (otherwise the reference
    # grid mismatch marker explains the missing score).
    if _header_shape(os.path.join(scan_dir, f"{aligned_stem}.nii.gz")) != ref_info.shape:
        return None, None
    return 'pending', None


# ---------------------------------------------------------------------------
# Live cohort score (never stored)
# ---------------------------------------------------------------------------

def cohort_scores(dice_by_name):
    """
    name -> {score (0..1), rank (1 = best), n, median, spread} for one cohort
    (subjects aligned to the same reference). See the module docstring.
    """
    names = list(dice_by_name)
    if not names:
        return {}
    values = np.array([float(dice_by_name[n]) for n in names], dtype=np.float64)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    spread = max(MAD_TO_SIGMA * mad, SPREAD_FLOOR)
    result = {}
    for name, dice in zip(names, values):
        if dice >= median:
            score = 1.0
        else:
            score = max(0.0, 1.0 - (median - dice) / (ZERO_AT_SPREADS * spread))
        result[name] = {
            'score': round(float(score), 4),
            'rank': int(np.count_nonzero(values > dice)) + 1,  # ties share a rank
            'n': len(names),
            'median': round(median, 6),
            'spread': round(spread, 6),
        }
    return result


def rigid_alignment_quality(directory):
    """
    GET payload: stored Dice + live cohort score of every rigidly aligned subject, and
    the subjects that could be backfilled. Reads JSON and NIfTI headers only.
    """
    references = {}
    by_reference = {}
    records = {}
    pending = []
    for scan_name in list_extracted_scan_names(directory):
        metadata = _load_json(os.path.join(directory, "extracted", scan_name, f"{scan_name}.json"))
        if not metadata:
            continue
        state, record = _subject_state(directory, scan_name, metadata, references)
        if state == 'current':
            records[scan_name] = record
            by_reference.setdefault(record['reference'], {})[scan_name] = record['dice']
        elif state == 'pending':
            pending.append(scan_name)

    subjects = {}
    for reference, dice_by_name in by_reference.items():
        for name, cohort in cohort_scores(dice_by_name).items():
            record = records[name]
            subjects[name] = {
                'dice': record['dice'],
                'reference': reference,
                'measured': record.get('measured'),
                'stride': record.get('stride', 1),
                **cohort,
            }
    return {
        'version': METRIC_VERSION,
        'subjects': subjects,
        'pending': pending,
        'backfill_running': backfill_running(directory),
    }


# ---------------------------------------------------------------------------
# Lazy backfill (older projects)
# ---------------------------------------------------------------------------

# One backfill at a time per engine (several explorer tabs never stack up loads), and the
# last reference foreground kept so a cohort backfill loads the reference once.
_BACKFILL_LOCK = threading.Lock()
_REFERENCE_CACHE = {'key': None, 'foreground': None}


def _engine_busy():
    try:
        return bool(engineJobs.running())
    except Exception:  # noqa: BLE001 - unknown means busy: never compete with a tool
        return True


def _cached_reference_foreground(ref_info):
    path = ref_info.volume_path
    key = (path, os.path.getmtime(path), float(ref_info.threshold))
    if _REFERENCE_CACHE['key'] == key:
        return _REFERENCE_CACHE['foreground']
    _REFERENCE_CACHE.update(key=None, foreground=None)  # free the old one before loading
    voxels = nifti_voxels(load_nifti_readonly(path))
    foreground = reference_foreground(ref_info.reference, path, voxels, ref_info.threshold)
    voxels = None
    _REFERENCE_CACHE.update(key=key, foreground=foreground)
    return foreground


def _sub_grid_voxels(path, stride):
    """The volume's voxels on the measurement sub-grid, as nifti_voxels would give them."""
    img = load_nifti_readonly(path)
    dataobj = img.dataobj
    stored = np.dtype(img.get_data_dtype())
    if (nib.is_proxy(dataobj) and getattr(dataobj, 'slope', None) == 1.0
            and getattr(dataobj, 'inter', None) == 0.0):
        # Unscaled file: slice through the proxy, so only the sub-grid is kept in memory.
        sl = (slice(None, None, stride),) * 3
        return np.asarray(dataobj[sl]).astype(stored, copy=False)
    return _sub_grid(nifti_voxels(img), stride)


def backfill_subject(directory, scan_name):
    """
    Measure one subject that has no current record. Returns {'status': ...}:
    'measured' (with dice), 'current' (nothing to do), 'busy' (engine or subject busy,
    try later) or 'skipped' (cannot be measured). Never writes anything but RECORD_KEY.
    """
    if not _BACKFILL_LOCK.acquire(blocking=False):
        return {'status': 'busy'}
    try:
        scan_dir = os.path.join(directory, "extracted", scan_name)
        json_path = os.path.join(scan_dir, f"{scan_name}.json")
        if _engine_busy() or is_subject_active(scan_dir):
            return {'status': 'busy'}
        metadata = _load_json(json_path)
        if not metadata:
            return {'status': 'skipped', 'reason': 'no metadata'}
        references = {}
        state, _record_unused = _subject_state(directory, scan_name, metadata, references)
        if state == 'current':
            return {'status': 'current'}
        if state != 'pending':
            return {'status': 'skipped', 'reason': 'not rigidly aligned on the reference grid'}
        ref_info = references[metadata['alignment_to']]
        aligned_stem = latest_aligned_edit_stem(scan_dir, scan_name)
        subject_threshold = _subject_edit_threshold(metadata, scan_dir, scan_name, aligned_stem)

        foreground = _cached_reference_foreground(ref_info)
        if foreground is None:
            return {'status': 'skipped', 'reason': 'reference foreground is empty'}
        subject_voxels = _sub_grid_voxels(os.path.join(scan_dir, f"{aligned_stem}.nii.gz"), foreground.stride)
        subject_mask = subject_voxels > float(subject_threshold)
        subject_voxels = None
        record = _record(foreground, subject_mask, subject_threshold, aligned_stem, 'backfill')

        # Write only if nothing changed while we measured (another tool, a re-alignment):
        # re-read right before the write and add just our key.
        if _engine_busy() or is_subject_active(scan_dir):
            return {'status': 'busy'}
        latest = _load_json(json_path)
        if (not latest or latest.get('alignment_to') != metadata.get('alignment_to')
                or latest_aligned_edit_stem(scan_dir, scan_name) != aligned_stem
                or not _same(_subject_edit_threshold(latest, scan_dir, scan_name, aligned_stem), subject_threshold)):
            return {'status': 'busy'}
        latest[RECORD_KEY] = record
        atomic_write_json(json_path, latest, indent=4)
        print(f"[rigid quality] backfilled {scan_name}: Dice {record['dice']:.4f} vs {record['reference']}")
        return {'status': 'measured', 'dice': record['dice']}
    finally:
        _BACKFILL_LOCK.release()


# ---------------------------------------------------------------------------
# Background backfill worker
# ---------------------------------------------------------------------------
#
# The engine serves Django's sync views on ONE thread (daphne / ASGI, thread-sensitive),
# so a backfill measured inside its request would hold up every other request (opening a
# subject at an edit, previews, ...) for the seconds it takes to read a volume. The POST
# therefore only queues names and returns; a daemon thread measures them one at a time
# and the explorer re-reads the GET while `backfill_running` is true.

BUSY_RETRY_SECONDS = 60.0
_WORKER_LOCK = threading.Lock()
_WORKER = {'thread': None, 'directory': None, 'queue': [], 'wake': threading.Event()}


def backfill_running(directory):
    with _WORKER_LOCK:
        thread = _WORKER['thread']
        return bool(thread is not None and thread.is_alive() and _WORKER['directory'] == directory)


def queue_backfill(directory, scan_names):
    """Queue subjects of one project for the background worker (another project's queue is dropped)."""
    with _WORKER_LOCK:
        if _WORKER['directory'] != directory:
            _WORKER['queue'] = []
            _WORKER['directory'] = directory
        for name in scan_names:
            if name not in _WORKER['queue']:
                _WORKER['queue'].append(name)
        thread = _WORKER['thread']
        if thread is None or not thread.is_alive():
            thread = threading.Thread(target=_backfill_worker, name='rigid-quality-backfill', daemon=True)
            _WORKER['thread'] = thread
            thread.start()
        _WORKER['wake'].set()
        return len(_WORKER['queue'])


def _backfill_worker():
    while True:
        with _WORKER_LOCK:
            if not _WORKER['queue']:
                _WORKER['thread'] = None
                _REFERENCE_CACHE.update(key=None, foreground=None)  # release the reference mask
                return
            directory = _WORKER['directory']
            scan_name = _WORKER['queue'][0]
        try:
            result = backfill_subject(directory, scan_name)
        except Exception as exc:  # noqa: BLE001 - a failed backfill only means no score
            print(f"[rigid quality] backfill of {scan_name} failed: {exc}")
            result = {'status': 'skipped'}
        if result.get('status') == 'busy':
            # A tool is running: wait (a new POST wakes us early), then try again.
            _WORKER['wake'].clear()
            _WORKER['wake'].wait(BUSY_RETRY_SECONDS)
            continue
        with _WORKER_LOCK:
            if _WORKER['directory'] == directory and _WORKER['queue'] and _WORKER['queue'][0] == scan_name:
                _WORKER['queue'].pop(0)


class RigidAlignmentQualityView(APIView):
    """
    GET  ?directory=...                       -> rigid_alignment_quality (read-only)
    POST {directory, scan_names: [...]}       -> queue a background backfill, returns at once

    Drives the rigid alignment quality % next to the rigid alignment icon in the
    working-directory list and grid views.
    """

    def get(self, request):
        directory = request.query_params.get('directory')
        if not directory or not os.path.isdir(directory):
            return Response({'error': 'directory is required'}, status=status.HTTP_400_BAD_REQUEST)
        return Response(rigid_alignment_quality(directory))

    def post(self, request):
        directory = request.data.get('directory')
        names = request.data.get('scan_names')
        if names is None and request.data.get('scan_name'):
            names = [request.data.get('scan_name')]
        if not directory or not os.path.isdir(directory) or not isinstance(names, list):
            return Response({'error': 'directory and scan_names are required'}, status=status.HTTP_400_BAD_REQUEST)
        valid = [
            n for n in names
            if isinstance(n, str) and n not in ('.', '..') and os.path.basename(n) == n
            and os.path.isfile(os.path.join(directory, "extracted", n, f"{n}.json"))
        ]
        queued = queue_backfill(directory, valid) if valid else 0
        return Response({'status': 'queued', 'queued': queued})
