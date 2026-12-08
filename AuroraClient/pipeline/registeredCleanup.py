"""
Registered-cohort Clean mesh (beta, Alejandro 2026-11-26).

When the scans of a project are elastically registered to the current reference,
Batch cleanup mesh offers a different mode. Its premise (Alejandro):

    Every elastic registration is as well matched as it can be, but the reference may
    hold only a subset of the anatomy, cleaned before or after the registration (for
    example the skull without the vertebrae). The reference's thresholded anatomy,
    carried back into each subject, therefore says roughly which anatomy to keep;
    everything else can go.

A registration error must never decide where a cut goes. So the warped reference mask
is only a SEED that votes; the cuts themselves come from the subject's own grey values
(the Clean mesh "Split by Grey level" tree, cleanMeshNecks.build_grey_hierarchy), which
separates bones at the darker joints between them. Alejandro's assumption, which the
method relies on: a wrong registration that drapes the seed over extra anatomy never
finds split parameters that keep that extra anatomy together with the main one, because
the extra anatomy is its own piece of the grey tree and only gets a minority of seed.

Per subject (plan_subject, all on the subject's last edit BEFORE its elastic edit, E-1,
which is the image the elastic registration warped):

  1. Seed. The reference's current edit is thresholded at the reference's own threshold
     after the reference's own Clean mesh blur (blurred > threshold, as Clean mesh does)
     and warped into the subject's E-1 space with the subject's inverse elastic transform
     (`_elastic_inv.nii.gz`, preceded by the inverted `_elastic_inv.mat` when the
     registration had an affine stage), nearest neighbour. The seed is never saved.
  2. Pieces. Clean mesh's islands of E-1 (subject threshold of that edit, a blur from
     step 4) are split into grey basins (build_grey_hierarchy). A min piece size p glues
     every basin smaller than p % of the foreground (and every contact that is no
     narrowing) onto its neighbour: these glued groups are the "leaves" at p. Separate
     islands are always separate leaves.
  3. Vote. Each leaf is kept when at least KEEP_FRACTION (half) of its own voxels lie
     under the seed ("as long as most of it stays"), removed otherwise.
  4. Adaptive split, searched per scan (images differ, so the reference's values only
     guide it). p is swept from coarse to fine over MIN_PIECE_LADDER (down to "any
     size", plus the reference's saved Clean mesh min piece size). Finer leaves can only agree better with the seed (majority voting on
     a refinement never loses agreement), so the agreement A(p) = sum over leaves of
     max(seed voxels, other voxels) is largest at the finest p. The split used is the
     COARSEST p whose agreement is within the tolerance (default 1 % of the seeded
     anatomy) of the best: split only as much as needed, so thin parts of the main
     anatomy are not cut off and judged on their own. Leaves that stay mixed are
     resolved locally in step 4c (they are no longer flagged, see below).
 4b. Rescue (2026-11-28). The tolerance is global, so one genuine piece glued to extra
     anatomy at the chosen size (a joint with little grey narrowing) can go with it. The
     removed side alone is re-voted on the finest leaves (min piece size 0): a part that
     is at least half under the seed AND holds at least RESCUE_MIN_SEED_PERCENT % of the
     seed on the bone is kept again (rescue_seeded_pieces). Kept leaves are never
     re-voted, so thin parts of the main anatomy stay protected; seed spilling as a thin
     rim over a joint is too small to bring anything back.
 4c. Contested pieces (Alejandro, 2026-12-03, from the papps2 rodent skulls of Fernando's
     osa project, where the mandible and the skull meet at the occluding molars and the
     TMJ with almost no grey narrowing). A leaf is CONTESTED when the seed clearly
     contradicts its vote, by more than any plausible registration error:
       - a kept leaf holds bone farther than CONTEST_DISTANCE_VOXELS outside the seed
         (a block of anatomy the reference does not have is glued to kept anatomy), or
       - a removed leaf holds at least RESCUE_MIN_SEED_PERCENT % of the seed on the bone
         (reference anatomy glued to extra anatomy; thin bone has no deep seed core, so
         the amount of seed is the test here, not its depth).
     Uncontested leaves keep their vote: where the grey tree separates the anatomy
     cleanly, a registration error of several voxels never moves a cut (Longshanks
     mouse benchmark below: unchanged even at 4 voxels RMS error). Each contested leaf
     is re-cut voxel by voxel (recut_contested_pieces): the bone under the seed and the
     bone farther than RECUT_RING_VOXELS outside it are the two markers, and the ring
     between them is flooded on the inverted blurred grey values (watershed), so the
     cut lands at the darkest valley (joint, occlusal gap) within the ring, never at
     the seed's own border. Bone of a contested leaf reached by no marker keeps its vote.
     This is the idea set of (b) "use the warped mask grown by ~2 voxels", (c) "where
     the growth runs into touching anatomy use the ungrown mask" and (d) "at those
     contacts, cut on the local grey values", done in one local step: the watershed
     is rank based, so it needs no contrast stretch.
     Evidence (2026-12-03, ground truth = each reference's own uncleaned edit and its
     final cleaned edit, seed = the cleaned anatomy moved by a smooth random warp of
     0-4 voxels RMS; scripts and numbers in the thread report):
       papps2 (brach_11): Dice 0.977 for the previous search at every error level (it
       kept 4.7 % extra anatomy even with a perfect seed); with step 4c 0.990 at 0-2
       voxels RMS and 0.976 at 4. Longshanks mouse atlas: 1.000 for both at all levels.
     Blur (fail fast, 2026-12-03): ONE split at the reference's saved Clean mesh blur
     (0 if none; or the pinned blur). The former search of up to 4 blurs plus a 3x finer
     grey sweep (~33 s each on papps2) only chased the mixed-leaf flag, which step 4c
     now resolves; on papps2 it still ended flagged on every scan it was tried on.
  5. Mask. Kept leaves are the new, precise anatomy mask (at the subject threshold).
     It grows by a margin of a few voxels, never into removed pieces, so the darker
     partial-volume rim of the kept bone survives and its surface does not shrink.

Apply (apply_subject_cleanup) then uses the existing isolate-and-insert paradigm
(MaskOutLabelsView in maskOperations.py), on both edits:
  - the cleaned E-1 is inserted as `_edit_E_masked` and the elastic edit moves up to
    E+1 (all its sidecars, lossy rows, intensity mapping names and threshold entry);
  - the same mask is carried onto the elastic edit with the forward elastic transform
    (`_elastic_fwd.nii.gz`, then `_elastic_fwd.mat` if present), nearest neighbour, and
    the elastic volumes (full and lossy) are backed up (`.nii.backup.gz`) and cleaned
    the same way, so deleting the masked edit restores the elastic and moves it back
    (DeleteEditView), exactly as for a single-scan isolate.
Mode 'isolate' (the existing paradigm, the only one the dialog uses) keeps only the mask;
mode 'remove' (API only) zeroes only the removed pieces (plus the margin) and leaves
sub-threshold greys untouched: the same mesh, different voxels below the threshold.
Segmentation masks are never changed: the E-1 mask is copied onto the masked edit and
the elastic edit's mask stays as it is. Registration metrics (elastic_dice, ncc, ...)
are left as computed at registration; the cleanup stores its own before/after Dice
and NCC against the current reference edit in `registered_mesh_cleanup`.
Linked children (warped with their main's deformation, no warps of their own) replay
the main's exact masks on their own E-1 and elastic edits, so the group stays
voxel-for-voxel identical.

Plan results are cached per subject in `<project>/.aurora_registered_cleanup/` with a
signature of every input and setting, so Apply cleans exactly what the plan showed.
"""

import base64
import concurrent.futures
import hashlib
import io
import json
import math
import os
import re
import tempfile
import traceback
from datetime import datetime, timezone

import nibabel as nib
import numpy as np
from scipy import ndimage

from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView
from channels.layers import get_channel_layer
from asgiref.sync import async_to_sync

from .niftiVoxels import nifti_voxels
from .crashSafety import (
    subject_transaction,
    tracked_rename,
    atomic_write_json,
    atomic_copy,
)
from .cleanMeshNecks import GREY_LEVELS, build_grey_hierarchy, merge_order
from .lowMemoryVolumeOps import label_sizes
from .editThresholds import (
    freeze_edit_thresholds,
    normalize_threshold_edit_stem,
    rename_old_threshold_edit,
    resolve_edit_threshold,
    upsert_old_threshold,
)
from .atlas_paths import REFERENCE_ATLAS_SUBJECT, elastic_target_reason, read_selected_reference
from .coordinateFrames import is_preserved_mesh_metadata, list_extracted_scan_names
from .batch_flag_filter import apply_flag_filter, load_flagged_subject_names, normalize_flag_filter_value
from .linkedScans import get_link_group
from .landmarkSchemes import all_scheme_ids, distances_filename, landmarks_filename  # Landmark schemes
from .registrationTools import RegistrationTools
from .parallelGzip import atomic_nib_save_parallel  # same voxels/header as nib.save, gzip on several cores
from .parallelVolumeOps import plan_scan_workers
from . import resourceGovernor  # the batch is governed while it runs (2.0.3)
from .maskOperations import (
    _elastic_files_for_slot,
    _fix_lossy_compression_after_elastic_bump,
    _masked_voxels_for_save,
    _resolve_non_elastic_edit_volume,
)


# ----- Rule constants (documented in the module docstring) -----
KEEP_FRACTION = 0.5            # a leaf is kept when at least half of it is under the seed
MIXED_LOW, MIXED_HIGH = 0.25, 0.75   # seed share of a leaf that counts as "mixed"
MIN_PIECE_LADDER = (10.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.0)  # % of foreground
RESCUE_MIN_SEED_PERCENT = 0.1  # step 4b: a rescued piece holds >= 0.1 % of the seed on the bone
# Step 4c (2026-12-03). Distances in voxels of the subject's edit before the elastic.
# CONTEST_DISTANCE_VOXELS: kept bone this far outside the seed cannot be a registration
#   error (papps2 subjects behave like a 1-2 voxel RMS warp error; 6 voxels contested
#   whole Longshanks skulls at 4 voxels RMS and cut bone, 10 did not).
# RECUT_RING_VOXELS: half-width of the ring where a contested cut may move off the
#   seed's border (3 lost less bone than 2 at 2-4 voxels RMS, 5 kept more extra anatomy).
CONTEST_DISTANCE_VOXELS = 10.0
RECUT_RING_VOXELS = 3
# Removed 2026-12-03 with the blur search (step 4c): BLUR_CANDIDATES = (0, .5, 1, 1.5, 2, 3),
# MAX_BLUR_TRIES = 4, FINE_GREY_LEVELS = 3 * GREY_LEVELS, QC_MAX_MIXED = 0.01.
DEFAULT_TOLERANCE_PERCENT = 1.0  # agreement tolerance, % of the seeded anatomy
# Optimized run (2026-12-04, RegisteredCleanupApplyView): most scans cleaned at once, and the
# working memory of one scan per voxel of its edit before the elastic. Measured on papps2
# (706 x 408 x 502 uint16, 144.6 M voxels): peak RSS 11.2 GB for plan + apply (grey tree,
# step 4c distance map and watershed, two ANTs warps, metrics surfaces) = 77 B/voxel,
# rounded up. Threads: 4 scans side by side took 336 s where one takes ~160 s (1.9x; the
# grey tree and the alpaca outer-mesh waves hold the GIL), so more than 4 adds RAM, not speed.
REGISTERED_CLEANUP_MAX_WORKERS = 4
REGISTERED_CLEANUP_BYTES_PER_VOXEL = 100   # measured 97 (bench 2026-12-08)
# The seed, reference volume and metric side, prepared once and held for the whole batch:
# measured ~27-29 bytes per reference voxel (+1.3 GB at 49 M, +7.9 GB at 278 M).
REGISTERED_CLEANUP_SHARED_BYTES_PER_REFERENCE_VOXEL = 30
DEFAULT_MARGIN_VOXELS = 2

# Quality flags (plan + provenance). Generous: thresholds differ between scans.
QC_MIN_SEED_RECALL = 0.90      # kept anatomy should cover >= 90 % of the seed on the bone
QC_VOLUME_RATIO = (0.75, 1.33)  # kept bone voxels / seed voxels
# Registration miss (Alejandro 2026-12-04, papps2 brach_12 lost an ear): where the elastic
# registration failed locally, part of the warped reference lands over EMPTY space and the
# subject's real anatomy there lies outside the seed, so its pieces are voted out and
# removed. Recall and the volume ratio do not see it (the seed that misses the bone is not
# "seed on the bone", and the rest of the skull keeps the volume plausible). Measure: the
# largest connected block of seed farther than QC_OFF_BONE_DISTANCE_VOXELS from any bone,
# in % of the seed. On the 28 papps2 scans it was <= 0.8 % on 23 and 2.9-11.7 % on 5
# (brach_12 11.7 %, its elastic NCC 0.28; brach_7103_5_8, brach_71101_1_3, _3a, brach_7104_2_4,
# each with more removed than kept bone around the block), so 2 % flags the misses only.
QC_OFF_BONE_DISTANCE_VOXELS = 3
QC_MAX_OFF_BONE_SEED_PERCENT = 2.0

SETTINGS_KEY = 'registered_mesh_cleanup'
CACHE_DIRNAME = '.aurora_registered_cleanup'
PREVIEW_MAX_SIDE = 180
MODES = ('isolate', 'remove')


# ======================================================================================
# Small helpers
# ======================================================================================

def _send_progress(progress, scan_name, message, total, current):
    channel_layer = get_channel_layer()
    if channel_layer is None:
        return
    async_to_sync(channel_layer.group_send)(
        'progress_group',
        {
            'type': 'send_progress',
            'progress': progress,
            'scan_name': scan_name,
            'custom_message': message,
            'total': total,
            'current': current,
        },
    )


def _load_json(path):
    with open(path, 'r') as jf:
        return json.load(jf)


def _top_slot(scan_dir, name):
    """Highest edit slot in the subject folder (full-res or lossy), or None."""
    slot_re = re.compile(rf"^{re.escape(name)}(?:_lossy)?_edit_(\d+)_")
    slots = [
        int(m.group(1))
        for m in (slot_re.match(f) for f in os.listdir(scan_dir)
                  if os.path.isfile(os.path.join(scan_dir, f)))
        if m
    ]
    return max(slots) if slots else None


def _lossy_stem(stem, name):
    """Lossy twin of a full-res stem (raw `<name>` -> `<name>_lossy`)."""
    if '_edit_' in stem:
        return stem.replace('_edit_', '_lossy_edit_', 1)
    return f"{name}_lossy"


def _file_signature(path):
    try:
        st = os.stat(path)
        return [os.path.basename(path), int(st.st_size), int(st.st_mtime_ns)]
    except OSError:
        return [os.path.basename(str(path)), None, None]


def _float_or(value, default):
    try:
        v = float(value)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _load_stored(img):
    """
    Voxels of `img` ready to be zeroed and saved back with its header, plus a saver.

    Unscaled integer scans load in their stored dtype (nifti_voxels, no float64 copy);
    anything else follows MaskOutLabelsView (get_fdata, then _masked_voxels_for_save).
    """
    stored = np.dtype(img.get_data_dtype())
    dataobj = img.dataobj
    scaled = getattr(dataobj, 'slope', 1.0) != 1.0 or getattr(dataobj, 'inter', 0.0) != 0.0
    if stored.kind in 'iu' and not scaled:
        return nifti_voxels(img, stored), (lambda arr: arr)
    return img.get_fdata(), (lambda arr: _masked_voxels_for_save(arr, img))


def settings_from_request(data, reference_defaults=None):
    """
    Normalized cleanup settings. The split values are NOT user settings: each scan
    searches its own min piece size (module docstring, step 4) at the reference's saved
    Clean mesh blur. The request may still pin gaussian_blur (another blur for every
    scan) or change the internal tolerance / margin, for scripts.
    """
    data = data or {}
    ref = reference_defaults or {}
    mode = str(data.get('mode') or 'isolate').lower()
    if mode not in MODES:
        mode = 'isolate'
    ref_piece = ref.get('min_piece_percent')
    pinned = data.get('gaussian_blur')
    return {
        'mode': mode,
        # The reference's own blur: used for its seed, and the start of the blur search.
        'reference_blur': max(0.0, min(10.0, _float_or(ref.get('gaussian_blur'), 0.0))),
        # The reference's saved min piece size, added to the ladder (None when it saved none).
        'reference_min_piece_percent': (max(0.0, min(10.0, _float_or(ref_piece, 0.0)))
                                        if ref_piece is not None else None),
        'pinned_blur': None if pinned is None else max(0.0, min(10.0, _float_or(pinned, 0.0))),
        'tolerance_percent': max(0.0, min(20.0, _float_or(data.get('tolerance_percent'), DEFAULT_TOLERANCE_PERCENT))),
        'margin_voxels': int(max(0, min(10, round(_float_or(data.get('margin_voxels'), DEFAULT_MARGIN_VOXELS))))),
    }


def split_blur(settings):
    """
    The one blur of the split (fail fast, step 4c): the pinned blur, else the reference's.
    Until 2026-12-03 this was blur_candidates, a search of up to MAX_BLUR_TRIES blurs.
    """
    if settings.get('pinned_blur') is not None:
        return settings['pinned_blur']
    return settings['reference_blur']


# ======================================================================================
# Reference seed source and subject eligibility
# ======================================================================================

def reference_seed_source(directory, reference):
    """
    The reference edit the seed comes from: its current (newest) edit, with the
    threshold that edit shows and the Clean mesh settings the reference saved (the
    start of each scan's split search). Raises ValueError with a readable reason.
    """
    if not reference:
        raise ValueError('No reference is selected for this project.')
    ref_dir = os.path.join(directory, 'extracted', reference)
    json_path = os.path.join(ref_dir, f"{reference}.json")
    if not os.path.isfile(json_path):
        raise ValueError(f'The reference {reference} has no extracted volume.')
    meta = _load_json(json_path)
    if is_preserved_mesh_metadata(meta):
        raise ValueError('The reference is a preserved mesh; this mode needs voxel scans.')
    top = _top_slot(ref_dir, reference)
    image_path = _resolve_non_elastic_edit_volume(ref_dir, reference, -1 if top is None else top)
    if not image_path or 'elastic' in os.path.basename(image_path).lower():
        raise ValueError(f'Could not find the current edit of the reference {reference}.')
    stem = os.path.basename(image_path)[:-len('.nii.gz')]
    threshold = resolve_edit_threshold(meta, ref_dir, reference, stem)
    if threshold is None:
        raise ValueError(f'The reference {reference} has no threshold.')
    saved = meta.get('mesh_cleanup_settings') if isinstance(meta.get('mesh_cleanup_settings'), dict) else {}
    defaults = {}
    if saved.get('gaussian_blur') is not None:
        defaults['gaussian_blur'] = _float_or(saved.get('gaussian_blur'), 0.0)
    if saved.get('neck_min_piece_percent'):
        defaults['min_piece_percent'] = _float_or(saved.get('neck_min_piece_percent'), 0.0)
    shape = tuple(int(s) for s in nib.load(image_path).shape[:3])
    return {
        'name': reference,
        'dir': ref_dir,
        'image_path': image_path,
        'stem': stem,
        'threshold': float(threshold),
        'saved_settings': defaults,
        'shape': shape,
    }


def subject_eligibility(directory, name, reference):
    """
    Whether `name` can be cleaned in this mode, and the files it needs.

    Returns {'eligible': bool, 'reason': str, ...paths}. Linked children are not listed
    here (they replay their main's masks, see linked_children_for).
    """
    from .views import _elastic_slot_numbers, _has_complete_voxel_elastic_registration

    out = {'name': name, 'eligible': False, 'reason': ''}
    scan_dir = os.path.join(directory, 'extracted', name)
    json_path = os.path.join(scan_dir, f"{name}.json")
    try:
        meta = _load_json(json_path)
    except (OSError, json.JSONDecodeError):
        out['reason'] = 'metadata could not be read'
        return out
    if meta.get('faulty', False):
        out['reason'] = 'marked faulty'
        return out
    if is_preserved_mesh_metadata(meta):
        out['reason'] = 'preserved mesh (voxel scans only)'
        return out
    if not _has_complete_voxel_elastic_registration(directory, name):
        out['reason'] = 'not elastically registered'
        return out
    # Shared check of every tool that uses the warps against the current reference.
    target_reason = elastic_target_reason(meta, reference)
    if target_reason:
        out['reason'] = target_reason
        return out
    slots = _elastic_slot_numbers(scan_dir, name)
    if len(slots) != 1:
        out['reason'] = f'{len(slots)} elastic edits (expected one)'
        return out
    elastic_slot = slots[0]
    if _top_slot(scan_dir, name) != elastic_slot:
        out['reason'] = 'has edits after the elastic edit (delete them first)'
        return out
    if os.path.isfile(os.path.join(scan_dir, f"{name}_edit_{elastic_slot}_elastic.nii.backup.gz")):
        out['reason'] = 'a masked edit is already inserted before the elastic (delete it to clean again)'
        return out
    elastic_stem = f"{name}_edit_{elastic_slot}_elastic"
    paths = {
        'elastic_path': os.path.join(scan_dir, f"{elastic_stem}.nii.gz"),
        'inv_warp': os.path.join(scan_dir, f"{elastic_stem}_inv.nii.gz"),
        'fwd_warp': os.path.join(scan_dir, f"{elastic_stem}_fwd.nii.gz"),
        'inv_mat': os.path.join(scan_dir, f"{elastic_stem}_inv.mat"),
        'fwd_mat': os.path.join(scan_dir, f"{elastic_stem}_fwd.mat"),
    }
    for key in ('inv_warp', 'fwd_warp'):
        if not os.path.isfile(paths[key]):
            out['reason'] = f'missing elastic field {os.path.basename(paths[key])}'
            return out
    has_inv_mat, has_fwd_mat = os.path.isfile(paths['inv_mat']), os.path.isfile(paths['fwd_mat'])
    if has_inv_mat != has_fwd_mat:
        out['reason'] = 'the elastic affine stage is incomplete (only one of the .mat files exists)'
        return out
    if not has_inv_mat:
        paths['inv_mat'] = paths['fwd_mat'] = None
    pre_path = _resolve_non_elastic_edit_volume(scan_dir, name, elastic_slot - 1)
    if not pre_path:
        out['reason'] = f'the edit before the elastic (edit {elastic_slot - 1}) was not found'
        return out
    pre_stem = os.path.basename(pre_path)[:-len('.nii.gz')]
    out.update(paths)
    out.update({
        'eligible': True,
        'scan_dir': scan_dir,
        'json_path': json_path,
        'elastic_slot': elastic_slot,
        'elastic_stem': elastic_stem,
        'pre_path': pre_path,
        'pre_stem': pre_stem,
        'pre_threshold': float(resolve_edit_threshold(meta, scan_dir, name, pre_stem)),
        'elastic_threshold': _float_or(resolve_edit_threshold(meta, scan_dir, name, elastic_stem), None),
    })
    return out


def linked_children_for(directory, main_name):
    """Linked children that were warped with `main_name`'s elastic deformation."""
    group = get_link_group(directory, main_name)
    if not group or group.get('main') != main_name:
        return []
    children = []
    for child in group.get('children', []):
        try:
            meta = _load_json(os.path.join(directory, 'extracted', child, f"{child}.json"))
        except (OSError, json.JSONDecodeError):
            continue
        source = meta.get('elastic_from_linked')
        if isinstance(source, dict) and source.get('main') == main_name:
            children.append(child)
    return children


def child_eligibility(directory, child, main_elig):
    """A linked child can replay its main's masks: same grids, one elastic on top, no insert yet."""
    out = {'name': child, 'eligible': False, 'reason': ''}
    scan_dir = os.path.join(directory, 'extracted', child)
    json_path = os.path.join(scan_dir, f"{child}.json")
    try:
        meta = _load_json(json_path)
    except (OSError, json.JSONDecodeError):
        out['reason'] = 'metadata could not be read'
        return out
    if meta.get('faulty', False):
        out['reason'] = 'marked faulty'
        return out
    slot_re = re.compile(rf"^{re.escape(child)}_edit_(\d+)_elastic\.nii\.gz$")
    slots = sorted(int(m.group(1)) for m in (slot_re.match(f) for f in os.listdir(scan_dir)) if m)
    if len(slots) != 1:
        out['reason'] = f'{len(slots)} elastic edits (expected one)'
        return out
    elastic_slot = slots[0]
    if _top_slot(scan_dir, child) != elastic_slot:
        out['reason'] = 'has edits after the elastic edit'
        return out
    if os.path.isfile(os.path.join(scan_dir, f"{child}_edit_{elastic_slot}_elastic.nii.backup.gz")):
        out['reason'] = 'a masked edit is already inserted before the elastic'
        return out
    pre_path = _resolve_non_elastic_edit_volume(scan_dir, child, elastic_slot - 1)
    elastic_path = os.path.join(scan_dir, f"{child}_edit_{elastic_slot}_elastic.nii.gz")
    if not pre_path:
        out['reason'] = 'the edit before the elastic was not found'
        return out
    if tuple(nib.load(pre_path).shape[:3]) != tuple(nib.load(main_elig['pre_path']).shape[:3]):
        out['reason'] = 'its edit before the elastic is not on the main scan\'s grid'
        return out
    if tuple(nib.load(elastic_path).shape[:3]) != tuple(nib.load(main_elig['elastic_path']).shape[:3]):
        out['reason'] = 'its elastic edit is not on the main scan\'s elastic grid'
        return out
    pre_stem = os.path.basename(pre_path)[:-len('.nii.gz')]
    elastic_stem = f"{child}_edit_{elastic_slot}_elastic"
    out.update({
        'eligible': True,
        'scan_dir': scan_dir,
        'json_path': json_path,
        'elastic_slot': elastic_slot,
        'elastic_stem': elastic_stem,
        'elastic_path': elastic_path,
        'pre_path': pre_path,
        'pre_stem': pre_stem,
        'pre_threshold': float(resolve_edit_threshold(meta, scan_dir, child, pre_stem)),
    })
    return out


# ======================================================================================
# Warps (nearest neighbour, ANTs conventions)
# ======================================================================================

def _warp_binary(mask, source_path, target_path, transformlist, whichtoinvert, fov_path):
    """
    Warp a boolean volume on `source_path`'s grid onto `target_path`'s grid.

    The displacement field (the one .nii.gz entry of transformlist) is first checked
    against the physical extent of `fov_path` with
    RegistrationTools.ensure_displacement_field_fov (temp copy when it needs healing,
    never rewritten in place here), as PropagateMaskView does for shrink-path fields.
    """
    import ants

    tools = RegistrationTools()
    fov_image = ants.image_read(fov_path)
    healed = []
    tlist = []
    for t in transformlist:
        if str(t).endswith('.nii.gz'):
            fixed = tools.ensure_displacement_field_fov(t, fov_image, rewrite_in_place=False)
            if fixed != t:
                healed.append(fixed)
            tlist.append(fixed)
        else:
            tlist.append(t)
    fov_image = None
    try:
        # Full geometry from ants.image_read, as PropagateMaskView does
        # (image_header_info rounds spacing and origin to 4 decimals: too coarse for
        # micro-CT voxel sizes).
        source = ants.image_read(source_path)
        moving = ants.from_numpy(
            mask.astype(np.float32),
            spacing=source.spacing, origin=source.origin, direction=source.direction,
        )
        source = None
        target = ants.image_read(target_path)
        proxy = ants.from_numpy(
            np.zeros(target.shape[:3], dtype=np.float32),
            spacing=target.spacing, origin=target.origin, direction=target.direction,
        )
        target = None
        warped = ants.apply_transforms(
            fixed=proxy, moving=moving, transformlist=tlist, whichtoinvert=list(whichtoinvert),
            interpolator='nearestNeighbor', defaultvalue=0, singleprecision=False,
        )
        return warped.numpy() > 0.5
    finally:
        for path in healed:
            try:
                os.remove(path)
            except OSError:
                pass


def warp_reference_seed(seed, reference_path, elig):
    """Reference grid -> subject E-1 grid: inverse elastic ([inv.mat inverted], InverseWarp)."""
    if elig.get('inv_mat'):
        tl, wti = [elig['inv_mat'], elig['inv_warp']], [True, False]
    else:
        tl, wti = [elig['inv_warp']], [False]
    return _warp_binary(seed, reference_path, elig['pre_path'], tl, wti, fov_path=reference_path)


def warp_to_elastic(mask, elig):
    """Subject E-1 grid -> elastic (reference) grid: forward elastic ([Warp, fwd.mat])."""
    if elig.get('fwd_mat'):
        tl, wti = [elig['fwd_warp'], elig['fwd_mat']], [False, False]
    else:
        tl, wti = [elig['fwd_warp']], [False]
    return _warp_binary(mask, elig['pre_path'], elig['elastic_path'], tl, wti, fov_path=elig['elastic_path'])


def reference_seed_volume(ref_src, gaussian_blur):
    """The reference's anatomy: blurred > threshold, exactly as Clean mesh thresholds."""
    img = nib.load(ref_src['image_path'])
    data = nifti_voxels(img)
    blurred = data if not gaussian_blur else ndimage.gaussian_filter(data, sigma=gaussian_blur)
    return blurred > ref_src['threshold']


# ======================================================================================
# Seed-guided cut of the grey tree
# ======================================================================================

def leaf_roots(hier, min_piece_percent):
    """
    Root basin of every basin after only the always-joined merges at this min piece size
    (no-narrowing contacts and pieces smaller than min_piece_percent % of the foreground):
    the leaves of the seed vote. The always-joined merges come first in merge_order
    (strength inf), so this is the prefix of merges with merge_area == inf.
    """
    n = hier['basin_count']
    merge_a, merge_b, merge_area = merge_order(hier, min_piece_percent)
    parent = list(range(n + 1))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, h in zip(merge_a.tolist(), merge_b.tolist(), merge_area.tolist()):
        if h != math.inf:
            break
        ra, rb = find(a), find(b)
        if ra != rb:
            root, child = (ra, rb) if ra < rb else (rb, ra)
            parent[child] = root
    roots = np.asarray(parent, dtype=np.int64)
    while True:
        jumped = roots[roots]
        if np.array_equal(jumped, roots):
            break
        roots = jumped
    roots[0] = 0
    return roots


def vote_leaves(hier, basin_seed, min_piece_percent):
    """Majority vote of the seed on the leaves at one min piece size."""
    n = hier['basin_count']
    sizes = hier['basin_size'].astype(np.float64)
    roots = leaf_roots(hier, min_piece_percent)
    leaf_size = np.bincount(roots[1:], weights=sizes[1:], minlength=n + 1)
    leaf_seed = np.bincount(roots[1:], weights=basin_seed[1:].astype(np.float64), minlength=n + 1)
    present = leaf_size > 0
    frac = np.zeros(n + 1, dtype=np.float64)
    frac[present] = leaf_seed[present] / leaf_size[present]
    keep_leaf = present & (frac >= KEEP_FRACTION)
    mixed_leaf = present & (frac > MIXED_LOW) & (frac < MIXED_HIGH)
    agreement = float(np.sum(np.maximum(leaf_seed[present], leaf_size[present] - leaf_seed[present])))
    keep_basin = keep_leaf[roots]
    keep_basin[0] = False
    return {
        'min_piece_percent': float(min_piece_percent),
        'keep_basin': keep_basin,
        'agreement': agreement,
        'mixed_voxels': float(leaf_size[mixed_leaf].sum()),
        'mixed_leaves': int(np.count_nonzero(mixed_leaf)),
        'kept_voxels': float(leaf_size[keep_leaf].sum()),
        'leaves': int(np.count_nonzero(present)),
    }


def rescue_seeded_pieces(hier, basin_seed, keep_basin, seed_on_bone):
    """
    Step 4b (Alejandro, 2026-11-28, from mut_wt_203 of the MusMorph adult skulls): the
    removed side of the chosen split, re-voted on the FINEST leaves of the ladder.

    Why: the coarse split is chosen by a GLOBAL tolerance (1 % of the seeded anatomy), so
    one genuine piece of the reference anatomy whose joint with extra anatomy shows little
    grey narrowing can stay glued to that extra anatomy at the chosen min piece size, lose
    the vote with it, and go. In mut_wt_203 a ~19,500-voxel piece of the skull base (52 %
    under the seed) was glued to the atlas at 0.1 % (leaf of 75,000 voxels, 14 % seed) and
    removed; it is its own leaf from 0.05 % on, but the ~10,000 seed voxels it holds are
    below the 1 % tolerance (~18,000), so the finer split was never chosen.

    Rule: every finest leaf (min piece size 0: only no-narrowing contacts glued) is cut
    into its part removed by the chosen split; that part comes back when
      - at least KEEP_FRACTION of its voxels lie under the seed (the same vote as step 3),
      - and it holds at least RESCUE_MIN_SEED_PERCENT % of the seed on the bone, so a thin
        rim of seed spilling over a joint onto extra anatomy (registration error) never
        brings a sliver back: only a substantial block of reference anatomy does.
    It only ever ADDS anatomy, and only on the removed side, so the reason for the coarse
    split (thin parts of the kept anatomy are not cut off and judged on their own) still
    holds: kept leaves are never re-voted.

    Returns {'basins': bool per basin id (True = rescued), 'pieces': int, 'voxels': float}.
    """
    n = hier['basin_count']
    sizes = hier['basin_size'].astype(np.float64)
    removed = ~keep_basin
    removed[0] = False
    roots = leaf_roots(hier, 0.0)  # finest leaves (0.0 is on the ladder: merge order cached)
    weight = removed[1:].astype(np.float64)
    part_size = np.bincount(roots[1:], weights=sizes[1:] * weight, minlength=n + 1)
    part_seed = np.bincount(roots[1:], weights=basin_seed[1:].astype(np.float64) * weight, minlength=n + 1)
    min_seed = max(1.0, RESCUE_MIN_SEED_PERCENT / 100.0 * float(seed_on_bone))
    rescued_part = (part_size > 0) & (part_seed >= KEEP_FRACTION * part_size) & (part_seed >= min_seed)
    rescued_part[0] = False
    basins = rescued_part[roots] & removed
    basins[0] = False
    return {
        'basins': basins,
        'pieces': int(np.count_nonzero(rescued_part)),
        'voxels': float(part_size[rescued_part].sum()),
    }


def seed_guided_cut(hier, labeled_basins, seed, reference_piece_percent, tolerance_percent):
    """
    Choose the coarsest min piece size whose seed agreement is within tolerance of the
    best on the ladder (module docstring, step 4). Returns the chosen vote plus a short
    ladder summary for the provenance.
    """
    n = hier['basin_count']
    basin_seed = np.bincount(labeled_basins[seed], minlength=n + 1)[:n + 1].astype(np.int64)
    basin_seed[0] = 0
    seed_on_bone = float(basin_seed.sum())
    ladder = set(MIN_PIECE_LADDER)
    if reference_piece_percent is not None:
        ladder.add(float(reference_piece_percent))  # the reference's own choice is always a candidate
    ladder = sorted(ladder, reverse=True)
    votes = [vote_leaves(hier, basin_seed, p) for p in ladder]
    best = max(v['agreement'] for v in votes)
    allowed = tolerance_percent / 100.0 * max(seed_on_bone, 1.0)
    chosen = next(v for v in votes if v['agreement'] >= best - allowed)
    chosen = dict(chosen)
    # Step 4b: give back the seeded finest pieces that the coarse split glued into a
    # removed leaf (rescue_seeded_pieces). Agreement / mixed counts stay those of the
    # chosen split; the rescue is reported on its own.
    rescued = rescue_seeded_pieces(hier, basin_seed, chosen['keep_basin'], seed_on_bone)
    chosen['keep_basin'] = chosen['keep_basin'] | rescued['basins']
    chosen['kept_voxels'] += rescued['voxels']
    chosen['rescued_pieces'] = rescued['pieces']
    chosen['rescued_voxels'] = rescued['voxels']
    chosen['seed_on_bone'] = seed_on_bone
    chosen['agreement_share'] = chosen['agreement'] / max(float(hier['total_foreground']), 1.0)
    chosen['ladder'] = [
        {'min_piece_percent': v['min_piece_percent'], 'agreement': round(v['agreement'] / max(float(hier['total_foreground']), 1.0), 6),
         'mixed_leaves': v['mixed_leaves'], 'leaves': v['leaves']}
        for v in votes
    ]
    return chosen


def _padded_box(mask, pad):
    """Bounding box of `mask` grown by `pad` voxels (clipped), or None when it is empty."""
    boxes = ndimage.find_objects(mask.astype(np.uint8, copy=False))
    if not boxes or boxes[0] is None:
        return None
    return tuple(slice(max(0, s.start - pad), min(n, s.stop + pad)) for s, n in zip(boxes[0], mask.shape))


def recut_contested_pieces(labeled_basins, leaf_of_basin, keep_basin, islands, seed, blurred, seed_on_bone):
    """
    Step 4c (Alejandro, 2026-12-03; module docstring): re-cut, voxel by voxel, the leaves
    of the chosen split whose vote the seed clearly contradicts.

    labeled_basins: basin id per voxel (build_grey_hierarchy relabels the islands);
    leaf_of_basin: root basin of every basin at the chosen min piece size (leaf_roots);
    keep_basin: the vote after the step 4b rescue; islands / blurred: the Clean mesh
    foreground and the blurred scan it was thresholded from; seed: the warped seed.

    Contested leaf (both tests are far beyond a registration error, so a leaf that the
    seed only misses by a rim is never contested and keeps the vote of the grey tree):
      kept    and holds bone farther than CONTEST_DISTANCE_VOXELS outside the seed;
      removed and holds >= RESCUE_MIN_SEED_PERCENT % of the seed on the bone.
    Re-cut (inside the contested leaves only, so the cut never leaves them): markers are
      keep   = bone under the seed,
      remove = bone farther than RECUT_RING_VOXELS outside the seed (6-connected growth);
    the ring between them is flooded by a marker watershed on the inverted blurred grey
    values, so each ring voxel goes to the side it is brightest-connected to and the cut
    lands at the darkest valley inside the ring (a joint or an occlusal gap). Bone the
    flood cannot reach (no marker in its part of the leaf) keeps its vote.

    Memory: everything after the contest test runs on the bounding box of the contested
    leaves (seed distance map float64 8 B, markers int32 4 B, skimage watershed ~20-30 B
    per voxel of that box); the contest test itself needs the seed distance map on the
    bounding box of the bone.

    Returns (keep_fg, info) with info = {'pieces', 'voxels', 'percent', 'changed_voxels'}.
    """
    from skimage.segmentation import watershed

    leaf_map = leaf_of_basin.astype(labeled_basins.dtype, copy=False)
    leaf = leaf_map[labeled_basins]          # leaf id per voxel (0 = background)
    keep_fg = keep_basin[labeled_basins] & islands
    n = int(leaf_of_basin.size)
    info = {'pieces': 0, 'voxels': 0, 'percent': 0.0, 'changed_voxels': 0}

    # Contest test 1: kept bone far outside the seed.
    box = _padded_box(islands, 1)
    if box is None:
        return keep_fg, info
    far_out = np.zeros(islands.shape, dtype=bool)
    far_out[box] = ndimage.distance_transform_edt(~seed[box]) > CONTEST_DISTANCE_VOXELS
    far_out &= keep_fg
    far_kept = np.bincount(leaf[far_out], minlength=n)[:n]
    del far_out
    # Contest test 2: a substantial block of seed in a removed leaf.
    seed_removed = np.bincount(leaf[seed & islands & ~keep_fg], minlength=n)[:n]
    min_seed = max(1.0, RESCUE_MIN_SEED_PERCENT / 100.0 * float(seed_on_bone))
    contested = (far_kept > 0) | (seed_removed >= min_seed)
    contested[0] = False
    if not contested.any():
        return keep_fg, info
    region = contested[leaf] & islands
    del leaf

    box = _padded_box(region, RECUT_RING_VOXELS + 1)
    r_region = region[box]
    r_seed = seed[box]
    ring = ndimage.binary_dilation(r_seed, iterations=RECUT_RING_VOXELS)  # 6-connected, as the margin
    markers = np.zeros(r_region.shape, dtype=np.int32)
    markers[r_region & r_seed] = 1
    markers[r_region & ~ring] = 2
    del ring
    # Inverted grey: bright bone floods first, the darkest voxels between the two markers
    # are reached last and become the cut. (float32: blurred may be an unsigned type.)
    elevation = -np.asarray(blurred[box], dtype=np.float32)
    flooded = watershed(elevation, markers=markers, mask=r_region)
    del elevation, markers
    r_keep = keep_fg[box]
    new_keep = np.where(flooded == 0, r_keep, flooded == 1) & r_region
    changed = int(np.count_nonzero(new_keep != (r_keep & r_region)))
    r_keep[r_region] = new_keep[r_region]   # r_keep is a view of keep_fg
    voxels = int(np.count_nonzero(region))
    info = {
        'pieces': int(np.count_nonzero(contested)),
        'voxels': voxels,
        'percent': round(100.0 * voxels / max(int(np.count_nonzero(islands)), 1), 2),
        'changed_voxels': changed,
    }
    return keep_fg, info


# ======================================================================================
# Plan (dry run) for one subject
# ======================================================================================

def _plan_signature(settings, ref_src, elig):
    payload = {
        'settings': settings,
        'reference': [ref_src['name'], _file_signature(ref_src['image_path']), ref_src['threshold']],
        'subject': [
            elig['name'], _file_signature(elig['pre_path']), elig['pre_threshold'],
            _file_signature(elig['inv_warp']), _file_signature(elig['fwd_warp']),
            _file_signature(elig['inv_mat']) if elig.get('inv_mat') else None,
        ],
        'rules': [KEEP_FRACTION, MIXED_LOW, MIXED_HIGH, list(MIN_PIECE_LADDER), GREY_LEVELS,
                  RESCUE_MIN_SEED_PERCENT, CONTEST_DISTANCE_VOXELS, RECUT_RING_VOXELS, 'single-blur',
                  QC_OFF_BONE_DISTANCE_VOXELS, QC_MAX_OFF_BONE_SEED_PERCENT],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _cache_path(directory, name):
    return os.path.join(directory, CACHE_DIRNAME, f"{name}.npz")


def _write_cache(directory, name, signature, keep_fg, removed_fg, summary):
    folder = os.path.join(directory, CACHE_DIRNAME)
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{name}_", suffix='.npz', dir=folder)
    os.close(fd)
    try:
        np.savez_compressed(
            tmp,
            signature=np.asarray(signature),
            shape=np.asarray(keep_fg.shape, dtype=np.int64),
            keep=np.packbits(keep_fg.reshape(-1)),
            removed=np.packbits(removed_fg.reshape(-1)),
            summary=np.asarray(json.dumps(summary, default=float)),
        )
        os.replace(tmp, _cache_path(directory, name))
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _read_cache(directory, name, signature):
    path = _cache_path(directory, name)
    if not os.path.isfile(path):
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            if str(z['signature']) != signature:
                return None
            shape = tuple(int(s) for s in z['shape'])
            count = int(np.prod(shape))
            keep = np.unpackbits(z['keep'], count=count).astype(bool).reshape(shape)
            removed = np.unpackbits(z['removed'], count=count).astype(bool).reshape(shape)
            summary = json.loads(str(z['summary']))
        return keep, removed, summary
    except Exception as exc:  # a stale or broken cache only costs a recompute
        print(f"Registered cleanup: ignoring cache for {name}: {exc}")
        return None


def drop_cache(directory, name):
    try:
        os.remove(_cache_path(directory, name))
    except OSError:
        pass


def _preview_png(intensity, keep_fg, removed_fg, threshold):
    """
    Three maximum-intensity projections (one per axis) of the subject's E-1 edit: bone
    that stays in grey, rays through removed pieces tinted red. Returns a data: URL.
    """
    from PIL import Image

    panels = []
    for axis in (0, 1, 2):
        mip = np.max(intensity, axis=axis).astype(np.float32)
        kept = np.any(keep_fg, axis=axis)
        removed = np.any(removed_fg, axis=axis)
        bone = kept | removed
        hi = float(np.percentile(mip[bone], 99.5)) if np.any(bone) else float(threshold) + 1.0
        grey = np.clip((mip - float(threshold)) / max(hi - float(threshold), 1e-6), 0.0, 1.0)
        grey = 0.35 + 0.65 * grey
        rgb = np.zeros(mip.shape + (3,), dtype=np.float32)
        rgb[kept] = grey[kept, None] * np.array([0.93, 0.91, 0.86], dtype=np.float32)
        only_removed = removed & ~kept
        rgb[only_removed] = np.array([0.86, 0.18, 0.16], dtype=np.float32) * grey[only_removed, None]
        both = removed & kept
        rgb[both] = 0.5 * rgb[both] + 0.5 * np.array([0.86, 0.18, 0.16], dtype=np.float32)
        step = max(1, int(math.ceil(max(rgb.shape[:2]) / PREVIEW_MAX_SIDE)))
        rgb = rgb[::step, ::step]
        panels.append(np.rot90((rgb * 255).astype(np.uint8)))
    height = max(p.shape[0] for p in panels)
    gap = 4
    width = sum(p.shape[1] for p in panels) + gap * (len(panels) - 1)
    canvas = np.full((height, width, 3), 24, dtype=np.uint8)
    x = 0
    for p in panels:
        canvas[:p.shape[0], x:x + p.shape[1]] = p
        x += p.shape[1] + gap
    buffer = io.BytesIO()
    Image.fromarray(canvas).save(buffer, format='PNG', optimize=True)
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')


def _split_at_blur(data, threshold, blur, seed, settings):
    """
    The split of one subject: Clean mesh islands at this blur, the grey tree, the
    seed-guided cut (steps 2-4b), the re-cut of contested leaves (step 4c), and its QC.
    Returns a dict holding the masks.
    """
    from .preprocessingTools import label_threshold_islands  # noqa: lazy (heavy module)

    blurred, islands, labeled, sizes = label_threshold_islands(data, threshold, blur)
    if seed.shape != islands.shape:
        raise RuntimeError(f'warped seed shape {seed.shape} != scan shape {islands.shape}')
    hier = build_grey_hierarchy(labeled, sizes, blurred, threshold)  # relabels into basins
    cut = seed_guided_cut(hier, labeled, seed, settings.get('reference_min_piece_percent'),
                          settings['tolerance_percent'])
    # Step 4c on the leaves of the chosen min piece size (merge order is cached).
    leaves = leaf_roots(hier, cut['min_piece_percent'])
    keep_fg, recut = recut_contested_pieces(labeled, leaves, cut['keep_basin'], islands, seed, blurred,
                                            cut['seed_on_bone'])
    del labeled, hier, leaves

    bone = int(np.count_nonzero(islands))
    kept = int(np.count_nonzero(keep_fg))
    seed_total = int(np.count_nonzero(seed))
    seed_on_bone = int(np.count_nonzero(seed & islands))
    seed_kept = int(np.count_nonzero(seed & keep_fg))
    recall = seed_kept / seed_on_bone if seed_on_bone else 0.0
    ratio = kept / seed_total if seed_total else 0.0
    flags = []
    if kept == 0:
        flags.append('nothing would be kept (the seed does not cover any piece of the scan)')
    if seed_on_bone and recall < QC_MIN_SEED_RECALL:
        flags.append(f'kept anatomy covers only {100 * recall:.0f}% of the reference seed on the bone')
    if seed_total and not (QC_VOLUME_RATIO[0] <= ratio <= QC_VOLUME_RATIO[1]):
        flags.append(f'kept bone is {ratio:.2f}x the reference seed volume')
    off_bone = largest_off_bone_seed_percent(seed, islands)
    if off_bone > QC_MAX_OFF_BONE_SEED_PERCENT:
        flags.append(f'{off_bone:.1f}% of the reference anatomy lands on empty space in one block: the elastic '
                     'registration missed part of this scan (anatomy there would be removed); check or redo its registration')
    # No mixed-leaf flag since 2026-12-03: mixed leaves are contested and re-cut (step 4c).
    return {
        'blur': float(blur), 'levels': int(GREY_LEVELS), 'blurred': blurred, 'islands': islands,
        'keep_fg': keep_fg, 'cut': cut, 'recut': recut, 'flags': flags,
        'bone': bone, 'kept': kept, 'seed_total': seed_total, 'recall': recall, 'ratio': ratio,
    }


def largest_off_bone_seed_percent(seed, islands):
    """Largest connected block of seed farther than QC_OFF_BONE_DISTANCE_VOXELS from any
    bone (6-connected growth of the bone), in % of the seed (QC, see the constant)."""
    seed_total = int(np.count_nonzero(seed))
    if not seed_total:
        return 0.0
    box = _padded_box(seed, QC_OFF_BONE_DISTANCE_VOXELS + 1)
    near = ndimage.binary_dilation(islands[box], iterations=QC_OFF_BONE_DISTANCE_VOXELS)
    far = seed[box] & ~near
    del near
    labels, n = ndimage.label(far)
    if not n:
        return 0.0
    largest = int(label_sizes(labels, n)[1:].max())
    return 100.0 * largest / seed_total


def _attempt_row(attempt):
    cut = attempt['cut']
    return {
        'gaussian_blur': attempt['blur'], 'grey_levels': attempt['levels'],
        'min_piece_percent': cut['min_piece_percent'], 'agreement': round(cut['agreement_share'], 6),
        'mixed_leaves': cut['mixed_leaves'], 'seed_recall': round(attempt['recall'], 4),
        'flags': len(attempt['flags']),
    }


def plan_subject(directory, elig, ref_src, seed_reference, settings, with_preview=True):
    """
    Dry run for one eligible subject (module docstring, steps 1-5, without the margin).

    Returns (summary, keep_fg, removed_fg). summary['status'] is 'ready' (something to
    remove), 'clean' (nothing to remove) or 'failed' (nothing would be kept).
    Caches the masks for Apply.
    """
    name = elig['name']
    signature = _plan_signature(settings, ref_src, elig)
    img = nib.load(elig['pre_path'])
    data = nifti_voxels(img)
    threshold = elig['pre_threshold']
    seed = warp_reference_seed(seed_reference, ref_src['image_path'], elig)

    # One split (fail fast, module docstring step 4c): the reference's blur, or the
    # pinned one. 'tried' keeps its former list shape for the dialog and provenance.
    best = _split_at_blur(data, threshold, split_blur(settings), seed, settings)
    tried = [_attempt_row(best)]
    del data

    keep_fg, islands, cut = best['keep_fg'], best['islands'], best['cut']
    removed_fg = islands & ~keep_fg
    removed = int(np.count_nonzero(removed_fg))
    bone, kept = best['bone'], best['kept']
    if kept == 0:
        state = 'failed'
    elif removed == 0:
        state = 'clean'
    else:
        state = 'ready'
    summary = {
        'name': name,
        'status': state,
        'flags': best['flags'],
        'metrics': {
            'bone_voxels': bone,
            'kept_voxels': kept,
            'removed_voxels': removed,
            'removed_percent': round(100.0 * removed / bone, 3) if bone else 0.0,
            'seed_voxels': best['seed_total'],
            'seed_recall': round(best['recall'], 4),
            'kept_to_seed_ratio': round(best['ratio'], 4),
        },
        'split': {
            'gaussian_blur': best['blur'],
            'min_piece_percent': cut['min_piece_percent'],
            'grey_levels': best['levels'],
            'leaves': cut['leaves'],
            'mixed_leaves': cut['mixed_leaves'],
            # Step 4b: finest pieces given back from the removed side (rescue_seeded_pieces).
            'rescued_pieces': cut.get('rescued_pieces', 0),
            'rescued_voxels': int(cut.get('rescued_voxels', 0)),
            # Step 4c: leaves the seed contested, re-cut on the grey values (recut_contested_pieces).
            'contested_pieces': best['recut']['pieces'],
            'recut_voxels': best['recut']['voxels'],
            'recut_percent': best['recut']['percent'],
            'recut_changed_voxels': best['recut']['changed_voxels'],
            'ladder': cut['ladder'],
            'tried': tried,
        },
        'source_edit': elig['pre_stem'],
        'subject_threshold': threshold,
        'elastic_edit': elig['elastic_stem'],
    }
    if with_preview:
        try:
            summary['preview'] = _preview_png(best['blurred'], keep_fg, removed_fg, threshold)
        except Exception as exc:
            print(f"Registered cleanup: preview failed for {name}: {exc}")
    del best
    _write_cache(directory, name, signature, keep_fg, removed_fg,
                 {k: v for k, v in summary.items() if k != 'preview'})
    return summary, keep_fg, removed_fg


# ======================================================================================
# Apply: isolate-and-insert before the elastic, on both edits
# ======================================================================================

def zero_masks(keep_fg, removed_fg, settings):
    """
    Voxels to zero on E-1 and the set to carry onto the elastic grid.

    isolate: keep = kept bone grown by the margin, never into removed pieces; zero the
             rest. Carried set = keep (elastic: zero outside the warped keep).
    remove:  removed pieces grown by the margin, never into kept bone; zero those only.
             Carried set = the grown removed pieces (elastic: zero inside them).
    """
    margin = settings['margin_voxels']
    if settings['mode'] == 'isolate':
        carried = ndimage.binary_dilation(keep_fg, iterations=margin, mask=~removed_fg) if margin else keep_fg.copy()
        carried |= keep_fg
        return ~carried, carried
    carried = ndimage.binary_dilation(removed_fg, iterations=margin, mask=~keep_fg) if margin else removed_fg.copy()
    carried |= removed_fg
    return carried, carried


def _lossy_resolution_factor(metadata):
    resolution_factor = 2
    lc = metadata.get('lossy_compression')
    if isinstance(lc, list) and lc:
        resolution_factor = int(lc[-1].get('resolution_factor', resolution_factor) or resolution_factor)
    elif isinstance(lc, dict) and lc:
        resolution_factor = int(lc.get('resolution_factor', resolution_factor) or resolution_factor)
    return max(1, resolution_factor)


def _fit_to_shape(mask, shape, resolution_factor):
    """Full-res boolean mask on a lossy grid: stride like the lossy masks, else nearest zoom."""
    strided = mask[::resolution_factor, ::resolution_factor, ::resolution_factor]
    if strided.shape == tuple(shape):
        return strided
    factors = [t / s for t, s in zip(shape, mask.shape)]
    return ndimage.zoom(mask.astype(np.uint8), factors, order=0).astype(bool)[:shape[0], :shape[1], :shape[2]]


def _dice(a, b):
    total = int(np.count_nonzero(a)) + int(np.count_nonzero(b))
    return float(2.0 * np.count_nonzero(a & b) / total) if total else 0.0


# The registration quality numbers ElasticRegistrationView stores on the subject JSON.
ELASTIC_METRIC_KEYS = ('elastic_dice', 'elastic_ncc', 'elastic_unmatched', 'elastic_surface_distance', 'elastic_error')
METRICS_BACKUP_KEY = 'elastic_metrics_before_cleanup'


def reference_metric_side(reference_volume, reference_threshold, voxel_size):
    """
    The reference's half of registration_quality_metrics, computed once per run
    (2026-12-04, Optimized registered cleanup): the float32 reference, its outer-shell
    surface (0.3 blur, marching cubes at its threshold, alpaca outer mesh) and its sigma-1
    blur. They depend only on the reference, which is the same for every scan and for both
    the before and after measurements, so recomputing them (about 15 s per call on papps2,
    two calls per scan) only repeated identical work. Returns a dict, or None for no volume.
    The outer shell is None when its surface cannot be built (the surface distance then
    falls back exactly as before).
    """
    if reference_volume is None:
        return None
    from skimage import measure
    from .views import alpaca
    from .parallelVolumeOps import gaussian_filter  # same arrays as scipy's, threaded

    fixed = reference_volume.astype(np.float32, copy=False)
    rt = float(reference_threshold)
    side = {'fixed': fixed, 'threshold': rt, 'voxel_size': float(voxel_size), 'outer': None}
    try:
        fixed_s = gaussian_filter(fixed, 0.3)
        v_f, f_f, _, _ = measure.marching_cubes(fixed_s, level=rt, spacing=(float(voxel_size),) * 3)
        del fixed_s
        side['outer'] = alpaca.get_outer_mesh(v_f, f_f[:, ::-1])
    except Exception as exc:
        print(f"Registered cleanup: reference surface failed ({exc}); surface distance will be stored as 1 - 0")
    side['fixed_g'] = gaussian_filter(fixed, 1)
    return side


def registration_quality_metrics(reference_volume, elastic_volume, reference_threshold, elastic_threshold, voxel_size,
                                 reference_side=None):
    """
    The four registration quality numbers, computed with the same steps as
    ElasticRegistrationView (views.py, "Measuring registration quality"):
      elastic_dice:  2|M & F| / (|M| + |F|), M = elastic > its threshold, F = reference > its
                     threshold (raw intensities). No threshold search here: the elastic edit
                     keeps its threshold, so the Dice is read at that threshold (the
                     registration's path without Dice adjustment).
      elastic_ncc:   compute_union_mask_ncc (zero-mean NCC inside M | F).
      elastic_unmatched: compute_unmatched_percentage (largest block of F farther than 3
                     voxels from any of M, % of F).
      elastic_surface_distance: 1 - share of the outer-shell vertices of the elastic surface
                     farther than 6 voxels from the reference's outer shell (marching cubes
                     after a 0.3 blur, alpaca outer meshes), as calculate_surface_distance.
      elastic_error: |mean(Mg) - mean(Fg)| over the overlap of the sigma-1 blurred volumes
                     above the thresholds (intensity_mean_absolute_error).
    reference_side (reference_metric_side, computed once per run) supplies the reference's
    half; without it that half is computed here. Same numbers either way. The blurs use
    parallelVolumeOps.gaussian_filter, which gives the same arrays as scipy's.
    """
    from skimage import measure
    from .views import alpaca, compute_union_mask_ncc, compute_unmatched_percentage
    from .parallelVolumeOps import gaussian_filter

    if (reference_side is None or reference_side['voxel_size'] != float(voxel_size)
            or reference_side['threshold'] != float(reference_threshold)):
        # The shared half only applies to the same spacing and threshold (it always does
        # within one run: every subject is on the reference grid; checked anyway).
        reference_side = reference_metric_side(reference_volume, reference_threshold, voxel_size)
    fixed = reference_side['fixed']
    moving = elastic_volume.astype(np.float32, copy=False)
    rt, mt = float(reference_threshold), float(elastic_threshold)
    out = {
        'elastic_dice': _dice(moving > mt, fixed > rt),
        'elastic_ncc': float(compute_union_mask_ncc(fixed, moving, rt, mt)),
        # Unmatched Percentage (2026-12-04), as ElasticRegistrationView stores it.
        'elastic_unmatched': float(compute_unmatched_percentage(fixed, moving, rt, mt)),
    }
    try:
        if reference_side['outer'] is None:
            raise RuntimeError('no reference surface')
        spacing = (float(voxel_size),) * 3
        moving_s = gaussian_filter(moving, 0.3)
        v_m, f_m, _, _ = measure.marching_cubes(moving_s, level=mt, spacing=spacing)
        del moving_s
        ov_m, of_m = alpaca.get_outer_mesh(v_m, f_m[:, ::-1])
        ov_f, of_f = reference_side['outer']
        distances = alpaca.calculate_landmark_distances(ov_m, ov_f, of_f)
        portion = float(np.sum(distances > 6 * float(voxel_size)) / len(distances))
    except Exception as exc:
        print(f"Registered cleanup: surface distance failed ({exc}); stored as 1 - 0, like the registration")
        portion = 0.0
    out['elastic_surface_distance'] = 1.0 - portion
    fixed_g = reference_side['fixed_g']
    moving_g = gaussian_filter(moving, 1)
    overlap = (moving_g > mt) & (fixed_g > rt)
    out['elastic_error'] = (
        float(abs(np.mean(moving_g[overlap]) - np.mean(fixed_g[overlap]))) if np.any(overlap) else 0.0
    )
    return {k: round(float(v), 6) for k, v in out.items()}


def _refresh_lossy_projection(lossy_path, lossy_data):
    """
    Re-render the thumbnails (front and back projection PNGs) of a lossy volume cleaned
    in place; they are otherwise only made when the lossy file is first written.
    """
    from .registrationTools import generate_lossy_isometric_projection_png

    projection = lossy_path.replace('.nii.gz', '_projection.png')
    try:
        generate_lossy_isometric_projection_png(np.clip(lossy_data, 0, 255).astype(np.uint8), projection)
    except Exception as exc:
        print(f"Registered cleanup: could not refresh {os.path.basename(projection)}: {exc}")


def insert_cleanup_before_elastic(directory, elig, zero_pre, zero_elastic, provenance,
                                  reference_volume=None, reference_threshold=None, reference_side=None,
                                  gzip_threads=None):
    """
    The isolate-and-insert paradigm (MaskOutLabelsView) with a boolean zero mask:
      1. pin thresholds as shown, move the elastic edit E -> E+1 (sidecars, lossy rows,
         intensity mapping names, threshold key);
      2. save E-1 with `zero_pre` voxels zeroed as `_edit_E_masked` (+ lossy), copy the
         E-1 segmentation mask and landmarks onto it;
      3. back up the elastic volumes (`.nii.backup.gz`) and zero `zero_elastic` in them;
      4. write the threshold of the masked edit (= E-1's) and the provenance.
    Must run inside the subject's transaction (possibly on a worker thread next to other
    subjects, RegisteredCleanupApplyView). reference_side: the reference's half of the
    registration metrics, computed once per run (reference_metric_side). gzip_threads: this
    subject's share of the cores for the parallel .nii.gz writes (None = all).
    Returns the provenance written.
    """
    name = elig['name']
    scan_dir = elig['scan_dir']
    json_path = elig['json_path']
    E = elig['elastic_slot']
    masked_stem = f"{name}_edit_{E}_masked"
    masked_lossy_stem = f"{name}_lossy_edit_{E}_masked"
    old_elastic_stem = f"{name}_edit_{E}_elastic"
    new_elastic_stem = f"{name}_edit_{E + 1}_elastic"
    new_elastic_lossy_stem = f"{name}_lossy_edit_{E + 1}_elastic"

    # 1. Thresholds as the UI shows them now, before the files move.
    metadata = _load_json(json_path)
    freeze_edit_thresholds(metadata, scan_dir, name)
    elastic_threshold = resolve_edit_threshold(metadata, scan_dir, name, old_elastic_stem)
    for src in _elastic_files_for_slot(scan_dir, name, E):
        tracked_rename(src, src.replace(f"_edit_{E}_elastic", f"_edit_{E + 1}_elastic"))
    atomic_write_json(json_path, metadata, indent=4)
    _fix_lossy_compression_after_elastic_bump(json_path, E, E + 1)

    # 2. Cleaned E-1 as the inserted masked edit.
    pre_img = nib.load(elig['pre_path'])
    pre_data, to_saveable = _load_stored(pre_img)
    pre_data[zero_pre] = 0
    pre_data = to_saveable(pre_data)
    atomic_nib_save_parallel(nib.Nifti1Image(pre_data, pre_img.affine, header=pre_img.header),
                             os.path.join(scan_dir, f"{masked_stem}.nii.gz"), threads=gzip_threads)
    metadata = _load_json(json_path)
    voxel_size = metadata.get('voxel_size', 1.0)
    RegistrationTools().save_as_lossy_nifti(pre_data, voxel_size, json_path,
                                            os.path.join(scan_dir, f"{masked_lossy_stem}.nii.gz"))
    del pre_data
    pre_stem = elig['pre_stem']
    copies = [
        (f"{pre_stem}.nii.mask.gz", f"{masked_stem}.nii.mask.gz"),
        (f"{_lossy_stem(pre_stem, name)}.nii.mask.gz", f"{masked_lossy_stem}.nii.mask.gz"),
    ]
    # Landmark schemes: carry every scheme's landmarks + distances onto the masked edit
    # (main keeps the legacy names), else a custom scheme loses its points here.
    for scheme_id in all_scheme_ids(directory):
        copies.append((landmarks_filename(pre_stem, scheme_id), landmarks_filename(masked_stem, scheme_id)))
        copies.append((distances_filename(pre_stem, scheme_id), distances_filename(masked_stem, scheme_id)))
    for src, dst in copies:
        src_path = os.path.join(scan_dir, src)
        if os.path.isfile(src_path):
            atomic_copy(src_path, os.path.join(scan_dir, dst))

    # 3. Elastic edit: back up, then clean with the carried mask.
    metrics = {}
    metadata = _load_json(json_path)
    resolution_factor = _lossy_resolution_factor(metadata)
    for stem, is_full in ((new_elastic_stem, True), (new_elastic_lossy_stem, False)):
        img_path = os.path.join(scan_dir, f"{stem}.nii.gz")
        if not os.path.isfile(img_path):
            continue
        atomic_copy(img_path, os.path.join(scan_dir, f"{stem}.nii.backup.gz"))
        img = nib.load(img_path)
        data, to_saveable = _load_stored(img)
        zero = zero_elastic if is_full else _fit_to_shape(zero_elastic, data.shape, resolution_factor)
        if zero.shape != data.shape:
            raise RuntimeError(f'elastic mask shape {zero.shape} != {stem} shape {data.shape}')
        measure_it = (is_full and reference_volume is not None and elastic_threshold is not None
                      and reference_volume.shape == data.shape)
        if measure_it:
            metrics['before'] = registration_quality_metrics(
                reference_volume, data, reference_threshold, elastic_threshold, metadata.get('voxel_size', 1.0),
                reference_side=reference_side)
        data[zero] = 0
        if measure_it:
            metrics['after'] = registration_quality_metrics(
                reference_volume, data, reference_threshold, elastic_threshold, metadata.get('voxel_size', 1.0),
                reference_side=reference_side)
        atomic_nib_save_parallel(nib.Nifti1Image(to_saveable(data), img.affine, header=img.header), img_path,
                                 threads=gzip_threads)
        if not is_full:
            _refresh_lossy_projection(img_path, data)
        del data

    # 4. Thresholds and provenance.
    metadata = _load_json(json_path)
    rename_old_threshold_edit(
        metadata,
        normalize_threshold_edit_stem(old_elastic_stem, name),
        normalize_threshold_edit_stem(new_elastic_stem, name),
    )
    if elastic_threshold is not None:
        upsert_old_threshold(metadata, new_elastic_stem, elastic_threshold)
    upsert_old_threshold(metadata, masked_stem, elig['pre_threshold'])
    record = dict(provenance)
    record.update({
        'masked_edit': masked_stem,
        'source_edit': pre_stem,
        'elastic_edit': new_elastic_stem,
        'subject_threshold': elig['pre_threshold'],
        'zeroed_voxels': int(np.count_nonzero(zero_pre)),
        'applied_at': datetime.now(timezone.utc).isoformat(),
    })
    if metrics:
        # before / after: both measured now, against the CURRENT reference edit and the
        # elastic edit's threshold, so they compare like with like.
        record['metrics_vs_reference'] = metrics
        if metrics.get('after'):
            # The visible elastic metrics become the post-cleanup ones; the registration's own
            # values are kept and come back when the masked edit is deleted
            # (meshGridTools.restore_registered_cleanup_metrics).
            metadata[METRICS_BACKUP_KEY] = {k: metadata.get(k) for k in ELASTIC_METRIC_KEYS}
            metadata.update(metrics['after'])
            metadata['elastic_metrics_source'] = 'registered_cleanup'
    source = metadata.get('elastic_from_linked')
    if isinstance(source, dict) and provenance.get('replayed_from'):
        # The main's elastic moved up one slot too: keep the child's provenance pointing at it
        # (and remember the old value for the undo).
        record['main_elastic_edit_before'] = source.get('main_elastic_edit')
        source = dict(source)
        source['main_elastic_edit'] = provenance.get('main_elastic_edit_after')
        metadata['elastic_from_linked'] = source
    metadata[SETTINGS_KEY] = record
    atomic_write_json(json_path, metadata, indent=4)
    return record


def apply_subject_cleanup(directory, elig, ref_src, seed_reference, settings, children=True, skip_flagged=False,
                          reference_volume=None, reference_side=None, gzip_threads=None):
    """
    Apply one subject (plan reused from the cache when its inputs did not change),
    then replay its masks on its linked children. Runs inside the caller's
    subject_transaction(..., linked=True), possibly on a worker thread next to other
    subjects. reference_volume / reference_side are loaded / computed once per run by the
    caller (read only here); without them they are loaded for this subject alone.
    Returns a result dict.
    """
    name = elig['name']
    signature = _plan_signature(settings, ref_src, elig)
    cached = _read_cache(directory, name, signature)
    if cached is None:
        summary, keep_fg, removed_fg = plan_subject(directory, elig, ref_src, seed_reference, settings,
                                                    with_preview=False)
    else:
        keep_fg, removed_fg, summary = cached
    if summary['status'] != 'ready':
        drop_cache(directory, name)
        reason = 'nothing to remove' if summary['status'] == 'clean' else 'nothing would be kept'
        return {'scan_name': name, 'status': 'skipped', 'reason': reason, 'flags': summary.get('flags', [])}
    if skip_flagged and summary.get('flags'):
        # One-click run: a scan whose split failed a QC check is left untouched (safe)
        # and named in the result, so the user checks it and cleans it by hand.
        drop_cache(directory, name)
        return {'scan_name': name, 'status': 'flagged', 'reason': '; '.join(summary['flags']),
                'flags': summary['flags']}

    zero_pre, carried = zero_masks(keep_fg, removed_fg, settings)
    del keep_fg, removed_fg
    carried_elastic = warp_to_elastic(carried, elig)
    zero_elastic = ~carried_elastic if settings['mode'] == 'isolate' else carried_elastic
    del carried, carried_elastic

    if reference_volume is None:
        reference_volume = nifti_voxels(nib.load(ref_src['image_path']))
    provenance = {
        'tool': 'registered_batch_cleanup',
        'mode': settings['mode'],
        'reference': ref_src['name'],
        'reference_edit': ref_src['stem'],
        'reference_threshold': ref_src['threshold'],
        'reference_blur': settings['reference_blur'],
        'reference_min_piece_percent': settings['reference_min_piece_percent'],
        'gaussian_blur': (summary.get('split') or {}).get('gaussian_blur'),
        'tolerance_percent': settings['tolerance_percent'],
        'margin_voxels': settings['margin_voxels'],
        'keep_fraction': KEEP_FRACTION,
        'split': summary.get('split'),
        'plan_metrics': summary.get('metrics'),
        'flags': summary.get('flags', []),
    }
    record = insert_cleanup_before_elastic(
        directory, elig, zero_pre, zero_elastic, provenance,
        reference_volume=reference_volume, reference_threshold=ref_src['threshold'],
        reference_side=reference_side, gzip_threads=gzip_threads,
    )
    result = {
        'scan_name': name,
        'status': 'success',
        'masked_edit': record['masked_edit'],
        'flags': record.get('flags', []),
        'metrics_vs_reference': record.get('metrics_vs_reference'),
        'linked_propagation': [],
    }

    if children:
        for child in linked_children_for(directory, name):
            c_elig = child_eligibility(directory, child, elig)
            if not c_elig['eligible']:
                result['linked_propagation'].append({'scan_name': child, 'status': 'skipped', 'reason': c_elig['reason']})
                continue
            child_provenance = dict(provenance)
            child_provenance.update({
                'replayed_from': name,
                'main_masked_edit': record['masked_edit'],
                'main_elastic_edit_after': record['elastic_edit'],
            })
            try:
                c_record = insert_cleanup_before_elastic(directory, c_elig, zero_pre, zero_elastic, child_provenance,
                                                         gzip_threads=gzip_threads)
                result['linked_propagation'].append({'scan_name': child, 'status': 'success', 'edit': c_record['masked_edit']})
            except Exception as exc:
                traceback.print_exc()
                # Re-raise: the transaction covers the whole link group, all or nothing.
                raise RuntimeError(f'linked child {child} failed: {exc}') from exc
    drop_cache(directory, name)
    return result


# ======================================================================================
# Views
# ======================================================================================

def registered_cleanup_peak_bytes(eligs):
    """Working memory of the largest runnable scan (REGISTERED_CLEANUP_BYTES_PER_VOXEL per
    voxel of its edit before the elastic, from the NIfTI header); 0 when unknown."""
    peak = 0
    for elig in eligs:
        try:
            voxels = int(np.prod([int(n) for n in nib.load(elig['pre_path']).shape[:3]]))
        except Exception:
            return 0
        peak = max(peak, voxels * REGISTERED_CLEANUP_BYTES_PER_VOXEL)
    return peak


def _cohort(directory, flag_filter, subjects=None):
    """Main scans of the cohort (no reference, no linked children), filtered."""
    reference = read_selected_reference(directory)
    names = []
    for scan_name in list_extracted_scan_names(directory, log_prefix='RegisteredCleanup'):
        if scan_name == reference:
            continue
        try:
            meta = _load_json(os.path.join(directory, 'extracted', scan_name, f"{scan_name}.json"))
        except (OSError, json.JSONDecodeError):
            continue
        linked_to = meta.get('linked_to')
        if isinstance(linked_to, str) and linked_to and linked_to != scan_name:
            continue
        names.append(scan_name)
    names.sort()
    names = apply_flag_filter(names, load_flagged_subject_names(directory), flag_filter)
    if subjects:
        wanted = set(subjects)
        names = [n for n in names if n in wanted]
    return reference, names


def cohort_warnings(directory, reference):
    """Things the cleanup leaves stale, shown before anything is applied."""
    warnings = []
    if reference == REFERENCE_ATLAS_SUBJECT:
        warnings.append('The reference is the promoted atlas, averaged from these subjects before this cleanup. '
                        'It is used as the seed as it is; rebuild it afterwards if it should match the cleaned scans.')
    if os.path.isfile(os.path.join(directory, 'atlas', 'atlas.json')):
        warnings.append('An atlas exists that was averaged from the elastic edits before this cleanup; '
                        'it is not rebuilt automatically.')
    warnings.append('Registration heatmaps on the reference keep their cached values until you press Recalculate.')
    return warnings


class RegisteredCleanupPlanView(APIView):
    """
    Registered-cohort Clean mesh, dry run (beta). Writes nothing in the subjects.

    POST /registered-cleanup-plan/
      directory, flagFilter, optional subjects (list). No split settings are needed:
      each scan searches its own blur and min piece size from the reference's saved
      Clean mesh values (settings_from_request lists the optional script overrides).
      eligibility_only: true returns the reference, defaults and who is eligible,
      without computing anything (fast; used to open the dialog).
    Response: {reference, reference_edit, settings, defaults, subjects: [...]} where each
      subject has status ready | clean | failed | skipped, reason, flags, metrics, split,
      preview (data URL), linked_children.
    """

    def post(self, request):
        data = request.data or {}
        directory = data.get('directory')
        if not directory:
            return Response({'error': 'directory is required'}, status=status.HTTP_400_BAD_REQUEST)
        flag_filter = normalize_flag_filter_value(data.get('flagFilter', 'off'), only_current_scan=False)
        reference, names = _cohort(directory, flag_filter, data.get('subjects'))
        try:
            ref_src = reference_seed_source(directory, reference)
        except ValueError as exc:
            return Response({'error': str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        settings = settings_from_request(data, ref_src['saved_settings'])
        response = {
            'reference': reference,
            'reference_edit': ref_src['stem'],
            'reference_threshold': ref_src['threshold'],
            'defaults': settings_from_request({}, ref_src['saved_settings']),
            'reference_saved_settings': ref_src['saved_settings'],
            'settings': settings,
            'warnings': cohort_warnings(directory, reference),
            'subjects': [],
        }
        eligs = []
        for scan_name in names:
            elig = subject_eligibility(directory, scan_name, reference)
            if elig['eligible']:
                shape = tuple(nib.load(elig['elastic_path']).shape[:3])
                if shape != ref_src['shape']:
                    elig = {'name': scan_name, 'eligible': False,
                            'reason': f"its elastic grid {shape} differs from the reference edit's grid {ref_src['shape']}"}
            eligs.append(elig)
        if data.get('eligibility_only'):
            for elig in eligs:
                response['subjects'].append({
                    'name': elig['name'],
                    'status': 'eligible' if elig['eligible'] else 'skipped',
                    'reason': elig.get('reason', ''),
                    'linked_children': linked_children_for(directory, elig['name']) if elig['eligible'] else [],
                })
            return Response(response, status=status.HTTP_200_OK)

        todo = [e for e in eligs if e['eligible']]
        if not todo:
            response['subjects'] = [{'name': e['name'], 'status': 'skipped', 'reason': e['reason']} for e in eligs]
            response['message'] = 'No scan can be cleaned in this mode.'
            return Response(response, status=status.HTTP_200_OK)
        _send_progress(0, todo[0]['name'], 'Preparing the reference seed...', len(todo), 0)
        seed_reference = reference_seed_volume(ref_src, settings['reference_blur'])
        done = 0
        for elig in eligs:
            if not elig['eligible']:
                response['subjects'].append({'name': elig['name'], 'status': 'skipped', 'reason': elig['reason']})
                continue
            _send_progress(done / len(todo), elig['name'],
                           f"Splitting {elig['name']} by grey level under the reference seed...", len(todo), done + 1)
            try:
                summary, _, _ = plan_subject(directory, elig, ref_src, seed_reference, settings)
                summary['linked_children'] = linked_children_for(directory, elig['name'])
                response['subjects'].append(summary)
            except Exception as exc:
                traceback.print_exc()
                response['subjects'].append({'name': elig['name'], 'status': 'failed', 'reason': str(exc)})
            done += 1
        _send_progress(1, '', 'Plan ready', len(todo), len(todo))
        return Response(response, status=status.HTTP_200_OK)


class RegisteredCleanupApplyView(APIView):
    """
    Registered-cohort Clean mesh, apply (beta).

    POST /registered-cleanup-apply/
      directory, flagFilter, optional subjects (list; default: every main scan of the
      cohort, as the one-click run in Batch cleanup mesh sends), optional skip_flagged
      (default true: scans whose split fails a QC check are left untouched and named).
      Plans each scan (or reuses a cached plan whose inputs did not change) and applies.
    Each subject (with its linked children) is one transaction.
    Optimized (2026-12-04): several scans run at once (plan_scan_workers) and the progress
    carries the resource tier for the "Optimized" capsule; results are the same as serial.
    """

    def post(self, request):
        data = request.data or {}
        directory = data.get('directory')
        subjects = data.get('subjects')
        if not directory:
            return Response({'error': 'directory is required'}, status=status.HTTP_400_BAD_REQUEST)
        if subjects is not None and (not isinstance(subjects, list) or not subjects):
            return Response({'error': 'subjects must be a non-empty list when given'}, status=status.HTTP_400_BAD_REQUEST)
        skip_flagged = data.get('skip_flagged', True) is not False
        flag_filter = 'off' if subjects else normalize_flag_filter_value(data.get('flagFilter', 'off'), only_current_scan=False)
        reference, names = _cohort(directory, flag_filter, subjects)
        try:
            ref_src = reference_seed_source(directory, reference)
        except ValueError as exc:
            return Response({'error': str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        settings = settings_from_request(data, ref_src['saved_settings'])
        total = len(names)

        # Eligibility first (cheap: metadata and file names), so the worker plan counts only
        # the scans that will run, and skipped scans are reported in cohort order.
        eligs = []
        for scan_name in names:
            elig = subject_eligibility(directory, scan_name, reference)
            if elig['eligible']:
                shape = tuple(nib.load(elig['elastic_path']).shape[:3])
                if shape != ref_src['shape']:
                    elig = {'name': scan_name, 'eligible': False,
                            'reason': f"its elastic grid {shape} differs from the reference edit's grid {ref_src['shape']}"}
            eligs.append(elig)
        runnable = [e for e in eligs if e['eligible']]

        # Optimized (2026-12-04): scans run side by side on threads, as Background Offset does
        # (plan_scan_workers: cores, REGISTERED_CLEANUP_MAX_WORKERS, free RAM), and the run
        # reports its tier for the "Optimized" progress capsule. Each scan's result is the same
        # as in a serial run: every scan reads only shared, read-only inputs (seed, reference
        # volume and metric side, computed once below) and writes only its own folder, inside
        # its own transaction. AURORA_REGISTERED_CLEANUP_WORKERS=1 restores one at a time.
        try:
            shared = int(np.prod([int(n) for n in ref_src['shape'][:3]])) * \
                REGISTERED_CLEANUP_SHARED_BYTES_PER_REFERENCE_VOXEL
        except Exception:  # noqa: BLE001 - unknown: the per-scan formula still holds
            shared = 0
        workers, resource_tier = plan_scan_workers(
            len(runnable), registered_cleanup_peak_bytes(runnable), REGISTERED_CLEANUP_MAX_WORKERS,
            'AURORA_REGISTERED_CLEANUP_WORKERS', 'scan to clean', shared_bytes=shared)
        print(f"Registered cleanup: {workers} scan(s) at a time ({resource_tier['level']}: {resource_tier['reason']})")
        gzip_threads = max(1, (os.cpu_count() or 1) // max(1, workers))
        from .preprocessingTools import _BackgroundBatchProgress  # noqa: lazy (heavy module)
        progress = _BackgroundBatchProgress(total, resource_tier)
        # One governed batch (pipeline/resourceGovernor.py): a scan only starts while the memory
        # free at that moment still allows it, the run is measured, and a scan that runs out of
        # memory beside others is rolled back by its transaction and run again alone.
        governed = resourceGovernor.batch_for('registered_cleanup', workers, resource_tier, len(runnable))

        shared = {}
        if runnable:
            # Shared, read-only inputs of every scan: loaded once instead of once per scan
            # (the reference's metric side was computed twice per scan before).
            _send_progress(0, ref_src['name'], 'Preparing the reference...', total, 0)
            try:
                shared['seed_reference'] = reference_seed_volume(ref_src, settings['reference_blur'])
                shared['reference_volume'] = nifti_voxels(nib.load(ref_src['image_path']))
                voxel_size = _float_or(_load_json(runnable[0]['json_path']).get('voxel_size'), 1.0)
                shared['reference_side'] = reference_metric_side(shared['reference_volume'], ref_src['threshold'],
                                                                 voxel_size)
            except Exception as exc:
                traceback.print_exc()
                return Response({'error': f'Could not prepare the reference {reference}: {exc}'},
                                status=status.HTTP_400_BAD_REQUEST)

        def run_one(elig):
            scan_name = elig['name']
            if not elig['eligible']:
                return {'scan_name': scan_name, 'status': 'skipped', 'reason': elig['reason']}
            progress.started(scan_name, f'Cleaning {scan_name} and its elastic edit...')
            try:
                # CRASH-SAFE PROTOCOL (see pipeline/crashSafety.py): everything written for this
                # subject and its linked children is one transaction. A crash or an exception
                # rolls back only this group; the subjects already finished stay done. New
                # derivative files go inside this block, written with the atomic_* helpers.
                with subject_transaction(directory, scan_name, 'registered_batch_cleanup', linked=True):
                    return apply_subject_cleanup(
                        directory, elig, ref_src, shared['seed_reference'], settings, skip_flagged=skip_flagged,
                        reference_volume=shared['reference_volume'], reference_side=shared['reference_side'],
                        gzip_threads=gzip_threads)
            except Exception as exc:
                if governed.retry_alone(exc):
                    progress.retried()
                    raise
                traceback.print_exc()
                return {'scan_name': scan_name, 'status': 'failed', 'reason': str(exc)}
            finally:
                if not governed.retrying():
                    progress.finished()

        with governed:
            run_governed = governed.guard(run_one)
            if workers <= 1:
                results = [run_governed(e) for e in eligs]
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                    results = list(executor.map(run_governed, eligs))  # cohort order, as a serial run
        shared.clear()
        _send_progress(1, '', 'Registered cleanup finished', total, total)
        return Response({
            'message': _apply_message(results, total),
            'results': results,
            'settings': settings,
            'warnings': cohort_warnings(directory, reference),
        }, status=status.HTTP_200_OK)


def _apply_message(results, total):
    """One readable line for the snackbar: what was cleaned and which scans need a look."""
    by_status = {}
    for r in results:
        by_status.setdefault(r['status'], []).append(r['scan_name'])

    def names(status_key, limit=6):
        items = by_status.get(status_key, [])
        shown = ', '.join(items[:limit])
        return shown + (f' and {len(items) - limit} more' if len(items) > limit else '')

    cleaned = len(by_status.get('success', []))
    parts = [f"Cleaned {cleaned} of {total} scan{'s' if total != 1 else ''} and their elastic edits"]
    if by_status.get('flagged'):
        parts.append(f"left unchanged for a check (the split looked unsure): {names('flagged')}")
    if by_status.get('failed'):
        parts.append(f"failed: {names('failed')}")
    nothing = [r for r in results if r['status'] == 'skipped' and r.get('reason') == 'nothing to remove']
    other_skipped = len(by_status.get('skipped', [])) - len(nothing)
    if nothing:
        parts.append(f"{len(nothing)} had nothing to remove")
    if other_skipped:
        parts.append(f"{other_skipped} skipped (not eligible)")
    return '. '.join(part[:1].upper() + part[1:] for part in parts) + '.'
