"""
TEMPORARY — delete this whole file when legacy elastic_ncc backfill is no longer needed.

Since 2026-12-04 it also backfills elastic_unmatched (Unmatched Percentage,
views.compute_unmatched_percentage) on registrations made before that metric existed:
same trigger (project open), same volumes, one pass computes whichever of the two is missing.

Also remove:
  - url route `backfill-elastic-ncc/` in AuroraClient/urls.py
  - Aurora/AuroraClient/ui_src/components/aurora/elasticNccBackfillTemp.js
  - its import + call/dialog wires in filePathExplorer.js
"""

from __future__ import annotations

import concurrent.futures
import glob
import json
import os
import re
import threading

import ants
import nibabel as nib
import numpy as np
from asgiref.sync import async_to_sync
from channels.layers import get_channel_layer
from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView

from .atlas_paths import resolve_atlas_dir
from .coordinateFrames import is_preserved_mesh_metadata
from .meshBasedTools import build_temporary_mesh_reference_volume
from .meshGridTools import strip_ephemeral_scan_metadata
from .registrationHeatmapTools import _latest_voxel_elastic_edit
# Crash-safe protocol (atomic writes, read-only mask loads, subject transactions): see crashSafety.py.
from .crashSafety import (
    atomic_write_json,
)


def _union_mask_ncc(fixed_volume, moving_volume, reference_threshold, moving_threshold):
    """Same formula as views.compute_union_mask_ncc (kept local so this file is deletable)."""
    union_mask = np.logical_or(
        fixed_volume > reference_threshold,
        moving_volume > moving_threshold,
    )
    if int(np.count_nonzero(union_mask)) <= 1:
        return 0.0
    fixed_vals = fixed_volume[union_mask].astype(np.float64, copy=False)
    moving_vals = moving_volume[union_mask].astype(np.float64, copy=False)
    fixed_centered = fixed_vals - fixed_vals.mean()
    moving_centered = moving_vals - moving_vals.mean()
    denom = np.linalg.norm(fixed_centered) * np.linalg.norm(moving_centered)
    if denom <= 0:
        return 0.0
    return float(np.dot(fixed_centered, moving_centered) / denom)


def _project_dir_from_scan_json_path(json_path):
    scan_dir = os.path.dirname(json_path)
    parent = os.path.dirname(scan_dir)
    if os.path.basename(parent) == "extracted":
        return os.path.dirname(parent)
    return parent


def _resolve_fixed_nifti_path(ref_dir, elastic_to):
    """Match ElasticRegistrationView fixed-volume resolution (latest edit, else base)."""
    edit_files = glob.glob(os.path.join(ref_dir, f"{elastic_to}_edit_*.nii.gz"))
    if not edit_files:
        base_path = os.path.join(ref_dir, f"{elastic_to}.nii.gz")
        return base_path if os.path.isfile(base_path) else None

    edit_numbers = []
    for path in edit_files:
        match = re.search(r"_edit_(\d+)_", path)
        if match:
            edit_numbers.append(int(match.group(1)))
    if not edit_numbers:
        base_path = os.path.join(ref_dir, f"{elastic_to}.nii.gz")
        return base_path if os.path.isfile(base_path) else None

    latest_edit = max(edit_numbers)
    matches = glob.glob(os.path.join(ref_dir, f"{elastic_to}_edit_{latest_edit}_*.nii.gz"))
    return matches[0] if matches else None


def load_registration_pair(json_path, json_data):
    """
    (fixed_volume, moving_volume, reference_threshold, moving_threshold) of a subject's
    latest voxel elastic edit on the reference grid, resolved as ElasticRegistrationView
    does (reference = its latest edit, else its base volume; preserved-mesh references
    rebuilt as a temporary volume). None when anything is missing or the grids differ.
    Shared by the NCC and Unmatched Percentage backfills (and the empirical survey of
    the Unmatched Percentage, 2026-12-04).
    """
    elastic_to = json_data.get("elastic_to")
    moving_threshold = json_data.get("threshold")
    if not elastic_to or moving_threshold is None:
        return None
    if json_data.get("is_mesh") is True and json_data.get("voxelized") is False:
        return None

    subject_dir = os.path.dirname(json_path)
    subject_name = json_data.get("name") or os.path.basename(json_path)[:-5]
    project_dir = _project_dir_from_scan_json_path(json_path)

    moving_path = _latest_voxel_elastic_edit(subject_dir, subject_name)
    if moving_path is None or not os.path.isfile(moving_path):
        return None
    # Threshold of this edit (per-edit thresholds; editThresholds.resolve_edit_threshold).
    from .editThresholds import resolve_edit_threshold
    moving_threshold = resolve_edit_threshold(
        json_data, subject_dir, subject_name, os.path.basename(moving_path), default=moving_threshold
    )

    if elastic_to == "atlas":
        ref_dir = resolve_atlas_dir(project_dir)
        ref_json_path = os.path.join(ref_dir, "atlas.json")
    else:
        ref_dir = os.path.join(project_dir, "extracted", elastic_to)
        ref_json_path = os.path.join(ref_dir, f"{elastic_to}.json")
    if not os.path.isfile(ref_json_path):
        return None

    with open(ref_json_path, "r") as jf:
        ref_metadata = json.load(jf)

    moving_on_disk = np.asanyarray(nib.load(moving_path).get_fdata())
    if is_preserved_mesh_metadata(ref_metadata):
        # Undo save-time xz swap from _moving_volume_for_mesh_reference_save.
        moving_volume = np.swapaxes(moving_on_disk, 0, 2)
        (
            fixed_volume,
            _spacing,
            _affine,
            reference_threshold,
            _mask,
        ) = build_temporary_mesh_reference_volume(project_dir, elastic_to, ref_metadata)
        fixed_volume = np.asanyarray(fixed_volume)
    else:
        moving_volume = moving_on_disk
        reference_threshold = ref_metadata.get("threshold")
        if reference_threshold is None:
            return None
        fixed_path = _resolve_fixed_nifti_path(ref_dir, elastic_to)
        if fixed_path is None or not os.path.isfile(fixed_path):
            return None
        fixed_volume = ants.image_read(fixed_path).numpy()

    if moving_volume.shape != fixed_volume.shape:
        print(
            f"[elastic metrics backfill] shape mismatch for {subject_name}: "
            f"moving {moving_volume.shape} vs fixed {fixed_volume.shape}; skipping"
        )
        return None
    return fixed_volume, moving_volume, reference_threshold, moving_threshold


def _compute_ncc_for_subject(json_path, json_data):
    """Full-res union-mask NCC equivalent to ElasticRegistrationView."""
    pair = load_registration_pair(json_path, json_data)
    if pair is None:
        return None
    fixed_volume, moving_volume, reference_threshold, moving_threshold = pair
    return _union_mask_ncc(
        fixed_volume, moving_volume, reference_threshold, moving_threshold
    )


# Working memory of one subject while it is scored: both volumes as float64 (get_fdata /
# ants), the threshold masks, the dilation and the labels; rounded up.
BACKFILL_BYTES_PER_VOXEL = 20   # measured 18.1-18.3 (bench 2026-12-08)

# Elastic quality keys this backfill fills in when missing.
BACKFILLED_METRIC_KEYS = ("elastic_ncc", "elastic_unmatched")


def _needs_backfill(json_data, subject_dir, subject_name):
    if not json_data.get("elastic_to"):
        return False
    if all(json_data.get(key) is not None for key in BACKFILLED_METRIC_KEYS):
        return False
    if json_data.get("is_mesh") is True and json_data.get("voxelized") is False:
        return False
    if json_data.get("threshold") is None:
        return False
    return _latest_voxel_elastic_edit(subject_dir, subject_name) is not None


def _list_candidates(directory):
    extracted_dir = os.path.join(directory, "extracted")
    if not os.path.isdir(extracted_dir):
        return []

    candidates = []
    for scan_name in sorted(os.listdir(extracted_dir)):
        subject_dir = os.path.join(extracted_dir, scan_name)
        if not os.path.isdir(subject_dir):
            continue
        json_path = os.path.join(subject_dir, f"{scan_name}.json")
        if not os.path.isfile(json_path):
            continue
        try:
            with open(json_path, "r") as jf:
                metadata = json.load(jf)
        except (OSError, json.JSONDecodeError):
            continue
        strip_ephemeral_scan_metadata(metadata)
        if _needs_backfill(metadata, subject_dir, scan_name):
            candidates.append((json_path, scan_name, metadata))
    return candidates


class BackfillElasticNccView(APIView):
    """TEMPORARY: project-wide elastic_ncc backfill (check_only or compute)."""

    # CRASH-SAFE PROTOCOL (see pipeline/crashSafety.py): every file this writes goes through
    # an atomic_* helper, so a crash never leaves a half-written file. Subject data written
    # here is covered by the transaction that the calling view or batch loop opens. Adding a
    # new derivative file? Use an atomic_* helper and keep it inside that transaction.
    def post(self, request, *args, **kwargs):
        directory = request.data.get("directory")
        check_only = bool(request.data.get("check_only", False))
        if not directory or not isinstance(directory, str):
            return Response({"error": "directory is required"}, status=status.HTTP_400_BAD_REQUEST)

        directory = os.path.abspath(os.path.expanduser(directory))
        if not os.path.isdir(directory):
            return Response(
                {"error": f"Directory not found: {directory}"},
                status=status.HTTP_404_NOT_FOUND,
            )

        candidates = _list_candidates(directory)
        pending_names = [name for _, name, _ in candidates]
        if check_only:
            return Response(
                {"pending_count": len(pending_names), "pending": pending_names},
                status=status.HTTP_200_OK,
            )

        total = len(candidates)
        if total == 0:
            return Response(
                {"updated": [], "failed": [], "count": 0, "pending_count": 0},
                status=status.HTTP_200_OK,
            )

        channel_layer = get_channel_layer()
        # Optimized (2026-12-04): subjects are independent, so several are scored at once
        # (parallelVolumeOps.plan_scan_workers: cores, at most 4, free RAM; each holds the
        # two float64 volumes and the metric's masks, ~BACKFILL_BYTES_PER_VOXEL per voxel).
        # Results are the same as one at a time. AURORA_METRICS_BACKFILL_WORKERS forces N.
        from .parallelVolumeOps import plan_scan_workers
        peak = 0
        for json_path, _name, metadata in candidates:
            moving_path = _latest_voxel_elastic_edit(os.path.dirname(json_path), _name)
            try:
                peak = max(peak, int(np.prod(nib.load(moving_path).shape[:3])) * BACKFILL_BYTES_PER_VOXEL)
            except Exception:
                peak = 0
                break
        workers, tier = plan_scan_workers(total, peak, 4, "AURORA_METRICS_BACKFILL_WORKERS", "scan to score")
        print(f"[elastic metrics backfill] {workers} scan(s) at a time ({tier['level']}: {tier['reason']})")
        lock = threading.Lock()
        counter = {"started": 0}

        def run_one(item):
            json_path, scan_name, metadata = item
            with lock:
                counter["started"] += 1
                current = counter["started"]
            if channel_layer is not None:
                async_to_sync(channel_layer.group_send)(
                    "progress_group",
                    {
                        "type": "send_progress",
                        "progress": (current - 1) / total,
                        "scan_name": scan_name,
                        "custom_message": (
                            f"Updating registration quality scores for {scan_name} "
                            f"({current}/{total})..."
                        ),
                        "total": total,
                        "current": current,
                        "resource_tier": tier,
                    },
                )
            try:
                pair = load_registration_pair(json_path, metadata)
                if pair is None:
                    return None, {"name": scan_name, "error": "could not load the registration volumes"}
                fixed_volume, moving_volume, reference_threshold, moving_threshold = pair
                values = {}
                if metadata.get("elastic_ncc") is None:
                    values["elastic_ncc"] = float(_union_mask_ncc(
                        fixed_volume, moving_volume, reference_threshold, moving_threshold))
                if metadata.get("elastic_unmatched") is None:
                    from .views import compute_unmatched_percentage  # noqa: lazy (heavy module)
                    values["elastic_unmatched"] = float(compute_unmatched_percentage(
                        fixed_volume, moving_volume, reference_threshold, moving_threshold))
                del pair, fixed_volume, moving_volume
                metadata.update(values)
                strip_ephemeral_scan_metadata(metadata)
                atomic_write_json(json_path, metadata, indent=4)
                print(f"[elastic metrics backfill] {scan_name}: {values}")
                return {"name": scan_name, **values}, None
            except Exception as exc:
                if governed.retry_alone(exc):   # out of memory beside others: run again alone
                    raise
                print(f"[elastic metrics backfill] failed for {scan_name}: {exc}")
                return None, {"name": scan_name, "error": str(exc)}

        # One governed batch (pipeline/resourceGovernor.py): a scan only starts while the
        # memory free at that moment still allows it, and the run is measured.
        from . import resourceGovernor
        with resourceGovernor.batch_for('metrics_backfill', workers, tier, total) as governed:
            run_governed = governed.guard(run_one)
            if workers <= 1:
                outcomes = [run_governed(item) for item in candidates]
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                    outcomes = list(executor.map(run_governed, candidates))
        updated = [ok for ok, _err in outcomes if ok]
        failed = [err for _ok, err in outcomes if err]

        if channel_layer is not None:
            async_to_sync(channel_layer.group_send)(
                "progress_group",
                {
                    "type": "send_progress",
                    "progress": 1,
                    "scan_name": "all",
                    "custom_message": (
                        f"Updated quality scores for {len(updated)} registration"
                        f"{'' if len(updated) == 1 else 's'}."
                    ),
                    "total": total,
                    "current": total,
                },
            )

        return Response(
            {
                "updated": updated,
                "failed": failed,
                "count": len(updated),
                "pending_count": total,
            },
            status=status.HTTP_200_OK,
        )
