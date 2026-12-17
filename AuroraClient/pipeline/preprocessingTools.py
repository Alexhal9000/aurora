from django.shortcuts import render
from rest_framework import viewsets
from rest_framework.views import APIView
from rest_framework.response import Response
from django.http import FileResponse
from rest_framework.parsers import MultiPartParser, FormParser
import json
import os
from rest_framework import status
import shutil
import glob
from urllib.parse import unquote
import re
import numpy as np
import nibabel as nib
import imageio
import aim2numpy
from scipy.ndimage import gaussian_filter, zoom
from PIL import Image
import concurrent.futures
import io
import time
from channels.layers import get_channel_layer
from asgiref.sync import async_to_sync
import trimesh
import base64
import tempfile
import skimage.measure as measure
import skimage.transform as transform
import pygltflib
from scipy import ndimage
from scipy import signal
import sys
import psutil
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
from scipy import spatial
import matplotlib.pyplot as plt
from skimage.filters import threshold_otsu, butterworth, median, threshold_li
import skimage.morphology
from scipy.signal import convolve
from .referenceCalibratedThreshold import (  # Align Thresholds: Calibrated to Reference (edge position), offset-aware Li / Otsu
    reference_calibration, calibrated_threshold, offset_shift_from_metadata, scan_profile,
    li_above_background_peaks, li_on_all, otsu_above_background_peaks, otsu_on_all,
)  # Align Thresholds "Calibrated to Reference" (air + soft-tissue anchors)
from .niftiVoxels import nifti_voxels  # stored-dtype voxel loads without get_fdata()'s float64 copy (same values)
from .landmarkSchemes import copy_landmark_files_all_schemes  # Landmark schemes: every edit carries every scheme forward
from .percentileNormalization import percentiles_like_numpy, percentile_normalize_voxels  # exact, threaded (tests: test_percentile_normalization)
from . import resourceGovernor  # how many scans run at once, re-checked while a batch runs (2.0.3)
from .parallelVolumeOps import gaussian_filter as parallel_gaussian_filter  # same array as scipy's gaussian_filter, threaded slabs (tests: test_parallel_gaussian)
from .parallelGzip import atomic_nib_save_parallel  # same voxels/header as nib.save, gzip on several cores
from .lowMemoryVolumeOps import first_true_indices, homogenize_unsigned_background, label_sizes  # identical lower-memory volume steps (tests: test_low_memory_volume_ops)
from .cleanMeshNecks import (  # Clean mesh neck splitting + manual blob removal (beta)
    MAX_NECK_AREA, depth_map, island_hierarchy, build_basin_hierarchy, build_grey_hierarchy,
    hierarchy_signature, removed_basins,
)


def _neck_split_mode(value):
    """'grey' (split where a rising threshold separates objects) or 'area' (thin bridges)."""
    return 'grey' if str(value or '').lower() == 'grey' else 'area'
from .ALPACA import ALPACA
from .batch_flag_filter import load_flagged_subject_names, apply_flag_filter, normalize_flag_filter_value
from .linkedScans import filter_out_linked_children, get_same_shape_siblings, full_res_nifti_path, has_link_partners
from .linkedScans import linked_replay_view, check_linked_edit_in_sync, new_linked_op, record_linked_edit_op, resolve_edit_stem, latest_edit_stem_any, linked_op_for_edit
# Crash-safe protocol (atomic writes, read-only mask loads, subject transactions): see crashSafety.py.
from .crashSafety import (
    crash_safe_view,
    request_subjects,
    subject_transaction,
    tracked_remove,
    atomic_nib_save,
    atomic_write_json,
    atomic_copy,
    load_nifti_readonly,
)
from skimage import exposure
# Set the number of threads for ITK to utilize
os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(psutil.cpu_count(logical=True))
import ants
from scipy.interpolate import RegularGridInterpolator
import open3d as o3d
import fast_simplification
import gc  # Add garbage collection
from pydicom import dcmread
from scipy.stats import entropy
from skimage.restoration import (
    denoise_nl_means, denoise_tv_chambolle, denoise_tv_bregman,
    denoise_wavelet, estimate_sigma
)
from skimage.exposure import match_histograms 
import multiprocessing
from multiprocessing import shared_memory
import math
import threading
from multiprocessing import Manager
from .meshGridTools import patch_subject_json, append_mesh_cleanup_history
from .registrationTools import RegistrationTools
from .coordinateFrames import (
    is_preserved_mesh_metadata,
    load_extracted_scan_metadata,
    list_extracted_scan_names,
    partition_voxel_and_preserved_mesh_scans,
    voxel_only_all_meshes_message,
    voxel_only_no_eligible_targets_message,
)
from .meshBasedTools import ApplyMeshCleanupView
from .stepProgress import StepProgress
from .backgroundOffsetEstimation import (
    estimate_background_peak,
    normalize_region as normalize_background_region,
)

# Summary of classes:
# CleanupMeshView: Used to clean up the mesh by removing small disconnected components and trying to separate connected objects
# HomogenizeBackgroundView: Used to homogenize the background of all scans to a single value
# ApplyThresholdView: Applies threshold-based processing to scans using different methods (same-threshold, Otsu's method, histogram matching, percentile matching)
# RemoveBackgroundView: Removes background from scans by setting all values below the threshold to the minimum value
# MatchHistogramView: Matches histogram/intensity distributions between scans using various methods (full histogram matching, peak alignment, tissue-aware normalization, percentile normalization)
# BatchCleanupMeshView: Applies mesh cleanup to multiple scans in batch mode with progress tracking
# N4BiasCorrectionView: N4 bias field correction (ANTs n4_bias_field_correction) for intensity inhomogeneity
# SaveBackgroundValuesView: Saves background correction values and applies background homogenization to individual scans
# SaveThresholdValuesView: Saves threshold values to scan metadata files


def cleanup_memory():
    """Free memory between the steps of a batch tool and log the system's memory use.

    Garbage collection plus glibc malloc_trim (see _release_scan_memory). Until 2026-12-11
    this also ran os.sync(), tried to drop the system's file cache and slept 3 s on every
    call, i.e. several idle seconds per scan in every batch tool that calls it (remove
    background, histogram matching, batch clean mesh, edge detection, ...). None of that
    frees memory for the next step: arrays are released as soon as nothing refers to them,
    the file cache is given up by the system on demand (dropping it only makes the next
    scan's read slower), and the atomic_* writers fsync the files they write. Results are
    not affected; only the wait is gone.
    """
    # --- memory cleanup ---
    # Log memory usage before cleanup
    total_memory_before = psutil.virtual_memory().used
    print(f"Total memory usage before cleanup: {total_memory_before / (1024 ** 3):.2f} GB")

    # Collect garbage and hand freed heap back to the OS
    _release_scan_memory()

    # Total memory usage after cleanup
    total_memory_after = psutil.virtual_memory().used
    print(f"Total memory usage after cleanup: {total_memory_after / (1024 ** 3):.2f} GB")
    # --- end of memory cleanup ---


def has_elastic_registration(scan_name, directory):
    """
    Check if a scan has completed elastic registration (latest edit is elastic).
    
    Args:
        scan_name (str): Name of the scan to check
        directory (str): Root project directory containing 'extracted' folder
    
    Returns:
        bool: True if scan has elastic registration as latest edit, False otherwise
    """
    try:

        # Load .json metadata to check if the scan is marked as the reference scan, if so, check if there are any elastic edits on any of the subjects on the project, if yes, this means that the reference scan has been used in elastic registration and thus must be locked in by returning True.
        json_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}.json")
        with open(json_path, 'r') as jf:
            metadata = json.load(jf)
            if metadata.get('reference', False):
                # Check if there are any elastic_to in the json metadata on any of the subjects on the project matching the scan_name
                for subject in list_extracted_scan_names(directory):
                    json_path = os.path.join(directory, "extracted", subject, f"{subject}.json")
                    with open(json_path, 'r') as jf:
                        metadata = json.load(jf)
                        if metadata.get('elastic_to', "none") == scan_name:
                            return True
                

        # Check if the scan is in the atlas (special case)
        if scan_name == "atlas":
            # Assume atlas as always elastic
            return True
        else:
            scan_path = os.path.join(directory, "extracted", scan_name)
            edit_pattern = os.path.join(scan_path, f"{scan_name}_edit_*_*.nii.gz")
        
        # Return False if scan directory doesn't exist
        if not os.path.isdir(scan_path):
            return False
        
        # Get all edit files
        edit_files = glob.glob(edit_pattern)
        
        # If no edit files exist, there's no elastic registration
        if not edit_files:
            return False
        
        # Extract edit numbers from all files
        edit_numbers = []
        for file in edit_files:
            try:
                num_str = file.split('_edit_')[1].split('_')[0]
                edit_numbers.append(int(num_str))
            except (IndexError, ValueError):
                continue
        
        # If no valid edit numbers found, no elastic registration
        if not edit_numbers:
            return False
        
        # Get the latest edit number
        latest_edit_num = max(edit_numbers)
        
        # Check if the latest edit is elastic
        latest_edit_pattern = os.path.join(scan_path, f"{scan_name}_edit_{latest_edit_num}_*elastic.nii.gz")
        
        # Return True only if elastic file exists for latest edit
        return len(glob.glob(latest_edit_pattern)) > 0
        
    except Exception as e:
        print(f"Error checking elastic registration for {scan_name}: {e}")
        return False


def has_bias_correction_output(directory, scan_name):
    """
    True if subject already has a bias-corrected volume saved (current n4corrected filenames
    or legacy n3corrected filenames from older builds).
    """
    base = os.path.join(directory, "extracted", scan_name)
    if glob.glob(os.path.join(base, f"{scan_name}_edit_*_n4corrected.nii.gz")):
        return True
    if glob.glob(os.path.join(base, f"{scan_name}_edit_*_n3corrected.nii.gz")):
        return True
    return False


def label_threshold_islands(nifti_data, threshold, gaussian_blur):
    """
    Island labelling used by Clean mesh (CleanupMeshView.clean_mesh) and its preview
    (CleanupMeshPreviewView). Kept in one place so the preview colours exactly the
    islands that Clean mesh would count and remove.

    Steps (unchanged from the original inline code in clean_mesh):
      1. Gaussian blur with sigma=gaussian_blur (skipped when None or 0). Note that
         gaussian_filter keeps the input dtype (a uint8 scan is blurred into uint8).
      2. islands = blurred > threshold (boolean, no .astype(bool) copy).
      3. ndimage.label with its default 6-connectivity (face neighbours only).
      4. Voxel count per label with the chunked bincount (lowMemoryVolumeOps.label_sizes:
         same counts without an int64 copy of the label volume).

    Returns (nifti_data_gaussian, islands, labeled_islands, sizes) where
    sizes[k] is the voxel count of label k + 1 (the background bin is dropped).
    """
    # Apply Gaussian smoothing to the nifti data
    nifti_data_gaussian = nifti_data if gaussian_blur is None or gaussian_blur == 0 else gaussian_filter(nifti_data, sigma=gaussian_blur)

    # To identify small disconnected components, use threshold to identify the islands
    # (the comparison is already boolean; the former .astype(bool) only made a second copy)
    islands = nifti_data_gaussian > threshold

    # Label connected components
    labeled_islands, num_features = ndimage.label(islands)

    # Find the sizes of each component (chunked bincount: same counts without an int64
    # copy of the whole label volume, see lowMemoryVolumeOps.label_sizes)
    sizes = label_sizes(labeled_islands, num_features)

    # Exclude the background (size of 0)
    sizes = sizes[1:]  # Skip the first element which corresponds to the background
    return nifti_data_gaussian, islands, labeled_islands, sizes


def _clamp_island_volume_percent(value, default=1.0):
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = default
    return max(0.01, min(30.0, v))  # 0.01 % minimum and precision, as the Clean mesh slider


def build_mesh_cleanup_settings(
    *,
    use_island_volume_threshold=False,
    min_island_volume_percent=None,
    gaussian_blur=None,
    geometry='voxel',
    cleanup_performed=None,
    reason=None,
    source_edit=None,
    components_found=None,
    neck_area_voxels=None,
    neck_min_piece_percent=None,
    voxel_size=None,
    manual_pieces=None,
    split_mode=None,
    split_level=None,
    threshold=None,
):
    """
    Compact forensic provenance for mesh/island cleanup on subject JSON.

    Beta (cleanMeshNecks.py): neck_area_voxels > 0 records thin-connection splitting, the
    cross-section (voxel faces) below which a bridge was cut (in mm^2 too when voxel_size
    is known), with neck_min_piece_percent, the smallest object (% of the foreground) a
    cut could separate; manual_pieces records a manual selection (number of clicked pieces), in
    which case the automatic keep rule was not used. split_mode 'grey' with split_level
    above the threshold records grey-level splitting instead: objects were separated
    where a threshold raised to split_level separates them (neck_split_level, and
    neck_split_above_threshold = split_level - threshold), with the same min piece size.

    geometry: ``voxel`` (NIfTI island cleanup) or ``mesh`` (preserved PLY faces).

    When cleanup finds nothing to remove, still write this block with
    ``cleanup_performed=False`` so scientific reports can distinguish
    "cleanup omitted from the workflow" from "cleanup attempted, already clean".
    """
    use_threshold = bool(use_island_volume_threshold)
    if geometry == 'mesh':
        mode = 'face_percent_threshold' if use_threshold else 'largest_component'
    else:
        mode = 'island_volume_threshold' if use_threshold else 'largest_component'
    settings = {
        'mode': mode,
        'geometry': geometry,
        'use_island_volume_threshold': use_threshold,
        'min_island_volume_percent': (
            float(min_island_volume_percent) if use_threshold and min_island_volume_percent is not None else None
        ),
    }
    if geometry == 'voxel':
        try:
            gb = float(gaussian_blur) if gaussian_blur is not None else 0.0
        except (TypeError, ValueError):
            gb = 0.0
        settings['gaussian_blur'] = gb if gb else 0.0
    if cleanup_performed is not None:
        settings['cleanup_performed'] = bool(cleanup_performed)
    if reason:
        settings['reason'] = str(reason)
    if source_edit:
        settings['source_edit'] = os.path.basename(str(source_edit))
    if components_found is not None:
        try:
            settings['components_found'] = int(components_found)
        except (TypeError, ValueError):
            pass
    try:
        neck_area = float(neck_area_voxels or 0)
    except (TypeError, ValueError):
        neck_area = 0.0
    if geometry == 'voxel' and neck_area > 0:
        settings['neck_area_voxels'] = round(neck_area, 3)
        try:
            vs = float(voxel_size)
            if vs > 0:
                # One voxel face is vs * vs mm^2.
                settings['neck_area_mm2'] = float(f"{neck_area * vs * vs:.6g}")
        except (TypeError, ValueError):
            pass
        try:
            settings['neck_min_piece_percent'] = round(max(0.0, float(neck_min_piece_percent or 0)), 4)
        except (TypeError, ValueError):
            settings['neck_min_piece_percent'] = 0.0
    try:
        grey_level = float(split_level) if split_level is not None else None
        grey_above = grey_level - float(threshold) if grey_level is not None and threshold is not None else None
    except (TypeError, ValueError):
        grey_level = grey_above = None
    if (geometry == 'voxel' and _neck_split_mode(split_mode) == 'grey'
            and grey_level is not None and grey_above is not None and grey_above > 0):
        settings['neck_split_mode'] = 'grey'
        settings['neck_split_level'] = float(f"{grey_level:.6g}")
        settings['neck_split_above_threshold'] = float(f"{grey_above:.6g}")
        try:
            settings['neck_min_piece_percent'] = round(max(0.0, float(neck_min_piece_percent or 0)), 4)
        except (TypeError, ValueError):
            settings['neck_min_piece_percent'] = 0.0
    if geometry == 'voxel' and manual_pieces is not None:
        # Manual selection replaces the automatic keep rule, so no % threshold applies.
        settings['mode'] = 'manual_selection'
        settings['use_island_volume_threshold'] = False
        settings['min_island_volume_percent'] = None
        settings['manual_pieces'] = int(manual_pieces)
    return settings


def write_subject_json_settings(json_path, key, value, metadata=None):
    """Merge a settings object onto subject JSON and write it back. Returns updated dict."""
    # Reload-and-patch so a stale in-memory metadata dict cannot clobber
    # lossy_compression rows appended by save_as_lossy_nifti.
    return patch_subject_json(json_path, {key: value}, metadata=metadata)


N4_BIAS_DEFAULTS = {
    'shrink_factor': 4,
    'convergence_iters': 50,
    'convergence_tol_exp': 7,
    'spline_param': 200,
}


def build_n4_bias_settings(params=None):
    settings = dict(N4_BIAS_DEFAULTS)
    if isinstance(params, dict):
        for key, value in params.items():
            if value is not None:
                settings[key] = value
    return settings


DENOISE_PARAMETER_DEFAULTS = {
    'Gaussian': {'sigma': 1.0, 'truncate': 4.0},
    'Median': {},
    'NonLocalMeans': {
        'patch_size': 7,
        'patch_distance': 11,
        'h': 0.01,
        'fast_mode': True,
        'mode': '2.5D',
    },
    'TotalVariationChambolle': {'weight': 0.1, 'eps': 0.0002, 'max_num_iter': 200},
    'TotalVariationBregman': {'weight': 5.0, 'eps': 0.001, 'max_num_iter': 100},
    'Wavelet': {
        'wavelet': 'db1',
        'level': 1,
        'sigma': 0.1,
        'mode': 'soft',
        'method': 'BayesShrink',
    },
    'Butterworth': {
        'cutoff': 0.005,
        'order': 2,
        'high_pass': False,
        'squared_butterworth': True,
    },
}


def build_denoise_settings(algorithm, parameters=None):
    defaults = dict(DENOISE_PARAMETER_DEFAULTS.get(algorithm, {}))
    if isinstance(parameters, dict):
        for key, value in parameters.items():
            if value is not None:
                defaults[key] = value
    return {
        'algorithm': algorithm,
        'parameters': defaults,
    }


CLAHE_RESTORE_DEFAULTS = {
    'kernel_size': 0,
    'clip_limit': 0.01,
    'nbins': 256,
}


def build_restore_settings(algorithm, parameters=None, prefer_mask=False, mask_label=1):
    defaults = dict(CLAHE_RESTORE_DEFAULTS) if algorithm == 'CLAHE' else {}
    if isinstance(parameters, dict):
        for key, value in parameters.items():
            if value is not None:
                defaults[key] = value
    return {
        'algorithm': algorithm,
        'parameters': defaults,
        'prefer_mask': bool(prefer_mask),
        'mask_label': int(mask_label) if prefer_mask else None,
    }


class CleanupMeshView(APIView):
    def _get_background_value_for_cleanup(self, data, current_threshold):
        """
        Calculate background value as the mode of values strictly below the threshold.
        Uses the same robust approach as HomogenizeBackgroundView._get_background_value.
        Returns: background value as int
        """
        # Subsample for speed
        vals = data[::2, ::2, ::2]
        thr = float(current_threshold)

        # uint8: discrete mode between 2 and threshold
        if np.issubdtype(vals.dtype, np.integer) and vals.dtype == np.uint8:
            low = 2
            thri = int(np.clip(thr, 0, 255))
            if thri <= low:
                return 0
            mask = (vals >= low) & (vals <= thri)
            if not np.any(mask):
                return 0
            sel = vals[mask].astype(np.int16, copy=False)
            hist = np.bincount(sel, minlength=256)
            hist[:low] = 0
            if thri + 1 < hist.size:
                hist[thri + 1:] = 0
            return int(np.argmax(hist))

        # uint16: mode bin between 1000 and threshold with 500-step bins
        if np.issubdtype(vals.dtype, np.integer) and vals.dtype == np.uint16:
            low = 1000
            thri = int(np.clip(thr, 0, np.iinfo(np.uint16).max))
            if thri <= low:
                mask = (vals > 0) & (vals < thri)
                return int(round(float(np.mean(vals[mask])))) if np.any(mask) else 0

            edges = np.arange(low, thri + 500, 500, dtype=np.int64)
            if edges.size < 2:
                edges = np.array([low, thri], dtype=np.int64)

            hist, _ = np.histogram(vals, bins=edges)
            if hist.size == 0 or hist.max() == 0:
                mask = (vals > 0) & (vals < thri)
                return int(round(float(np.mean(vals[mask])))) if np.any(mask) else 0

            k = int(np.argmax(hist))
            lo, hi = int(edges[k]), int(edges[min(k + 1, edges.size - 1)])
            in_bin = vals[(vals >= lo) & (vals < hi)]
            if in_bin.size == 0:
                return lo
            return int(round(float(np.mean(in_bin))))

        # Fallback for other dtypes: mode in (0, threshold)
        mask = (vals > 0) & (vals < thr)
        return int(round(float(np.mean(vals[mask])))) if np.any(mask) else 0

    def clean_mesh(
        self,
        nifti_data,
        threshold,
        original_dtype,
        gaussian_blur,
        use_island_volume_threshold=False,
        min_island_volume_percent=1.0,
        neck_area=0,
        manual_basins=None,
        expected_signature=None,
        with_necks=False,
        neck_min_piece_percent=0.0,
        split_mode='area',
        split_level=None,
    ):
        """
        Clean up the mesh by removing small disconnected components.

        Beta (cleanMeshNecks.py): neck_area > 0 first cuts islands where every bridge
        between two thicker parts (a narrowing) has a cross-section below neck_area voxel
        faces; only objects of at least neck_min_piece_percent of the foreground are cut
        apart (smaller fragments stay glued on); manual_basins (list of basin ids clicked
        in the preview) removes exactly the pieces containing them instead of the keep rule. expected_signature (from the preview) must match
        the recomputed hierarchy when manual_basins is given, else ValueError.
        With neck_area 0 and no manual_basins the original code path runs unchanged.
        split_mode 'grey' replaces the area by split_level, a grey value: objects are
        separated where a threshold raised to that level separates them
        (build_grey_hierarchy); split_level <= threshold is off, like area 0.

        Returns: (cleaned_data, cleanup_performed, removal_mask, outcome)
        where removal_mask is boolean/uint8 True where voxels were set to background
        (or None if no cleanup), and outcome describes components found / skip reason.
        """
        # Calculate the background value as the mode of values below the threshold
        background_value = np.array(self._get_background_value_for_cleanup(nifti_data, threshold), dtype=original_dtype)
        print("background_value: ", background_value)

        # Blur, threshold and label the islands (shared with the Clean mesh preview,
        # CleanupMeshPreviewView, so the preview always sees the same islands and sizes).
        # sizes[k] is the voxel count of label k + 1 (background already excluded).
        nifti_data_gaussian, islands, labeled_islands, sizes = label_threshold_islands(
            nifti_data, threshold, gaussian_blur
        )
        
        cleanup_performed = False
        grey_mode = _neck_split_mode(split_mode) == 'grey'
        if grey_mode:
            # The cut value is the split level; at or below the threshold nothing splits.
            try:
                cut = float(split_level) if split_level is not None else float(threshold)
            except (TypeError, ValueError):
                cut = float(threshold)
            splitting = cut > float(threshold)
        else:
            cut = max(0.0, min(float(neck_area or 0), float(MAX_NECK_AREA)))
            splitting = cut > 0
        use_neck_pieces = splitting or manual_basins is not None
        sample_inds = np.array([], dtype=np.intp).reshape(0, 3)  # empty, for debug use when cleanup_performed
        islands_mask = None
        n_to_remove = 0
        cleaned_data = nifti_data.astype(original_dtype)
        removal_mask = None  # Will be set to boolean mask of removed voxels if cleanup occurs
        reason = 'no_disconnected_components'
        components_found = int(sizes.size)

        if use_neck_pieces and sizes.size > 0:
            # Pieces instead of islands (cleanMeshNecks.py). labeled_islands becomes the
            # basin label volume; the same functions build the preview, so Apply matches it.
            # with_necks: the preview the user clicked in had neck basins, so rebuild the
            # same hierarchy even when nothing is split (area 0 / level at threshold).
            if grey_mode and (splitting or with_necks):
                hier = build_grey_hierarchy(labeled_islands, sizes, nifti_data_gaussian, threshold)
            elif splitting or with_necks:
                hier = build_basin_hierarchy(labeled_islands, sizes, depth_map(islands))
            else:
                hier = island_hierarchy(sizes)
            if manual_basins is not None and expected_signature and expected_signature != hierarchy_signature(hier):
                raise ValueError(
                    'The clicked blobs no longer match this scan (settings or scan changed). '
                    'Reopen the Clean mesh panel and select them again.'
                )
            removed, piece_count = removed_basins(
                hier, cut, use_island_volume_threshold, min_island_volume_percent,
                manual_basins=manual_basins, min_piece_percent=neck_min_piece_percent,
            )
            components_found = piece_count
            islands_mask = removed[labeled_islands]
            n_to_remove = int(islands_mask.sum())
            print(
                f"[clean_mesh] neck pieces: {'grey level' if grey_mode else 'area'} {cut:g}"
                f"{'' if grey_mode else ' faces'}, min piece {neck_min_piece_percent:g}%, "
                f"{hier['basin_count']} basins, "
                f"{piece_count} pieces, manual={manual_basins is not None}, removing {n_to_remove} voxels"
            )
            if n_to_remove > 0:
                cleanup_performed = True
                reason = 'components_removed'
                nifti_data[islands_mask] = background_value
                cleaned_data = nifti_data
                removal_mask = islands_mask.copy()
            else:
                reason = 'all_components_kept' if piece_count > 1 else 'no_disconnected_components'
                islands_mask = None
        elif sizes.size == 0:
            print("No islands found.")
            cleaned_data = np.zeros_like(nifti_data, dtype=original_dtype)  # No islands, return empty data
            reason = 'no_foreground'
            components_found = 0
        elif sizes.size == 1:
            print("Only one connected component found - no cleanup needed.")
            cleaned_data = nifti_data.astype(original_dtype)
            reason = 'no_disconnected_components'
        else:
            print(f"Found {sizes.size} connected components.")
            if use_island_volume_threshold:
                total_foreground = int(islands.sum())
                min_voxels = max(1, int(total_foreground * min_island_volume_percent / 100.0))
                keep_labels = {label for label, size in enumerate(sizes, start=1) if size >= min_voxels}
                if not keep_labels:
                    keep_labels = {int(sizes.argmax()) + 1}
                all_labels = set(range(1, len(sizes) + 1))
                remove_labels = all_labels - keep_labels
                if not remove_labels:
                    print("All connected components above volume threshold - no cleanup needed.")
                    reason = 'all_components_kept'
                else:
                    print(
                        f"Volume threshold mode: keeping {len(keep_labels)} island(s), "
                        f"removing {len(remove_labels)} (min {min_voxels} voxels, {min_island_volume_percent}%)."
                    )
                    islands_mask = np.isin(labeled_islands, list(remove_labels))
                    cleanup_performed = True
                    reason = 'components_removed'
            else:
                print("Largest-island mode - cleanup needed.")
                cleanup_performed = True
                reason = 'components_removed'
                largest_island = sizes.argmax() + 1  # +1 to account for background
                print("Largest island label: ", largest_island)
                # Every voxel of every island except the largest one. Same mask as the former
                # np.where(labels != largest & labels > 0, labels, 0) > 0 (labels > 0 is exactly
                # `islands`), without its full int32 temporary (4 bytes per voxel).
                islands_mask = islands & (labeled_islands != largest_island)

            if cleanup_performed and islands_mask is not None:
                n_to_remove = int(islands_mask.sum())
                print(f"[clean_mesh] islands_mask.sum() = {n_to_remove} (voxels to set to background)")
                # Only the first three are printed; np.argwhere of the whole mask cost 24 bytes
                # per removed voxel. Same three voxels (C order), see lowMemoryVolumeOps.first_true_indices.
                sample_inds = first_true_indices(islands_mask, 3)
                if len(sample_inds) > 0:
                    for idx in sample_inds[:3]:
                        i, j, k = tuple(idx)
                        print(f"[clean_mesh] before: nifti_data[{i},{j},{k}] = {nifti_data[i, j, k]}")

                print(f"[DEBUG] BEFORE clear: above_threshold_total = {int((nifti_data > threshold).sum())}")
                print(f"[DEBUG] BEFORE clear: mask & above_threshold = {int((islands_mask & (nifti_data > threshold)).sum())}")

                nifti_data[islands_mask] = background_value

                print(f"[DEBUG] AFTER clear:  above_threshold_total = {int((nifti_data > threshold).sum())}")

                if len(sample_inds) > 0:
                    for idx in sample_inds[:3]:
                        i, j, k = tuple(idx)
                        print(f"[clean_mesh] after:  nifti_data[{i},{j},{k}] = {nifti_data[i, j, k]} (expect {background_value})")
                print(f"[clean_mesh] nifti_data.flags.writeable = {nifti_data.flags.writeable}")

                cleaned_data = nifti_data
                # Initialize removal_mask from islands_mask
                removal_mask = islands_mask.copy()

        #  If gaussian blur is not none, then we need to find the noise and remove it too (the noise is cleaned_data > threshold that doesn't show up in nifti_data_gaussian > threshold, while ignoring the largest island dilated 1 voxel)
        if gaussian_blur is not None and gaussian_blur != 0 and cleanup_performed:
            noise_mask = (cleaned_data > threshold) & (nifti_data_gaussian <= threshold) & (islands_mask == False)
            cleaned_data[noise_mask] = background_value
            # Add noise_mask to removal_mask
            if removal_mask is not None:
                removal_mask = removal_mask | noise_mask
            else:
                removal_mask = noise_mask.copy()

        if cleanup_performed:
            above_in_mask = int(((islands_mask) & (nifti_data > threshold)).sum())
            print(f"[clean_mesh] mask voxels that are ABOVE threshold: {above_in_mask} out of {n_to_remove}")

        returned = cleaned_data.astype(original_dtype)
        print(f"[clean_mesh] return: id(cleaned_data)==id(nifti_data)? {cleaned_data is nifti_data}, id(returned)==id(nifti_data)? {returned is nifti_data}")
        if cleanup_performed and len(sample_inds) > 0:
            i, j, k = tuple(sample_inds[0])
            print(f"[clean_mesh] returned[{i},{j},{k}] = {returned[i, j, k]}")
        outcome = {
            'cleanup_performed': bool(cleanup_performed),
            'reason': reason,
            'components_found': components_found,
        }
        return returned, cleanup_performed, removal_mask, outcome

    # This function is used to clean up the mesh by removing small disconnected components and trying to separate connected objects
    # CRASH-SAFE PROTOCOL (see pipeline/crashSafety.py): everything this view writes for
    # its subject(s) is one transaction (the decorator below): a crash or an error
    # response rolls the subject back to how it was before the request. Files are
    # written with the atomic_* helpers and sources read with load_nifti_readonly.
    # Adding a new derivative file? Write it from this method (or a helper it calls)
    # with an atomic_* helper; if it lands in another subject, add that subject to
    # the list the decorator resolves.
    @crash_safe_view('cleanup_mesh', lambda request: request_subjects(request, 'filename'))
    @linked_replay_view  # linked sync check + provenance (linkedScans.py)
    def post(self, request):
        print("Cleaning up mesh")
        directory = request.data['directory']
        filename = request.data['filename']
        edit = request.data['edit']
        gaussian_blur = request.data['gaussian_blur']
        use_island_volume_threshold = bool(request.data.get('use_island_volume_threshold', False))
        min_island_volume_percent = _clamp_island_volume_percent(
            request.data.get('min_island_volume_percent', 1.0)
        )
        # Beta (cleanMeshNecks.py): neck splitting area (voxel faces) and manual selection
        # (basin ids clicked in the preview + the hierarchy they came from).
        try:
            neck_area = max(0.0, min(float(request.data.get('neck_area', 0) or 0), float(MAX_NECK_AREA)))
        except (TypeError, ValueError):
            neck_area = 0.0
        try:
            neck_min_piece_percent = min(100.0, max(0.0, float(request.data.get('neck_min_piece_percent', 0) or 0)))
        except (TypeError, ValueError):
            neck_min_piece_percent = 0.0
        manual_basins = request.data.get('manual_basins', None)
        if manual_basins is not None:
            try:
                manual_basins = [int(b) for b in manual_basins]
            except (TypeError, ValueError):
                return Response({'error': 'Invalid manual selection.'}, status=status.HTTP_400_BAD_REQUEST)
        expected_signature = request.data.get('hierarchy_signature') or None
        hierarchy_with_necks = bool(request.data.get('hierarchy_with_necks', False))
        # Grey-level splitting (beta): split_mode 'grey' and split_level (grey value).
        split_mode = _neck_split_mode(request.data.get('split_mode'))
        try:
            split_level = request.data.get('split_level', None)
            split_level = float(split_level) if split_level is not None else None
            if split_level is not None and not np.isfinite(split_level):
                split_level = None
        except (TypeError, ValueError):
            split_level = None

        # Check if the latest edit is elastic - skip if it is
        if edit and 'elastic' in edit.lower():
            return Response({
                'message': 'error: Cannot cleanup mesh after elastic registration.',
                'edit': edit
            }, status=status.HTTP_400_BAD_REQUEST)

        # Load the metadata JSON to get the voxel size
        if "atlas" in filename:
            json_path = os.path.join(directory, "atlas", filename+".json")
        else:
            json_path = os.path.join(directory, "extracted", filename, filename+".json")
        with open(json_path, 'r') as jf:
            json_metadata = json.load(jf)

        # Get threshold from json metadata
        # Threshold of this edit (per-edit thresholds; editThresholds.resolve_edit_threshold).
        from .editThresholds import resolve_edit_threshold
        threshold = resolve_edit_threshold(json_metadata, os.path.dirname(json_path), filename, edit)

        print("directory: ", directory)
        print("filename: ", filename)
        print("edit: ", edit)
        print("threshold: ", threshold)
        print("gaussian_blur: ", gaussian_blur)
        print("use_island_volume_threshold: ", use_island_volume_threshold)
        print("min_island_volume_percent: ", min_island_volume_percent)
        # Get the 3D nifti file and load it into a numpy array
        sub_path = "atlas" if "atlas" in filename else "extracted/"+filename
        if edit is None:
            nifti_path = os.path.join(directory, sub_path, filename + ".nii.gz")
        else:
            nifti_path = os.path.join(directory, sub_path, edit.replace("_lossy", ""))

        print("nifti_path: "+nifti_path)
        # Stages for the progress bar (see stepProgress.py).
        steps = StepProgress(4, filename, 'Cleaning up mesh')
        steps.start()
        steps(1, 'Loading scan')
        nifti_img = nib.load(nifti_path)
        original_dtype = nifti_img.get_data_dtype()
        nifti_data = nifti_voxels(nifti_img, original_dtype)

        # Clean the resulting mesh using the class CleanMesh and save it in the variable cleaned_data
        steps(2, 'Removing disconnected islands')
        try:
            cleaned_data, cleanup_performed, removal_mask, cleanup_outcome = self.clean_mesh(
                nifti_data,
                threshold,
                original_dtype,
                gaussian_blur,
                use_island_volume_threshold=use_island_volume_threshold,
                min_island_volume_percent=min_island_volume_percent,
                neck_area=neck_area,
                neck_min_piece_percent=neck_min_piece_percent,
                manual_basins=manual_basins,
                expected_signature=expected_signature,
                with_necks=hierarchy_with_necks,
                split_mode=split_mode,
                split_level=split_level,
            )
        except ValueError as exc:
            # Manual selection made on a different hierarchy (scan or settings changed).
            return Response({'error': str(exc)}, status=status.HTTP_409_CONFLICT)
        # Beta provenance (neck splitting / manual selection) for mesh_cleanup_settings.
        beta_cleanup_settings = {
            'neck_area_voxels': neck_area if split_mode == 'area' else 0.0,
            'neck_min_piece_percent': neck_min_piece_percent,
            'split_mode': split_mode,
            'split_level': split_level,
            'threshold': threshold,
            'voxel_size': json_metadata.get('voxel_size'),
            'manual_pieces': (
                len(set(manual_basins)) if manual_basins is not None else None
            ),
        }

        above = int((cleaned_data > threshold).sum())
        print(f"[post] cleaned_data: voxels above threshold = {above}")

        source_edit_name = None
        if edit:
            source_edit_name = os.path.basename(str(edit).replace("_lossy", ""))
        elif edit is None:
            source_edit_name = f"{filename}.nii.gz"

        # Skip writing a new edit when nothing was removed, but still record that
        # cleanup was attempted so scientific reports can phrase this deterministically.
        if not cleanup_performed:
            try:
                cleanup_settings = build_mesh_cleanup_settings(
                    use_island_volume_threshold=use_island_volume_threshold,
                    min_island_volume_percent=min_island_volume_percent,
                    gaussian_blur=gaussian_blur,
                    geometry='voxel',
                    cleanup_performed=False,
                    reason=(cleanup_outcome or {}).get('reason') or 'no_disconnected_components',
                    source_edit=source_edit_name,
                    components_found=(cleanup_outcome or {}).get('components_found'),
                    **beta_cleanup_settings,
                )
                write_subject_json_settings(json_path, 'mesh_cleanup_settings', cleanup_settings, metadata=json_metadata)
            except Exception as meta_err:
                print(f"Warning: could not save mesh_cleanup_settings (no-op): {meta_err}")
            return Response({
                'message': 'No cleanup performed - no islands removed',
                'edit': edit,
                'cleanup_performed': False,
                'reason': (cleanup_outcome or {}).get('reason'),
                'components_found': (cleanup_outcome or {}).get('components_found'),
            }, status=status.HTTP_200_OK)

        # Create new nifti image with cleaned data
        new_nifti = nib.Nifti1Image(cleaned_data, nifti_img.affine)

        # Find the last edit number
        edit_number = 0
        while glob.glob(os.path.join(directory, sub_path, f"{filename}_edit_{edit_number}_*.nii.gz")):
            edit_number += 1

        # Save the cleaned image
        steps(3, 'Saving cleaned scan')
        output_path = os.path.join(directory, sub_path, f"{filename}_edit_{edit_number}_cleaned.nii.gz")
        atomic_nib_save(new_nifti, output_path)

        # Debug check of the saved file, read in its stored dtype (was a float64 get_fdata()).
        reloaded = nifti_voxels(nib.load(output_path))
        above_reload = int((reloaded > threshold).sum())
        reloaded = None
        print(f"[post] after save: reloaded voxels above threshold = {above_reload}, path = {output_path}")

        # Removal mask (exactly which voxels were cleared) for linked siblings to replay.
        # It is a hand-off file, not a stored derivative: written only when the subject has
        # link partners, and deleted by ApplyCleanupRemovalMaskView once the UI has replayed
        # it (delete-edit and project-open recovery sweep any that are left behind).
        removal_mask_path = None
        if removal_mask is not None and "atlas" not in sub_path and has_link_partners(directory, filename):
            removal_mask_path = os.path.join(directory, sub_path, f"{filename}_edit_{edit_number}_cleaned.nii.removal_mask.gz")
            atomic_nib_save(nib.Nifti1Image(removal_mask.astype(np.uint8), nifti_img.affine), removal_mask_path)
            print(f"Saved removal mask for linked replay: {removal_mask_path}")

        # Generate the lossy version using the existing save_as_lossy_nifti function
        RegistrationTools().save_as_lossy_nifti(
            cleaned_data, 
            json_metadata['voxel_size'], 
            os.path.join(directory, sub_path, filename + ".json"),
            os.path.join(directory, sub_path, f"{filename}_lossy_edit_{edit_number}_cleaned.nii.gz")
        )

        # Persist cleanup provenance on subject JSON (forensic scientific report)
        try:
            cleanup_settings = build_mesh_cleanup_settings(
                use_island_volume_threshold=use_island_volume_threshold,
                min_island_volume_percent=min_island_volume_percent,
                gaussian_blur=gaussian_blur,
                geometry='voxel',
                cleanup_performed=True,
                reason=(cleanup_outcome or {}).get('reason') or 'components_removed',
                source_edit=source_edit_name,
                components_found=(cleanup_outcome or {}).get('components_found'),
                **beta_cleanup_settings,
            )
            write_subject_json_settings(json_path, 'mesh_cleanup_settings', cleanup_settings, metadata=json_metadata)
            # Per-edit record so repeated Clean mesh steps are reported one by one.
            append_mesh_cleanup_history(json_path, output_path, cleanup_settings, metadata=json_metadata, origin='panel')
        except Exception as meta_err:
            print(f"Warning: could not save mesh_cleanup_settings: {meta_err}")

        # Copy paired mask (non-geometry change) and generate lossy by downsampling from copied full-res
        steps(4, 'Updating paired mask and landmarks')
        try:
            # Determine source base - if edit is provided, use it; otherwise use filename
            if edit is None:
                source_base = filename
            else:
                source_base = edit.replace("_lossy", "").replace(".nii.gz", "")
            
            src_mask_full = os.path.join(directory, sub_path, f"{source_base}.nii.mask.gz")
            dst_mask_full = os.path.join(directory, sub_path, f"{filename}_edit_{edit_number}_cleaned.nii.mask.gz")
            dst_mask_lossy = os.path.join(directory, sub_path, f"{filename}_lossy_edit_{edit_number}_cleaned.nii.mask.gz")
            dst_nifti_lossy = os.path.join(directory, sub_path, f"{filename}_lossy_edit_{edit_number}_cleaned.nii.gz")

            if os.path.isfile(src_mask_full):
                atomic_copy(src_mask_full, dst_mask_full)
                print(f"Copied full-res mask to: {dst_mask_full}")

                # Downsample copied full-res mask to create lossy mask
                resolution_factor = 2
                lc = json_metadata.get('lossy_compression', None)
                if isinstance(lc, list) and len(lc) > 0:
                    try:
                        resolution_factor = int(lc[-1].get('resolution_factor', resolution_factor))
                    except Exception:
                        pass
                elif isinstance(lc, dict) and lc:
                    try:
                        resolution_factor = int(lc.get('resolution_factor', resolution_factor))
                    except Exception:
                        pass

                # load the lossy destination nifti image to get the affine
                lossy_nifti_img = nib.load(dst_nifti_lossy)
                lossy_affine = lossy_nifti_img.affine

                mask_temp = dst_mask_full.replace('.nii.mask.gz', '_mask.nii.gz')
                lossy_temp = dst_mask_lossy.replace('.nii.mask.gz', '_mask.nii.gz')
                mask_img = load_nifti_readonly(dst_mask_full)
                mask_dtype = mask_img.get_data_dtype()
                # Round before astype to avoid truncating floats
                mask_arr = nifti_voxels(mask_img, mask_dtype, round_values=True)
                slices = [slice(None, None, resolution_factor) for _ in range(3)]
                lossy_mask = mask_arr[slices[0], slices[1], slices[2]].astype(mask_dtype, copy=False)
                atomic_nib_save(nib.Nifti1Image(lossy_mask, lossy_affine), dst_mask_lossy)
                print(f"Generated lossy mask: {dst_mask_lossy}")
            else:
                print("No source full-res mask found; skipping.")
        except Exception as me:
            print(f"Error handling paired mask (cleaned): {me}")

        
        # Copy paired landmark files (non-geometry change) if they exist
        try:
            if edit is None:
                source_landmark_base = filename
            else:
                source_landmark_base = edit.replace("_lossy", "").replace(".nii.gz", "")
            
            dest_landmark_base = f"{filename}_edit_{edit_number}_cleaned"
            # Landmark schemes: copy every scheme's landmarks + distances (main keeps the
            # legacy names), else a custom scheme would lose its points on this edit.
            landmark_dir = os.path.join(directory, sub_path)
            copy_landmark_files_all_schemes(directory, landmark_dir, source_landmark_base, landmark_dir, dest_landmark_base)
        except Exception as le:
            print(f"Error handling paired landmark files (cleaned): {le}")
        

        return Response({
            'message': 'Cleanup applied successfully',
            'edit': f"{filename}_lossy_edit_{edit_number}_cleaned.nii.gz",
            'edit_number': edit_number,
            'removal_mask': os.path.basename(removal_mask_path) if removal_mask_path else None,
        }, status=status.HTTP_200_OK)


class CleanupMeshPreviewView(APIView):
    """
    Clean mesh preview: which parts of the displayed quick mesh Clean mesh would remove.

    Read-only (writes nothing, so no crash-safe transaction). Called by the Clean mesh
    panel in QuickMeshCanvas.js only while the panel is open, never on a normal mesh load.

    Why vertex positions and not a lookup table built with the mesh: the displayed mesh
    can be half or full resolution, high detail or decimated, blurred, shell-only, so its
    vertices have no fixed link to the voxels. Clean mesh itself always works on the
    full-resolution edit. The browser therefore sends the positions of the mesh it is
    showing (normalised GLB space, plus the center / scale_factor the mesh load returned),
    and each vertex is mapped back to a full-resolution voxel and given the island under it.

    Islands come from label_threshold_islands, the same helper clean_mesh uses (same blur,
    threshold, 6-connectivity and voxel counts), so the percentages are exact. Islands are
    returned ranked by size (rank 0 = largest; ties keep the lower label first, which is
    the island clean_mesh's sizes.argmax() keeps). The browser then applies the keep rule
    for any slider value without another request:
        % mode:        min_voxels = max(1, int(total_foreground * pct / 100)),
                       keep ranks with size >= min_voxels (none -> keep rank 0)
        largest mode:  keep rank 0 only

    Matching vertex -> island is approximate only where the displayed mesh differs from
    the full-res threshold surface (blur, half res, decimation):
      1. A marching-cubes vertex lies on an edge between an inside and an outside voxel,
         so the 2x2x2 cell of voxels around it holds the island it belongs to.
      2. Vertices whose cell holds no island voxel (blurred or half-res meshes drift a
         little) search cubes of radius 1, 2, 3 voxels around their nearest voxel.
      3. Still nothing -> rank -1 (unmatched): the browser keeps the normal colour.
    When several islands touch a vertex, the largest one wins: a vertex of the main
    surface that also grazes a noise island next to it stays with the main island
    (otherwise half-res / blurred meshes, which swallow that noise, show red speckles on
    the main body). The browser then votes per connected mesh piece (median rank), so a
    piece is red only when most of its vertices sit on removed islands.

    Since the neck-splitting beta (cleanMeshNecks.py) the answer is in "basin" form: a
    basin is an island, or with with_necks=true a part of an island between narrowings, and
    the browser regroups basins into pieces for any neck area and applies the keep rule
    (above) to the pieces. With area 0 the pieces are exactly the islands.

    Request:  directory, filename, edit, gaussian_blur, center[3], scale_factor,
              positions (base64 little-endian float32 xyz, the mesh's PositionKind buffer),
              with_necks (bool, optional), split_mode ('area' default, or 'grey')
    Response: vertex_basin (base64 int32 per vertex, -1 = unmatched),
              basin_size (f64) / basin_peak (i32), index = basin id,
              contact_a / contact_b (i32) / contact_area (f64, voxel faces) / contact_saddle
              (i32, erosions): the part graph; the browser builds the merge order for the
              chosen min piece size and replays it for the neck area (cleanMeshNecks.py),
              basin_count, island_count, total_foreground, with_necks,
              voxel_size, hierarchy_signature, unmatched_vertices,
              split_mode, threshold; grey mode also grey_levels (f64, the sampled split
              levels) and basin_level_size (i32, basin_count + 1 rows x levels: voxels of
              each basin above each level), with grey values in basin_peak, contact_area
              and contact_saddle (build_grey_hierarchy).
    """

    # Cube radii (full-res voxels) searched in turn for vertices whose 2x2x2 cell
    # holds no island voxel. 3 voxels covers half-res meshes and moderate blur.
    SEARCH_RADII = (1, 2, 3)
    # Rank used for "no island here" while taking the minimum (largest island) over a
    # neighbourhood; turned into -1 (unmatched) in the response.
    NO_ISLAND = np.iinfo(np.int32).max

    @staticmethod
    def _ranks_at(labeled_islands, rank_of_label, ix, iy, iz):
        """Island rank at integer voxel indices (NO_ISLAND for background or outside the volume)."""
        shape = labeled_islands.shape
        inside = (
            (ix >= 0) & (ix < shape[0])
            & (iy >= 0) & (iy < shape[1])
            & (iz >= 0) & (iz < shape[2])
        )
        ranks = np.full(ix.shape, CleanupMeshPreviewView.NO_ISLAND, dtype=np.int32)
        if np.any(inside):
            labels = labeled_islands[ix[inside], iy[inside], iz[inside]]
            ranks[inside] = rank_of_label[labels]
        return ranks

    def post(self, request):
        t0 = time.perf_counter()
        directory = request.data['directory']
        filename = request.data['filename']
        edit = request.data.get('edit')
        gaussian_blur = request.data.get('gaussian_blur')
        try:
            gaussian_blur = float(gaussian_blur) if gaussian_blur is not None else None
        except (TypeError, ValueError):
            gaussian_blur = None

        # Same rule as CleanupMeshView: no cleanup (so no preview) after elastic registration.
        if edit and 'elastic' in edit.lower():
            return Response({
                'error': 'Cannot cleanup mesh after elastic registration.',
            }, status=status.HTTP_400_BAD_REQUEST)

        try:
            center = [float(c) for c in request.data['center']]
            scale_factor = float(request.data['scale_factor'])
            if len(center) != 3 or not np.isfinite(scale_factor) or scale_factor <= 0:
                raise ValueError('center must have 3 values and scale_factor must be > 0')
            positions = np.frombuffer(
                base64.b64decode(request.data['positions']), dtype='<f4'
            )
            if positions.size == 0 or positions.size % 3 != 0:
                raise ValueError('positions must hold xyz float32 triplets')
            positions = positions.reshape(-1, 3).astype(np.float64)
        except (KeyError, TypeError, ValueError) as exc:
            return Response({'error': f'Invalid preview request: {exc}'}, status=status.HTTP_400_BAD_REQUEST)

        # Paths and threshold exactly as CleanupMeshView.post resolves them.
        if "atlas" in filename:
            json_path = os.path.join(directory, "atlas", filename + ".json")
        else:
            json_path = os.path.join(directory, "extracted", filename, filename + ".json")
        with open(json_path, 'r') as jf:
            json_metadata = json.load(jf)
        # Threshold of this edit (per-edit thresholds; editThresholds.resolve_edit_threshold).
        from .editThresholds import resolve_edit_threshold
        threshold = resolve_edit_threshold(json_metadata, os.path.dirname(json_path), filename, edit)

        sub_path = "atlas" if "atlas" in filename else "extracted/" + filename
        if edit is None:
            nifti_path = os.path.join(directory, sub_path, filename + ".nii.gz")
        else:
            nifti_path = os.path.join(directory, sub_path, edit.replace("_lossy", ""))
        if not os.path.isfile(nifti_path):
            return Response({'error': f'Scan not found: {os.path.basename(nifti_path)}'}, status=status.HTTP_404_NOT_FOUND)

        # Full-res voxel size of this edit, as the quick-mesh load uses for its spacing
        # (lazy import: rigidAlignment imports this module).
        from .rigidAlignment import voxel_size_for_edit_stem
        voxel_size = float(voxel_size_for_edit_stem(
            json_metadata, edit, filename, scan_dir=os.path.join(directory, sub_path)
        ))

        nifti_img = nib.load(nifti_path)
        original_dtype = nifti_img.get_data_dtype()
        nifti_data = nifti_voxels(nifti_img, original_dtype)
        t_load = time.perf_counter()

        nifti_data_gaussian, islands, labeled_islands, sizes = label_threshold_islands(
            nifti_data, threshold, gaussian_blur
        )
        island_count = int(sizes.size)
        # Beta (cleanMeshNecks.py): with_necks also splits islands into basins at their
        # narrowest points and returns their merge order, so the panel's neck-area slider
        # regroups pieces in real time. Without it, basins are simply the islands.
        with_necks = bool(request.data.get('with_necks', False))
        split_mode = _neck_split_mode(request.data.get('split_mode'))
        if with_necks and island_count and split_mode == 'grey':
            del islands
            hier = build_grey_hierarchy(labeled_islands, sizes, nifti_data_gaussian, threshold)  # relabels in place
            del nifti_data_gaussian, nifti_data
        elif with_necks and island_count:
            depth = depth_map(islands)
            del nifti_data_gaussian, islands, nifti_data
            hier = build_basin_hierarchy(labeled_islands, sizes, depth)  # relabels in place
            del depth
        else:
            del nifti_data_gaussian, islands, nifti_data
            hier = island_hierarchy(sizes)
        t_label = time.perf_counter()

        basin_count = hier['basin_count']
        total_foreground = hier['total_foreground']
        # Which basin a vertex takes when several touch it: the one in the largest island
        # (a main-surface vertex grazing a noise island stays on the main surface), then
        # the thickest basin, then the lowest id. rank_of_label holds that priority.
        island_sizes_padded = np.concatenate([[0], np.asarray(sizes, dtype=np.int64)])
        island_size_of_basin = island_sizes_padded[hier['basin_island']]
        basin_ids = np.arange(1, basin_count + 1, dtype=np.int64)
        basin_of_priority = (np.lexsort((
            basin_ids,
            -hier['basin_peak'][1:].astype(np.float64),
            -island_size_of_basin[1:].astype(np.int64),
        )) + 1).astype(np.int32)
        rank_of_label = np.full(basin_count + 1, self.NO_ISLAND, dtype=np.int32)  # 0 = background
        rank_of_label[basin_of_priority] = np.arange(basin_count, dtype=np.int32)

        # Displayed (normalised, axis-swapped) GLB position -> full-res voxel coordinates.
        # The quick-mesh load swapped axes 0 and 2 before marching cubes and normalised
        # with (mm - center) / scale_factor, so mesh x/y/z are original axes 2/1/0.
        swapped_mm = positions * scale_factor + np.asarray(center, dtype=np.float64)
        voxel_coords = (swapped_mm / voxel_size)[:, ::-1]
        del swapped_mm

        # 1. The 2x2x2 cell of voxels around each vertex.
        base = np.floor(voxel_coords).astype(np.int64)
        vertex_rank = np.full(len(voxel_coords), self.NO_ISLAND, dtype=np.int32)
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    np.minimum(
                        vertex_rank,
                        self._ranks_at(labeled_islands, rank_of_label,
                                       base[:, 0] + dx, base[:, 1] + dy, base[:, 2] + dz),
                        out=vertex_rank,
                    )

        # 2. Widening cubes around the nearest voxel for vertices still unmatched.
        nearest = np.rint(voxel_coords).astype(np.int64)
        for radius in self.SEARCH_RADII:
            unmatched = np.flatnonzero(vertex_rank == self.NO_ISLAND)
            if unmatched.size == 0:
                break
            near = nearest[unmatched]
            found = np.full(unmatched.size, self.NO_ISLAND, dtype=np.int32)
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    for dz in range(-radius, radius + 1):
                        np.minimum(
                            found,
                            self._ranks_at(labeled_islands, rank_of_label,
                                           near[:, 0] + dx, near[:, 1] + dy, near[:, 2] + dz),
                            out=found,
                        )
            vertex_rank[unmatched] = found
        del labeled_islands

        # Priority -> basin id; -1 = unmatched.
        matched = vertex_rank != self.NO_ISLAND
        vertex_basin = np.full(vertex_rank.shape, -1, dtype=np.int32)
        vertex_basin[matched] = basin_of_priority[vertex_rank[matched]]
        del vertex_rank

        unmatched_vertices = int(np.count_nonzero(~matched))
        t_end = time.perf_counter()
        print(
            f"[cleanup_mesh_preview] {filename}: {split_mode if with_necks else 'islands'}, "
            f"{island_count} islands, {basin_count} basins, "
            f"{int(hier['contact_a'].size)} contacts, {len(vertex_basin)} vertices, "
            f"{unmatched_vertices} unmatched; load {t_load - t0:.2f}s, "
            f"label{' + necks' if with_necks else ''} {t_label - t_load:.2f}s, lookup {t_end - t_label:.2f}s"
        )

        def b64(array, dtype):
            return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode('ascii')


        grey = hier.get('split_mode') == 'grey'
        return Response({
            'vertex_basin': b64(vertex_basin, '<i4'),
            # Basin tables, index = basin id (0 = background).
            'basin_size': b64(hier['basin_size'], '<f8'),
            # Erosion count (area mode) or brightest grey value (grey mode).
            'basin_peak': b64(hier['basin_peak'], '<f8'),
            # Part graph: basin a, basin b, strength (area mode: largest bridge
            # cross-section, voxel faces; grey mode: saddle grey value) and saddle
            # (thickest point as an erosion count, or the saddle grey value).
            'contact_a': b64(hier['contact_a'], '<i4'),
            'contact_b': b64(hier['contact_b'], '<i4'),
            'contact_area': b64(hier['contact_area'], '<f8'),
            'contact_saddle': b64(hier['contact_saddle'], '<f8'),
            'split_mode': 'grey' if grey else 'area',
            'threshold': float(threshold),
            'grey_levels': b64(hier['grey_levels'], '<f8') if grey else '',
            'basin_level_size': b64(hier['basin_level_size'], '<i4') if grey else '',
            'basin_count': int(basin_count),
            'island_count': island_count,
            'total_foreground': int(total_foreground),
            'with_necks': bool(with_necks),
            'voxel_size': voxel_size,
            'hierarchy_signature': hierarchy_signature(hier),
            'unmatched_vertices': unmatched_vertices,
        }, status=status.HTTP_200_OK)


class ApplyCleanupRemovalMaskView(APIView):
    """
    Apply a removal mask to target scans (typically same-shape linked siblings).

    Used by any edit that removes voxels (island cleanup, slicing): the operated scan
    records exactly which voxels it cleared and the siblings replay that mask verbatim,
    so the group stays voxel-for-voxel identical instead of each scan redetecting what
    to remove from its own intensities.

    POST /apply-cleanup-removal-mask/
    Body:
        - directory: str
        - source_filename: str (scan that has the removal mask)
        - source_edit: int (edit number of cleaned edit with removal mask)
        OR
        - removal_mask: str (path/basename of removal mask file)
        - targets: list[str] (scan names to apply mask to)
        OR
        - propagate_linked: bool (auto-resolve same-shape siblings of source)
        - edit_suffix: str (edit name suffix for the written edits, default 'cleaned')
    """
    # CRASH-SAFE PROTOCOL (see pipeline/crashSafety.py): everything this view writes for
    # its subject(s) is one transaction (the decorator below): a crash or an error
    # response rolls the subject back to how it was before the request. Files are
    # written with the atomic_* helpers and sources read with load_nifti_readonly.
    # Adding a new derivative file? Write it from this method (or a helper it calls)
    # with an atomic_* helper; if it lands in another subject, add that subject to
    # the list the decorator resolves.
    @crash_safe_view('apply_cleanup_removal_mask', lambda request: request_subjects(request, 'targets', 'source_filename', linked=bool(request.data.get('propagate_linked'))))
    def post(self, request):
        directory = request.data.get('directory')
        source_filename = request.data.get('source_filename')
        source_edit = request.data.get('source_edit')
        removal_mask_param = request.data.get('removal_mask')
        targets = request.data.get('targets', [])
        propagate_linked = bool(request.data.get('propagate_linked', False))
        edit_suffix = str(request.data.get('edit_suffix') or 'cleaned').strip('_') or 'cleaned'
        
        if not directory:
            return Response({'error': 'directory is required'}, status=status.HTTP_400_BAD_REQUEST)
        
        # Resolve removal mask path
        removal_mask_path = None
        if removal_mask_param:
            # Provided as path or basename
            if os.path.isabs(removal_mask_param) and os.path.isfile(removal_mask_param):
                removal_mask_path = removal_mask_param
            else:
                # Try as basename in extracted/source_filename if source_filename provided
                if source_filename:
                    removal_mask_path = os.path.join(directory, "extracted", source_filename, removal_mask_param)
                    if not os.path.isfile(removal_mask_path):
                        return Response({'error': f'Removal mask not found: {removal_mask_path}'}, status=status.HTTP_404_NOT_FOUND)
                else:
                    return Response({'error': 'removal_mask provided but source_filename missing'}, status=status.HTTP_400_BAD_REQUEST)
        elif source_filename and source_edit is not None:
            # Resolve from source_filename and edit number
            # source_edit can be an int or a string like "foo_edit_3_cleaned.nii.gz"
            if isinstance(source_edit, str):
                # Extract edit number from string using regex
                match = re.search(r'_edit_(\d+)_', source_edit)
                if match:
                    edit_num = int(match.group(1))
                else:
                    return Response({'error': f'Could not extract edit number from source_edit: {source_edit}'}, status=status.HTTP_400_BAD_REQUEST)
            else:
                edit_num = int(source_edit)
            
            removal_mask_path = os.path.join(
                directory, "extracted", source_filename,
                f"{source_filename}_edit_{edit_num}_cleaned.nii.removal_mask.gz"
            )
            if not os.path.isfile(removal_mask_path):
                return Response({'error': f'Removal mask not found: {removal_mask_path}'}, status=status.HTTP_404_NOT_FOUND)
        else:
            return Response({'error': 'Must provide (source_filename + source_edit) OR removal_mask'}, status=status.HTTP_400_BAD_REQUEST)
        
        # Resolve targets
        if propagate_linked and source_filename:
            siblings, err = get_same_shape_siblings(directory, source_filename)
            if err:
                return Response({'error': f'Could not resolve same-shape siblings: {err}'}, status=status.HTTP_400_BAD_REQUEST)
            targets = siblings
        
        if not targets:
            return Response({'error': 'No targets specified or resolved'}, status=status.HTTP_400_BAD_REQUEST)
        
        # Load removal mask (read in place: the source file is never renamed)
        mask_img = load_nifti_readonly(removal_mask_path)
        removal_mask = nifti_voxels(mask_img, bool, round_values=True)
        mask_affine = mask_img.affine

        source_cleanup_settings = None
        if source_filename:
            try:
                source_meta = load_extracted_scan_metadata(directory, source_filename)
                if isinstance(source_meta.get('mesh_cleanup_settings'), dict):
                    source_cleanup_settings = source_meta['mesh_cleanup_settings']
            except Exception:
                pass
        
        # Linked sync + provenance (linkedScans.py). The removal mask was computed on the
        # source's edit *before* the one it just wrote, so that input edit is what each
        # target's newest edit must match; the new source edit's linked op (recorded by
        # the cleanup / slice view when the UI sent one) is shared with every target edit,
        # so deleting any of them can delete the rest.
        source_input_stem = None
        linked_op = request.data.get('linked_op') if isinstance(request.data.get('linked_op'), dict) else None
        if source_filename:
            mask_match = re.search(r'_edit_(\d+)_', os.path.basename(removal_mask_path))
            if mask_match:
                source_new_number = int(mask_match.group(1))
                source_new_stem = resolve_edit_stem(directory, source_filename, source_new_number)
                source_input_stem = (
                    resolve_edit_stem(directory, source_filename, source_new_number - 1)
                    if source_new_number > 0 else source_filename
                )
                if source_new_stem:
                    try:
                        from .linkedScans import load_linked_edit_ops
                        recorded = load_linked_edit_ops(
                            load_extracted_scan_metadata(directory, source_filename)
                        ).get(source_new_stem)
                    except Exception:
                        recorded = None
                    if recorded and recorded.get('op_id'):
                        linked_op = recorded
                    else:
                        linked_op = linked_op or new_linked_op(source_filename, source_new_stem, edit_suffix)
                        record_linked_edit_op(directory, source_filename, source_new_stem, linked_op)

        # Apply to each target
        successful = []
        failed = []
        for target_name in targets:
            try:
                if source_input_stem:
                    sync_reason = check_linked_edit_in_sync(
                        directory, source_filename, source_input_stem, target_name, None
                    )
                    if sync_reason:
                        failed.append({'name': target_name, 'status': 'skipped', 'reason': sync_reason})
                        continue
                result = self._apply_to_target(
                    directory,
                    target_name,
                    removal_mask,
                    mask_affine,
                    edit_suffix,
                    cleanup_settings=source_cleanup_settings,
                    source_name=source_filename or None,
                )
                if result['status'] == 'success':
                    if linked_op:
                        record_linked_edit_op(
                            directory, target_name,
                            resolve_edit_stem(directory, target_name, result.get('edit')),
                            linked_op,
                        )
                    successful.append(result)
                else:
                    failed.append(result)
            except Exception as e:
                failed.append({'name': target_name, 'reason': str(e)})
        
        # The removal mask is only a hand-off to the siblings (see CleanupMeshView): once
        # replayed, success or not, it has no further use, so it is not left on disk.
        if removal_mask_path.endswith('.nii.removal_mask.gz'):
            try:
                tracked_remove(removal_mask_path)
            except OSError as rm_err:
                print(f"Warning: could not remove replayed removal mask {removal_mask_path}: {rm_err}")

        message = f"Applied removal mask to {len(successful)}/{len(targets)} targets"
        return Response({
            'message': message,
            'successful': successful,
            'failed': failed,
        }, status=status.HTTP_200_OK)
    
    # CRASH-SAFE PROTOCOL (see pipeline/crashSafety.py): every file this writes goes through
    # an atomic_* helper, so a crash never leaves a half-written file. Subject data written
    # here is covered by the transaction that the calling view or batch loop opens. Adding a
    # new derivative file? Use an atomic_* helper and keep it inside that transaction.
    def _apply_to_target(
        self,
        directory,
        target_name,
        removal_mask,
        mask_affine,
        edit_suffix='cleaned',
        cleanup_settings=None,
        source_name=None,
    ):
        """Apply removal mask to a single target scan."""
        # Skip preserved meshes
        try:
            metadata = load_extracted_scan_metadata(directory, target_name)
            if is_preserved_mesh_metadata(metadata):
                return {'name': target_name, 'status': 'skipped', 'reason': 'preserved mesh'}
        except Exception:
            pass
        
        # Skip if has elastic registration
        if has_elastic_registration(target_name, directory):
            return {'name': target_name, 'status': 'skipped', 'reason': 'elastic registration present'}
        
        # Find latest non-elastic edit
        latest_edit = 0
        while glob.glob(os.path.join(directory, "extracted", target_name, f"{target_name}_edit_{latest_edit}_*.nii.gz")):
            latest_edit += 1
        latest_edit -= 1
        
        if latest_edit >= 0:
            edit_files = glob.glob(os.path.join(directory, "extracted", target_name, f"{target_name}_edit_{latest_edit}_*.nii.gz"))
            if edit_files:
                edit_file = os.path.basename(edit_files[0])
                if 'elastic' in edit_file.lower():
                    return {'name': target_name, 'status': 'skipped', 'reason': 'latest edit is elastic'}
                nifti_path = os.path.join(directory, "extracted", target_name, edit_file)
            else:
                nifti_path = os.path.join(directory, "extracted", target_name, f"{target_name}.nii.gz")
        else:
            nifti_path = os.path.join(directory, "extracted", target_name, f"{target_name}.nii.gz")
        
        # Load target nifti
        target_img = nib.load(nifti_path)
        target_dtype = target_img.get_data_dtype()
        target_data = nifti_voxels(target_img, target_dtype)
        
        # Check shape match
        if target_data.shape != removal_mask.shape:
            return {'name': target_name, 'status': 'skipped', 'reason': f'shape mismatch: {target_data.shape} vs {removal_mask.shape}'}
        
        # Load target metadata
        json_path = os.path.join(directory, "extracted", target_name, f"{target_name}.json")
        with open(json_path, 'r') as jf:
            target_metadata = json.load(jf)
        target_threshold = target_metadata.get('threshold', 1)
        
        # Compute background value
        vals = target_data[::2, ::2, ::2]
        thr = float(target_threshold)
        if np.issubdtype(target_dtype, np.integer) and target_dtype == np.uint8:
            low = 2
            thri = int(np.clip(thr, 0, 255))
            if thri <= low:
                background_value = 0
            else:
                mask_bg = (vals >= low) & (vals <= thri)
                if not np.any(mask_bg):
                    background_value = 0
                else:
                    sel = vals[mask_bg].astype(np.int16, copy=False)
                    hist = np.bincount(sel, minlength=256)
                    hist[:low] = 0
                    if thri + 1 < hist.size:
                        hist[thri + 1:] = 0
                    background_value = int(np.argmax(hist))
        elif np.issubdtype(target_dtype, np.integer) and target_dtype == np.uint16:
            low = 1000
            thri = int(np.clip(thr, 0, np.iinfo(np.uint16).max))
            if thri <= low:
                mask_bg = (vals > 0) & (vals < thri)
                background_value = int(round(float(np.mean(vals[mask_bg])))) if np.any(mask_bg) else 0
            else:
                edges = np.arange(low, thri + 500, 500, dtype=np.int64)
                if edges.size < 2:
                    edges = np.array([low, thri], dtype=np.int64)
                hist, _ = np.histogram(vals, bins=edges)
                if hist.size == 0 or hist.max() == 0:
                    mask_bg = (vals > 0) & (vals < thri)
                    background_value = int(round(float(np.mean(vals[mask_bg])))) if np.any(mask_bg) else 0
                else:
                    k = int(np.argmax(hist))
                    lo, hi = int(edges[k]), int(edges[min(k + 1, edges.size - 1)])
                    in_bin = vals[(vals >= lo) & (vals < hi)]
                    background_value = int(round(float(np.mean(in_bin)))) if in_bin.size > 0 else lo
        else:
            mask_bg = (vals > 0) & (vals < thr)
            background_value = int(round(float(np.mean(vals[mask_bg])))) if np.any(mask_bg) else 0
        
        background_value = np.array(background_value, dtype=target_dtype)
        
        # Apply removal mask
        target_data[removal_mask] = background_value
        
        # Find next edit number
        new_edit_number = 0
        while glob.glob(os.path.join(directory, "extracted", target_name, f"{target_name}_edit_{new_edit_number}_*.nii.gz")):
            new_edit_number += 1
        
        # Save cleaned target
        new_nifti = nib.Nifti1Image(target_data, target_img.affine)
        output_path = os.path.join(directory, "extracted", target_name, f"{target_name}_edit_{new_edit_number}_{edit_suffix}.nii.gz")
        atomic_nib_save(new_nifti, output_path)
        
        # Save lossy version
        RegistrationTools().save_as_lossy_nifti(
            target_data,
            target_metadata['voxel_size'],
            json_path,
            os.path.join(directory, "extracted", target_name, f"{target_name}_lossy_edit_{new_edit_number}_{edit_suffix}.nii.gz")
        )

        if isinstance(cleanup_settings, dict) and edit_suffix == 'cleaned':
            try:
                write_subject_json_settings(
                    json_path, 'mesh_cleanup_settings', cleanup_settings, metadata=target_metadata
                )
                append_mesh_cleanup_history(
                    json_path, output_path, cleanup_settings, metadata=target_metadata,
                    origin='linked_replay', linked_source=source_name,
                )
            except Exception as meta_err:
                print(f"  Warning: could not save mesh_cleanup_settings for {target_name}: {meta_err}")
        
        # Copy paired mask if exists
        try:
            if latest_edit >= 0:
                source_base = os.path.basename(nifti_path).replace('.nii.gz', '')
            else:
                source_base = target_name
            src_mask_full = os.path.join(directory, "extracted", target_name, f"{source_base}.nii.mask.gz")
            if os.path.isfile(src_mask_full):
                dst_mask_full = os.path.join(directory, "extracted", target_name, f"{target_name}_edit_{new_edit_number}_{edit_suffix}.nii.mask.gz")
                atomic_copy(src_mask_full, dst_mask_full)
        except Exception as me:
            print(f"  Error copying paired mask for {target_name}: {me}")
        
        # Copy paired landmarks if exist
        try:
            if latest_edit >= 0:
                source_landmark_base = os.path.basename(nifti_path).replace('.nii.gz', '')
            else:
                source_landmark_base = target_name
            # Landmark schemes: copy every scheme's landmarks (landmarks only, as before),
            # else a custom scheme would lose its points on this edit.
            landmark_dir = os.path.join(directory, "extracted", target_name)
            copy_landmark_files_all_schemes(directory, landmark_dir, source_landmark_base, landmark_dir, f"{target_name}_edit_{new_edit_number}_{edit_suffix}",
                                            include_distances=False, log=False)
        except Exception as le:
            print(f"  Error copying landmarks for {target_name}: {le}")
        
        return {
            'name': target_name,
            'status': 'success',
            'edit': f"{target_name}_lossy_edit_{new_edit_number}_{edit_suffix}.nii.gz"
        }


# Most scans Background Offset Correction processes at once (each needs one core for
# its gzip load/save and estimator; more mainly adds disk contention). Free RAM can
# lower it (HomogenizeBackgroundView._plan_background_workers).
BACKGROUND_MAX_WORKERS = 4

# Most scans Percentile Normalization processes at once (same reasoning as above).
PERCENTILE_MAX_WORKERS = 4


def _plan_percentile_workers(directory, scan_names):
    """How many scans Percentile Normalization maps at once, and its resource tier.

    One per logical core, capped by PERCENTILE_MAX_WORKERS, by the number of scans and by
    memory: each running scan holds its loaded volume, the mapped volume and the lossy
    preview's working copies (PERCENTILE_BYTES_PER_VOXEL, from the latest edit's NIfTI
    header) plus the threaded passes' buffers (percentile_fixed_bytes). Both measured
    (bench 2026-12-08). The largest goes to resourceGovernor.plan_workers, which
    corrects it by what the tool really used on this computer and fits it into the free
    memory above the reserve. AURORA_PERCENTILE_WORKERS=N forces N (1 = one scan at a
    time, as before). Returns ``(workers, tier)`` with the generous / standard / limited
    levels of the "Optimized" capsule. The normalized scans are the same at every level.
    """
    peak = 0
    for scan_name in scan_names:
        scan_dir = os.path.join(directory, "extracted", scan_name)
        latest = sorted(
            glob.glob(os.path.join(scan_dir, f"{scan_name}_edit_*_*.nii.gz")),
            key=lambda p: _edit_number_of(p, scan_name),
        )
        path = latest[-1] if latest else os.path.join(scan_dir, f"{scan_name}.nii.gz")
        try:
            header = nib.load(path).header
            voxels = int(np.prod([int(n) for n in header.get_data_shape()[:3]]))
            itemsize = int(header.get_data_dtype().itemsize)
        except Exception:
            peak = 0   # one scan of unknown size: the governor plans one at a time
            break
        peak = max(peak, PERCENTILE_BYTES_PER_VOXEL * voxels + percentile_fixed_bytes())
    return resourceGovernor.plan_workers(
        'percentile_normalization', len(scan_names), peak, PERCENTILE_MAX_WORKERS,
        "AURORA_PERCENTILE_WORKERS", 'scan to normalize')


# Percentile Normalization's memory per scan, measured (bench 2026-12-08: uint8 9.5,
# uint16 7.2, float32 7.8 bytes per voxel, and ~1.0 GB with 32 threads / 0.4 GB with 1 for
# the threaded passes' buffers).
PERCENTILE_BYTES_PER_VOXEL = 10


def percentile_fixed_bytes():
    """The threaded passes' working buffers of one Percentile Normalization scan."""
    return int((0.4 + 0.02 * (os.cpu_count() or 1)) * 1024 ** 3)


def threshold_scan_peak_bytes(method, voxels, itemsize):
    """Align Thresholds' memory for one scan, measured (bench 2026-12-08; bytes per voxel,
    uint8 / uint16 / float32): Histogram Matching 10.7 / 14.1 / 12.3 (it runs Otsu on the
    whole blurred volume); Percentile Matching 3.9 / 6.8 / 11.8 + ~0.2 GB; Otsu, Li,
    Kapur 2.5 / 5.3 / 10.8; Calibrated to Reference 2.0 / 4.4 / 8.7 with its edge profile.
    The reference, loaded before the batch, is not part of it."""
    if method == 'histogram-matching':
        return voxels * max(4 * itemsize, 15)
    if method == 'percentile-matching':
        return voxels * max(4 * itemsize, 6) + int(0.25 * 1024 ** 3)
    return voxels * max(3 * itemsize, 3)

# Most scans Align Thresholds analyses at once (each needs one core for its gzip load and
# most of its analysis; more mainly adds disk contention). Free RAM can lower it
# (_plan_threshold_workers).
THRESHOLD_MAX_WORKERS = 4


def _plan_threshold_workers(directory, scan_names, method):
    """How many scans Align Thresholds analyses at once, and its resource tier.

    One per logical core, capped by THRESHOLD_MAX_WORKERS, by the number of scans and by
    memory: each running scan holds its loaded volume, the blurred copy and the
    method's working arrays (threshold_scan_peak_bytes, measured; from the latest
    edit's NIfTI header). The
    largest goes to resourceGovernor.plan_workers, which corrects it by what the tool
    really used on this computer and fits it into the free memory above the reserve
    (the reference, already loaded, is no longer part of it). Same Threshold for All
    loads no volume, so only the cores limit it. AURORA_THRESHOLD_WORKERS=N forces N
    (1 = one scan at a time, as before). Returns ``(workers, tier)`` with the generous /
    standard / limited levels of the "Optimized" capsule. Every scan gets the same
    threshold at every level.
    """
    n_scans = len(scan_names)
    if method == 'same-threshold':
        cores = os.cpu_count() or 1
        forced = os.environ.get("AURORA_THRESHOLD_WORKERS", "").strip()
        try:
            wanted = max(1, min(int(forced), max(1, n_scans))) if forced else max(
                1, min(THRESHOLD_MAX_WORKERS, cores, max(1, n_scans)))
        except ValueError:
            wanted = 1
        return wanted, {'level': 'generous',
                        'reason': f"{wanted} scan(s) at a time (no volume to load; {cores} cores, "
                                  f"at most {THRESHOLD_MAX_WORKERS} at once)"}
    peak = 0
    for scan_name in scan_names:
        scan_dir = os.path.join(directory, "extracted", scan_name)
        latest = sorted(
            glob.glob(os.path.join(scan_dir, f"{scan_name}_edit_*_*.nii.gz")),
            key=lambda p: _edit_number_of(p, scan_name),
        )
        path = latest[-1] if latest else os.path.join(scan_dir, f"{scan_name}.nii.gz")
        try:
            header = nib.load(path).header
            voxels = int(np.prod([int(n) for n in header.get_data_shape()[:3]]))
            itemsize = int(header.get_data_dtype().itemsize)
        except Exception:
            peak = 0   # one scan of unknown size: the governor plans one at a time
            break
        peak = max(peak, threshold_scan_peak_bytes(method, voxels, itemsize))
    # One key per method: their working memory per voxel differs.
    return resourceGovernor.plan_workers(
        f'align_thresholds_{method}', n_scans, peak, THRESHOLD_MAX_WORKERS,
        "AURORA_THRESHOLD_WORKERS", 'scan to threshold')


def _edit_number_of(path, scan_name):
    """Edit number N of '<scan>_edit_N_<tool>.nii.gz' (-1 if the name does not match)."""
    match = re.match(re.escape(scan_name) + r"_edit_(\d+)_", os.path.basename(path))
    return int(match.group(1)) if match else -1


def _release_scan_memory():
    """Free one scan's arrays between steps without cleanup_memory()'s 3 s sleep and os.sync().

    Garbage collection plus glibc malloc_trim on Linux (returns freed heap to the OS).
    The atomic_* writers already fsync every file they write, so no global sync is needed.
    """
    gc.collect()
    if sys.platform.startswith('linux'):
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


class _BackgroundBatchProgress:
    """Progress messages of a batch whose scans may run on several threads at once."""

    def __init__(self, total, resource_tier=None):
        self.total = total
        # {level, reason}: the "Optimized" capsule on the progress bar (consumers.py
        # forwards it; same tiers as DINO-Reg: generous / standard / limited).
        self.resource_tier = resource_tier
        self.started_count = 0
        self.finished_count = 0
        self._lock = threading.Lock()

    def started(self, scan_name, message):
        with self._lock:
            self.started_count += 1
            current = self.started_count
            progress = self.finished_count / self.total if self.total else 0
        channel_layer = get_channel_layer()
        if channel_layer is not None:
            event = {
                'type': 'send_progress',
                'progress': progress,
                'scan_name': scan_name,
                'custom_message': message,
                'total': self.total,
                'current': current,
            }
            if self.resource_tier:
                event['resource_tier'] = {
                    'level': self.resource_tier.get('level'),
                    'reason': self.resource_tier.get('reason'),
                }
            async_to_sync(channel_layer.group_send)('progress_group', event)

    def retried(self):
        """A scan the resource governor runs again alone (it ran out of memory beside
        other scans): its first start no longer counts."""
        with self._lock:
            self.started_count = max(0, self.started_count - 1)

    def finished(self):
        with self._lock:
            self.finished_count += 1


class HomogenizeBackgroundView(APIView):
    def _load_scan_metadata(self, directory, scan_name):
        json_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}.json")
        with open(json_path, "r") as jf:
            return json.load(jf)

    def _is_preserved_mesh_metadata(self, metadata):
        return metadata.get("is_mesh") is True and metadata.get("voxelized") is False

    def post(self, request):
        # Background offset correction: subtract one background level per scan (the custom value,
        # or each scan's own estimate) so every corrected scan ends with background at 0.
        print("Background offset correction: subtracting the background level from all eligible scans")
        directory = request.data['directory']
        background_value = request.data['background_value']
        # Region used by the automatic estimator: 'outside' (Surrounding air,
        # default) or 'surrounding_tissue' (closeness-weighted surroundings,
        # inside or outside, brightest mode).
        background_region = normalize_background_region(request.data.get('background_region'))
        flag_filter = normalize_flag_filter_value(
            request.data.get('flagFilter', 'off') if request.data else 'off',
            only_current_scan=False,
        )

        print("background_value is ", background_value)
        print(f"Flag filter: {flag_filter}")

        if background_value is not None:
            background_value = float(background_value)

        extracted_dir = os.path.join(directory, "extracted")
        scan_names = []
        skipped_preserved_meshes = []
        skipped_faulty = []
        for scan_name in os.listdir(extracted_dir):
            if scan_name == "project_settings.json" or not os.path.isdir(os.path.join(extracted_dir, scan_name)):
                continue
            try:
                metadata = self._load_scan_metadata(directory, scan_name)
            except (FileNotFoundError, json.JSONDecodeError) as exc:
                print(f"Skipping {scan_name}: could not read metadata ({exc})")
                continue
            if metadata.get('faulty', False):
                skipped_faulty.append(scan_name)
                continue
            if self._is_preserved_mesh_metadata(metadata):
                skipped_preserved_meshes.append(scan_name)
                continue
            scan_names.append(scan_name)

        if not scan_names and not skipped_faulty:
            return Response(
                {
                    "status": "error",
                    "message": "Set Background Value only works with voxel-based volumes. This project currently contains only preserved PLY meshes.",
                },
                status=status.HTTP_400_BAD_REQUEST,
            )

        # Exclude scans that are already backfixed or have elastic registration in any edit.
        # A background offset is never stacked on top of an earlier one: the batch run
        # would subtract a second shift from data already shifted. Each reason is kept
        # separately so the user is told exactly why scans were left out.
        skipped_backfixed = []
        skipped_elastic = []

        for scan_name in scan_names:
            # Find all edits for this scan
            edit_files = glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_*_*.nii.gz"))
            # If any edit file is backfixed, skip it (an offset was already applied)
            if any("_backfixed" in os.path.basename(f) for f in edit_files):
                skipped_backfixed.append(scan_name)
                continue  # Already marked, do not double-count elastics

            # Skip if it has elastic registration in any edit
            if has_elastic_registration(scan_name, directory):
                skipped_elastic.append(scan_name)

        excluded = set(skipped_backfixed) | set(skipped_elastic)
        scan_names = [name for name in scan_names if name not in excluded]

        # Order scan names alphabetically
        scan_names.sort()

        flagged_set = load_flagged_subject_names(directory)
        before_filters = len(scan_names)
        scan_names = apply_flag_filter(scan_names, flagged_set, flag_filter)
        after_flag_filter = len(scan_names)
        scan_names = filter_out_linked_children(directory, scan_names)
        skipped_by_flag_filter = before_filters - after_flag_filter
        skipped_linked_children = after_flag_filter - len(scan_names)

        skip_summary = self._skip_summary(
            backfixed=len(skipped_backfixed),
            elastic=len(skipped_elastic),
            faulty=len(skipped_faulty),
            flag_filter=skipped_by_flag_filter,
            linked=skipped_linked_children,
            meshes=len(skipped_preserved_meshes),
        )
        if skipped_backfixed:
            print(f"Skipping scans that already have a background offset (backfixed edit): {skipped_backfixed}")
        if skipped_elastic:
            print(f"Skipping elastic-completed scans: {skipped_elastic}")

        if not scan_names:
            # Kept short to fit the snackbar; the full lists are in "skipped".
            message = "No scan changed."
            if skip_summary:
                message += " Skipped: " + skip_summary + "."
            if skipped_backfixed:
                message += " An offset is never applied twice: delete the backfixed edit to redo it."
            return Response(
                {
                    "status": "error",
                    "message": message,
                    "skipped": {
                        "already_backfixed": skipped_backfixed,
                        "elastic": skipped_elastic,
                        "faulty": skipped_faulty,
                        "flag_filter": skipped_by_flag_filter,
                        "linked_children": skipped_linked_children,
                        "preserved_meshes": skipped_preserved_meshes,
                    },
                },
                status=status.HTTP_400_BAD_REQUEST,
            )
        if skipped_preserved_meshes:
            print(f"Skipping preserved mesh subjects for background homogenization: {skipped_preserved_meshes}")

        optimal_background = None
        scan_count = len(scan_names)
        # Scans whose offset came out as 0: subtracting 0 changes no voxel, so no
        # backfixed edit is written and the scan stays eligible for a later run.
        unchanged_zero_shift = []
        corrected_scans = []
        failed_scans = []

        if background_value is not None:
            optimal_background = np.array(background_value, dtype=int)
            if int(optimal_background) == 0:
                return Response(
                    {
                        "status": "error",
                        "message": "A value of 0 changes no voxel; no scan was modified.",
                    },
                    status=status.HTTP_400_BAD_REQUEST,
                )

        # One pass: each scan is loaded once, its background estimated (auto mode) and
        # shifted right away. No estimate depends on another scan, so nothing is gained
        # by estimating all scans first (that only loaded every volume twice).
        # Scans are independent, so several run at once when the machine has the cores
        # and free RAM for them (_plan_background_workers); each scan's result is the
        # same as in a serial run. AURORA_BACKGROUND_WORKERS=1 restores one at a time.
        workers, resource_tier = self._plan_background_workers(directory, scan_names)
        print(f"Background offset correction: {workers} scan(s) at a time "
              f"({resource_tier['level']}: {resource_tier['reason']})")
        batch_progress = _BackgroundBatchProgress(scan_count, resource_tier)
        # One governed batch (pipeline/resourceGovernor.py): a scan only starts while the memory
        # free at that moment still allows it, the run is measured, and a scan that runs out of
        # memory beside others is rolled back by its transaction and run again alone.
        governed = resourceGovernor.batch_for('background_offset', workers, resource_tier, scan_count)

        def run_one(scan_name):
            try:
                # CRASH-SAFE PROTOCOL (see pipeline/crashSafety.py): everything written for this
                # subject is one transaction. A crash or an exception rolls back only this subject;
                # the subjects already finished stay done. New derivative files go inside this
                # block, written with the atomic_* helpers.
                with subject_transaction(directory, scan_name, 'homogenize_background'):
                    return self._correct_one_scan(
                        directory, scan_name, optimal_background, background_region, batch_progress)
            except Exception as e:
                if governed.retry_alone(e):
                    batch_progress.retried()
                    raise
                print(f"Error homogenizing {scan_name}: {str(e)}")
                import traceback
                traceback.print_exc()
                return 'failed'
            finally:
                if not governed.retrying():
                    batch_progress.finished()

        with governed:
            run_governed = governed.guard(run_one)
            if workers <= 1:
                outcomes = [run_governed(name) for name in scan_names]
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                    outcomes = list(executor.map(run_governed, scan_names))
        # Lists in the same (alphabetical) order as a serial run.
        for scan_name, outcome in zip(scan_names, outcomes):
            if outcome == 'corrected':
                corrected_scans.append(scan_name)
            elif outcome == 'unchanged':
                unchanged_zero_shift.append(scan_name)
            elif outcome == 'failed':
                failed_scans.append(scan_name)

        # Send progress update
        channel_layer = get_channel_layer()
        if channel_layer is not None:
            progress = 1  
            async_to_sync(channel_layer.group_send)(
                'progress_group',
                {
                    'type': 'send_progress',
                    'progress': progress,
                    'scan_name': "All scans",
                    'custom_message': f'Finished background offset correction...',
                    'total': scan_count,
                    'current': scan_count,
                }
            )
        
        # Tell the user exactly what happened to every scan (corrected, unchanged, skipped).
        # Kept short to fit the snackbar; the full lists are returned alongside.
        message = f"Offset applied to {len(corrected_scans)} of {scan_count} scans."
        if unchanged_zero_shift:
            message += f" {len(unchanged_zero_shift)} unchanged (offset 0)."
        if failed_scans:
            message += f" {len(failed_scans)} failed (see terminal)."
        if skip_summary:
            message += " Skipped: " + skip_summary + "."
        return Response({
            "status": "success",
            "message": message,
            "corrected": corrected_scans,
            "unchanged_zero_shift": unchanged_zero_shift,
            "failed": failed_scans,
            "skipped": {
                "already_backfixed": skipped_backfixed,
                "elastic": skipped_elastic,
                "faulty": skipped_faulty,
                "flag_filter": skipped_by_flag_filter,
                "linked_children": skipped_linked_children,
                "preserved_meshes": skipped_preserved_meshes,
            },
        })

    def _correct_one_scan(self, directory, scan_name, optimal_background, background_region, progress):
        """Estimate (auto mode) and subtract the background offset of one scan.

        Runs inside the scan's subject transaction (see ``post``), possibly on a
        worker thread next to other scans. Returns 'corrected', 'unchanged'
        (offset 0, no edit written) or 'no_estimate'; raises on failure.
        """
        if optimal_background is not None:
            progress_message = f'Subtracting background offset {optimal_background} from {scan_name}...'
        else:
            progress_message = f'Estimating and subtracting the background offset of {scan_name}...'
        progress.started(scan_name, progress_message)

        # find the latest edit number
        latest_edit = 0
        while glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.gz")):
            latest_edit += 1
        latest_edit -= 1

        # Load the scan data path
        if latest_edit >= 0:
            scan_path = glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.gz"))[0]
        else:
            scan_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}.nii.gz")

        # Load the scan data
        time_start = time.time()
        nifti_img = nib.load(scan_path)
        original_dtype = nifti_img.get_data_dtype()  # Get the original data type
        scan_data = nifti_voxels(nifti_img, original_dtype)  # keep original dtype
        time_end = time.time()
        print(f"Time taken to load {scan_name} scan data: {time_end - time_start} seconds")
        print(f"Original data type: {original_dtype}")

        # Auto mode: estimate this scan's background from the volume just loaded
        scan_background = optimal_background
        estimate_info = None
        if optimal_background is None:
            with open(os.path.join(directory, "extracted", scan_name, f"{scan_name}.json"), 'r') as jf:
                estimate_threshold = json.load(jf)['threshold']
            time_start = time.time()
            scan_background, estimate_info = self._get_background_value(
                scan_data,
                estimate_threshold,
                region=background_region,
            )
            print(f"Time taken to analyze background: {time.time() - time_start} seconds")
            print(f"Analyzed {scan_name}, background value: {scan_background} ({estimate_info})")
            if scan_background is None:
                print(f"Skipping {scan_name}: no background value was estimated")
                return 'no_estimate'

        if int(scan_background) == 0:
            # Subtracting 0 is the identity: write no edit and leave the
            # metadata untouched, so the scan is not marked as corrected.
            print(f"{scan_name}: background offset is 0, scan left unchanged (no backfixed edit written)")
            return 'unchanged'

        # Apply homogenization
        time_start = time.time()
        scan_data = self._homogenize_background(scan_data, scan_background)
        time_end = time.time()
        print(f"Time taken to homogenize {scan_name} background: {time_end - time_start} seconds")

        _release_scan_memory()

        # Save the homogenized data
        new_edit_number = latest_edit + 1
        output_path = os.path.join(directory, "extracted", scan_name, 
                                  f"{scan_name}_edit_{new_edit_number}_backfixed.nii.gz")
        output_path_lossy = os.path.join(directory, "extracted", scan_name, 
                                  f"{scan_name}_lossy_edit_{new_edit_number}_backfixed.nii.gz")

                        # Save the homogenized data with the original data type
        new_img = nib.Nifti1Image(scan_data.astype(original_dtype, copy=False), nifti_img.affine, nifti_img.header)
        atomic_nib_save(new_img, output_path)

        print(f"Saved homogenized version of {scan_name} with original dtype: {original_dtype}")

        # Update threshold in metadata 
        with open(os.path.join(directory, "extracted", scan_name, f"{scan_name}.json"), 'r') as jf:
            scan_metadata = json.load(jf)
        from .rigidAlignment import (
            normalize_threshold_edit_stem,
            snapshot_previous_edit_threshold,
            append_background_offset_history,
        )
        previous_stem = (
            normalize_threshold_edit_stem(os.path.basename(scan_path), scan_name)
            if latest_edit >= 0
            else scan_name
        )
        # scan_dir given: pin every older edit so the shifted threshold
        # below reaches only the new backfixed edit (per-edit thresholds).
        snapshot_previous_edit_threshold(
            scan_metadata,
            previous_stem,
            scan_dir=os.path.join(directory, "extracted", scan_name),
            scan_name=scan_name,
        )
        if optimal_background is not None:
            applied_shift = int(optimal_background)
            offset_mode = 'fixed'
        else:
            applied_shift = int(scan_background)
            offset_mode = 'auto_per_scan'
        scan_metadata['threshold'] = scan_metadata['threshold'] - applied_shift
        scan_metadata['backfixed_shift'] = applied_shift
        scan_metadata['background_offset_settings'] = {
            'mode': offset_mode,
            'shift': applied_shift,
        }
        if optimal_background is None and estimate_info:
            # Provenance of the automatic estimate (method, region,
            # derived constants, sample counts, any fallback).
            scan_metadata['background_offset_settings']['estimator'] = estimate_info
        append_background_offset_history(
            scan_metadata,
            f"{scan_name}_edit_{new_edit_number}_backfixed",
            offset_mode,
            applied_shift,
        )

        atomic_write_json(os.path.join(directory, "extracted", scan_name, f"{scan_name}.json"), scan_metadata, indent=4)


        # Save compressed version. Some imported scans carry no 'voxel_size' in their
        # metadata (null); the lossy affine then uses the full-res NIfTI's own spacing,
        # which is the spacing of the data being written.
        lossy_voxel_size = scan_metadata.get('voxel_size')
        if not isinstance(lossy_voxel_size, (int, float)) or not lossy_voxel_size > 0:
            lossy_voxel_size = float(nifti_img.header.get_zooms()[0])
            print(f"{scan_name}: no voxel_size in metadata; lossy preview uses the NIfTI spacing {lossy_voxel_size}")
        RegistrationTools().save_as_lossy_nifti(
            scan_data,
            lossy_voxel_size,
            os.path.join(directory, "extracted", scan_name, f"{scan_name}.json"),
            output_path_lossy,
            stored_offset=-float(applied_shift),
        )
        print(f"Saved compressed version of {scan_name}")

        # Copy paired mask (non-geometry change) and generate lossy by downsampling from copied full-res
        try:
            source_base = os.path.basename(scan_path).replace('.nii.gz', '') if latest_edit >= 0 else scan_name
            src_mask_full = os.path.join(directory, "extracted", scan_name, f"{source_base}.nii.mask.gz")

            dst_mask_full = os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{new_edit_number}_backfixed.nii.mask.gz")
            dst_mask_lossy = os.path.join(directory, "extracted", scan_name, f"{scan_name}_lossy_edit_{new_edit_number}_backfixed.nii.mask.gz")

            if os.path.isfile(src_mask_full):
                atomic_copy(src_mask_full, dst_mask_full)
                print(f"Copied full-res mask to: {dst_mask_full}")

                # Downsample copied full-res mask to create lossy mask
                resolution_factor = 2
                lc = scan_metadata.get('lossy_compression', None)
                if isinstance(lc, list) and len(lc) > 0:
                    try:
                        resolution_factor = int(lc[-1].get('resolution_factor', resolution_factor))
                    except Exception:
                        pass
                elif isinstance(lc, dict) and lc:
                    try:
                        resolution_factor = int(lc.get('resolution_factor', resolution_factor))
                    except Exception:
                        pass

                # load the lossy destination nifti image to get the affine
                lossy_nifti_img = nib.load(output_path_lossy)
                lossy_affine = lossy_nifti_img.affine

                mask_temp = dst_mask_full.replace('.nii.mask.gz', '_mask.nii.gz')
                lossy_temp = dst_mask_lossy.replace('.nii.mask.gz', '_mask.nii.gz')
                mask_img = load_nifti_readonly(dst_mask_full)
                mask_dtype = mask_img.get_data_dtype()
                # Round before astype to avoid truncating floats
                mask_arr = nifti_voxels(mask_img, mask_dtype, round_values=True)
                slices = [slice(None, None, resolution_factor) for _ in range(3)]
                lossy_mask = mask_arr[slices[0], slices[1], slices[2]].astype(mask_dtype, copy=False)
                atomic_nib_save(nib.Nifti1Image(lossy_mask, lossy_affine), dst_mask_lossy)
                print(f"Generated lossy mask: {dst_mask_lossy}")
            else:
                print("No source full-res mask found; skipping.")
        except Exception as me:
            print(f"Error handling paired mask (backfixed): {me}")

        # Copy paired landmark files (non-geometry change) if they exist
        try:
            if latest_edit >= 0:
                source_landmark_base = os.path.basename(scan_path).replace('.nii.gz', '')
            else:
                source_landmark_base = scan_name

            dest_landmark_base = f"{scan_name}_edit_{new_edit_number}_backfixed"
            # Landmark schemes: copy every scheme's landmarks + distances (main keeps the
            # legacy names), else a custom scheme would lose its points on this edit.
            landmark_dir = os.path.join(directory, "extracted", scan_name)
            copy_landmark_files_all_schemes(directory, landmark_dir, source_landmark_base, landmark_dir, dest_landmark_base)
        except Exception as le:
            print(f"  Error handling paired landmark files (backfixed): {le}")

        _release_scan_memory()
        return 'corrected'

    def _plan_background_workers(self, directory, scan_names):
        """How many scans to correct at once on this machine, and its resource tier.

        One per logical core, capped by BACKGROUND_MAX_WORKERS, by the number of
        scans and by free RAM: each running scan holds its volume a few times over
        (loaded, shifted, int32 copies for signed scans, the lossy preview) plus the
        estimator's sampled working arrays. The largest scan's estimate
        (_background_scan_peak_bytes) goes to resourceGovernor.plan_workers, which
        corrects it by what the tool really used on this computer and fits it into
        the free memory above the reserve. AURORA_BACKGROUND_WORKERS=N forces N
        (1 = one scan at a time).

        Returns ``(workers, tier)``; tier ``{level, reason}`` uses the DINO-Reg levels
        (torchCompute.RESOURCE_TIER_*) for the "Optimized" progress capsule:
        generous = RAM allows every scan the cores and the cap allow, standard = RAM
        lowers it but still more than one at a time, limited = one at a time because
        of RAM or a single core. The offsets are the same at every level.
        """
        peak = 0
        for scan_name in scan_names:
            peak = max(peak, self._background_scan_peak_bytes(directory, scan_name))
        return resourceGovernor.plan_workers(
            'background_offset', len(scan_names), peak, BACKGROUND_MAX_WORKERS,
            "AURORA_BACKGROUND_WORKERS", 'scan to correct')

    @staticmethod
    def _background_scan_peak_bytes(directory, scan_name):
        """Peak memory of correcting one scan, from its NIfTI header only. Measured (bench
        2026-12-08): uint8 5.0, uint16 4.7, float32 7.8 bytes per voxel (loaded and shifted
        volumes, the lossy preview) + ~0.4 GB for the estimator, which works on a capped
        sample whatever the scan's size."""
        scan_dir = os.path.join(directory, "extracted", scan_name)
        latest = sorted(
            glob.glob(os.path.join(scan_dir, f"{scan_name}_edit_*_*.nii.gz")),
            key=lambda path: _edit_number_of(path, scan_name),
        )
        path = latest[-1] if latest else os.path.join(scan_dir, f"{scan_name}.nii.gz")
        try:
            header = nib.load(path).header
            shape = tuple(int(n) for n in header.get_data_shape()[:3])
            itemsize = int(header.get_data_dtype().itemsize)
        except Exception:
            return 0
        voxels = int(np.prod(shape))
        return voxels * max(2 * itemsize, 5) + int(0.45 * 1024 ** 3)

    @staticmethod
    def _skip_summary(backfixed=0, elastic=0, faulty=0, flag_filter=0, linked=0, meshes=0):
        """Human-readable list of why scans were left out of a batch run."""
        parts = []
        if backfixed:
            parts.append(f"{backfixed} already corrected")
        if elastic:
            parts.append(f"{elastic} elastic")
        if faulty:
            parts.append(f"{faulty} faulty")
        if flag_filter:
            parts.append(f"{flag_filter} flag filter")
        if linked:
            parts.append(f"{linked} linked")
        if meshes:
            parts.append(f"{meshes} PLY meshes")
        return ", ".join(parts)
    
    def _get_background_value(self, data, current_threshold, region=None):
        """Automatic background offset for one scan.

        Uses the distance-guarded estimator (see ``backgroundOffsetEstimation``)
        on blurred below-threshold voxels that lie beyond a 3-sigma edge guard
        from the specimen and from constant padding: 'outside' takes the most
        common value of the far exterior; 'surrounding_tissue' weights every
        voxel by its closeness to the specimen and takes the brightest
        significant mode. When too few eligible voxels exist, the legacy
        sub-threshold histogram mode is used and the reason recorded.

        Returns ``(value, info)``; ``info`` is stored in the scan metadata.
        """
        value, info = estimate_background_peak(data, float(current_threshold), region=region)
        if value is not None:
            return int(value), info
        legacy_threshold = np.array(current_threshold, dtype=data.dtype)
        value = int(self._get_background_value_legacy(data, legacy_threshold))
        info = dict(info)
        info['method'] = 'legacy_threshold_mode'
        info['value'] = value
        print(f"Distance-guarded background estimate unavailable ({info.get('fallback_reason')}); used legacy mode {value}")
        return value, info

    def _get_background_value_legacy(self, data, current_threshold):
        """Original estimator: histogram mode of sub-threshold voxels.

        Kept as the fallback of ``_get_background_value``. It ignores where
        voxels are, so interior cavities and the edge halo are included.
        """
        # Subsample for speed, like before
        vals = data[::2, ::2, ::2]
        thr = float(current_threshold)

        # uint8: discrete mode between 2 and threshold
        if np.issubdtype(vals.dtype, np.integer) and vals.dtype == np.uint8:
            low = 2
            thri = int(np.clip(thr, 0, 255))
            if thri <= low:
                return 0
            mask = (vals >= low) & (vals <= thri)
            if not np.any(mask):
                return 0
            sel = vals[mask].astype(np.int16, copy=False)
            hist = np.bincount(sel, minlength=256)
            # Guard ranges explicitly
            hist[:low] = 0
            if thri + 1 < hist.size:
                hist[thri + 1:] = 0
            return int(np.argmax(hist))

        # uint16: mode bin between 1000 and threshold with 500-step bins
        if np.issubdtype(vals.dtype, np.integer) and vals.dtype == np.uint16:
            low = 1000
            thri = int(np.clip(thr, 0, np.iinfo(np.uint16).max))
            # Fallback if threshold too low
            if thri <= low:
                mask = (vals > 0) & (vals < thri)
                return int(round(float(np.mean(vals[mask])))) if np.any(mask) else 0

            # Build bin edges [1000, 1500, 2000, ..., >= threshold)
            edges = np.arange(low, thri + 500, 500, dtype=np.int64)
            # Ensure at least 1 bin
            if edges.size < 2:
                edges = np.array([low, thri], dtype=np.int64)

            hist, _ = np.histogram(vals, bins=edges)
            if hist.size == 0 or hist.max() == 0:
                # Fallback to mean if no counts
                mask = (vals > 0) & (vals < thri)
                return int(round(float(np.mean(vals[mask])))) if np.any(mask) else 0

            k = int(np.argmax(hist))
            lo, hi = int(edges[k]), int(edges[min(k + 1, edges.size - 1)])
            in_bin = vals[(vals >= lo) & (vals < hi)]
            if in_bin.size == 0:
                return lo  # conservative fallback
            return int(round(float(np.mean(in_bin))))

        # Fallback for other dtypes: original mean in (0, threshold)
        mask = (vals > 0) & (vals < thr)
        return int(round(float(np.mean(vals[mask])))) if np.any(mask) else 0
    
    def _homogenize_background(self, data, target_background):
        # The target background which will be now 0 and everything below this 0 will be set to 0
        # The current background is the peak background value of the current scan

        # Work with original dtype
        original_dtype = data.dtype
        low_bound = np.iinfo(original_dtype).min
        high_bound = np.iinfo(original_dtype).max

        # Unsigned scans with a target inside the dtype range: max(data, t) - t in the stored
        # dtype gives exactly clip(data - t, min, max) (the upper bound cannot be reached and
        # the subtraction cannot wrap), without the int32 copies (~12 bytes per voxel).
        # Everything else (signed scans, negative or out-of-range targets) keeps the int32 path.
        homogenized = homogenize_unsigned_background(data, target_background)
        if homogenized is not None:
            print("done with background subtraction")
            return homogenized

        # Subtract background value more efficiently
        data = data.astype(np.int32) - int(target_background)
        data = np.clip(data, low_bound, high_bound).astype(np.int32)

        print("done with background subtraction")
        
        # Clip and convert back to original dtype
        return np.clip(data, low_bound, high_bound).astype(original_dtype)





class ApplyThresholdView(APIView):
    def _load_scan_metadata(self, directory, scan_name):
        json_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}.json")
        with open(json_path, "r") as jf:
            return json.load(jf)

    def _is_preserved_mesh_metadata(self, metadata):
        return metadata.get("is_mesh") is True and metadata.get("voxelized") is False

    def _is_voxel_threshold_candidate(self, metadata):
        return not self._is_preserved_mesh_metadata(metadata)

    def post(self, request):
        print("Applying threshold based on reference scan")
        directory = request.data['directory']
        reference = request.data.get('reference')
        method = request.data.get('method', 'same-threshold')  # Default to same-threshold if not specified
        onlyCurrentScan = request.data.get('onlyCurrentScan', False)
        selectedScan = request.data.get('selectedScan', None)
        
        print(f"Using threshold method: {method}")

        ref_required_methods = {"reference-calibrated", "histogram-matching", "same-threshold", "percentile-matching"}
        ref_required = method in ref_required_methods

        extracted_dir = os.path.join(directory, "extracted")
        all_scan_names = [
            d for d in os.listdir(extracted_dir)
            if d != "project_settings.json" and os.path.isdir(os.path.join(extracted_dir, d))
        ]
        all_scan_names.sort()

        metadata_by_scan = {}
        preserved_mesh_scans = []
        voxel_scan_names = []
        faulty_files = []
        for scan_name in all_scan_names:
            try:
                metadata = self._load_scan_metadata(directory, scan_name)
            except (FileNotFoundError, json.JSONDecodeError) as exc:
                print(f"Skipping {scan_name}: could not read metadata ({exc})")
                continue

            metadata_by_scan[scan_name] = metadata
            if metadata.get("faulty", False):
                faulty_files.append(scan_name)
                continue
            if self._is_preserved_mesh_metadata(metadata):
                preserved_mesh_scans.append(scan_name)
                continue
            voxel_scan_names.append(scan_name)

        if not voxel_scan_names:
            return Response(
                {
                    "status": "error",
                    "message": "Align Thresholds only works with voxel-based volumes. This project currently contains only preserved PLY meshes.",
                },
                status=status.HTTP_400_BAD_REQUEST,
            )

        if ref_required:
            if not reference:
                return Response({"status": "error", "message": "No reference selected."}, status=status.HTTP_400_BAD_REQUEST)
            reference_metadata = metadata_by_scan.get(reference)
            if reference_metadata is None:
                try:
                    reference_metadata = self._load_scan_metadata(directory, reference)
                    metadata_by_scan[reference] = reference_metadata
                except (FileNotFoundError, json.JSONDecodeError):
                    return Response({"status": "error", "message": f"Reference scan '{reference}' was not found."}, status=status.HTTP_400_BAD_REQUEST)
            if self._is_preserved_mesh_metadata(reference_metadata):
                return Response(
                    {
                        "status": "error",
                        "message": "This threshold method requires a voxel-based reference. The selected reference is a preserved PLY mesh.",
                    },
                    status=status.HTTP_400_BAD_REQUEST,
                )

        # A Marketplace atlas keeps its published threshold (marketLink.py): it can be the
        # reference the others are aligned to, but is never a target.
        from .marketLink import threshold_locked as _market_threshold_locked
        scan_names = [
            scan_name for scan_name in voxel_scan_names
            if not has_elastic_registration(scan_name, directory)
            and not _market_threshold_locked(metadata_by_scan.get(scan_name))
        ]

        if reference in scan_names:
            scan_names.remove(reference)

        # Filter to only current scan if requested
        if onlyCurrentScan and selectedScan:
            selected_metadata = metadata_by_scan.get(selectedScan)
            if selected_metadata is not None and self._is_preserved_mesh_metadata(selected_metadata):
                return Response(
                    {
                        "status": "error",
                        "message": f"Selected scan '{selectedScan}' is a preserved PLY mesh. Align Thresholds only works with voxel-based volumes.",
                    },
                    status=status.HTTP_400_BAD_REQUEST,
                )
            if selectedScan in scan_names:
                scan_names = [selectedScan]
                print(f"Filtering to apply threshold only to current scan: {selectedScan}")
            elif _market_threshold_locked(selected_metadata):
                # The current scan is a Marketplace atlas: say why (same 409 as the other
                # threshold tools) instead of "not an eligible voxel-based scan".
                from .marketLink import THRESHOLD_LOCKED_MESSAGE, locked_response
                return locked_response(THRESHOLD_LOCKED_MESSAGE)
            else:
                return Response(
                    {"status": "error", "message": f"Selected scan '{selectedScan}' is not an eligible voxel-based scan for thresholding"},
                    status=status.HTTP_400_BAD_REQUEST
                )
        elif onlyCurrentScan and not selectedScan:
            return Response(
                {"status": "error", "message": "onlyCurrentScan flag set but no selectedScan provided"},
                status=status.HTTP_400_BAD_REQUEST
            )

        flag_filter = normalize_flag_filter_value(
            request.data.get('flagFilter', 'off') if request.data else 'off',
            only_current_scan=onlyCurrentScan,
        )
        flagged_set = load_flagged_subject_names(directory)
        scan_names = apply_flag_filter(scan_names, flagged_set, flag_filter)
        if not (onlyCurrentScan and selectedScan):
            scan_names = filter_out_linked_children(directory, scan_names)
        print(f"Apply threshold flag filter: {flag_filter}, remaining scans: {len(scan_names)}")

        if not scan_names:
            return Response(
                {
                    "status": "error",
                    "message": "No eligible voxel-based target scans were found. Preserved PLY meshes are skipped.",
                },
                status=status.HTTP_400_BAD_REQUEST,
            )

        reference_metadata = metadata_by_scan.get(reference) if reference else None
        reference_threshold = reference_metadata.get('threshold') if reference_metadata else None
        if ref_required:
            print(f"Reference threshold: {reference_threshold}")

        # Initialize WebSocket progress tracking
        total_scans = len(scan_names)
        channel_layer = get_channel_layer()
        if channel_layer is not None and total_scans > 0:
            print("Sending progress update")
            async_to_sync(channel_layer.group_send)(
                'progress_group',
                {
                    'type': 'send_progress',
                    'progress': 0,
                    'scan_name': reference if ref_required else scan_names[0],
                    'custom_message': (
                        f'Analyzing reference scan {reference} with a threshold of {reference_threshold} for thresholding...'
                        if ref_required else
                        f'Preparing per-scan thresholding for {len(scan_names)} voxel-based scan(s)...'
                    ),
                    'total': total_scans,
                    'current': 0,
                }
            )
        
        # First, analyze the reference scan to determine threshold parameters
        try:
            reference_data = None
            reference_calib = None
            # Same Threshold for All only copies the reference's stored threshold, so the
            # reference volume is loaded only when that threshold is missing (Otsu fallback
            # below). Every other reference method reads the reference voxels.
            needs_reference_voxels = ref_required and (
                method != 'same-threshold' or not (reference_metadata and 'threshold' in reference_metadata)
            )
            if needs_reference_voxels:
                # Find the latest edit of the reference scan
                reference_edit_number = 0
                while glob.glob(os.path.join(directory, "extracted", reference, f"{reference}_edit_{reference_edit_number}_*.nii.gz")):
                    reference_edit_number += 1
                reference_edit_number -= 1  # Go back to the last valid edit number
                
                # Load the reference scan data
                if reference_edit_number >= 0:
                    reference_path = glob.glob(os.path.join(directory, "extracted", reference, f"{reference}_edit_{reference_edit_number}_*.nii.gz"))[0]
                else:
                    reference_path = os.path.join(directory, "extracted", reference, f"{reference}.nii.gz")
                
                reference_img = nib.load(reference_path)
                reference_original_dtype = reference_img.get_data_dtype()
                reference_data = nifti_voxels(reference_img, reference_original_dtype)
                # Calibrated to Reference measures edge positions on unblurred voxels
                # (it subsamples and blurs on its own, referenceCalibratedThreshold).
                reference_raw = reference_data if method == 'reference-calibrated' else None
                # Same array as scipy's gaussian_filter, in threaded slabs (parallelVolumeOps).
                reference_data = parallel_gaussian_filter(reference_data, 1.0)
                
                # Get reference threshold from metadata, falling back to Otsu if absent.
                if reference_metadata and 'threshold' in reference_metadata:
                    reference_threshold = reference_metadata['threshold']
                    print(f"Using existing threshold from reference metadata: {reference_threshold}")
                else:
                    reference_threshold = threshold_otsu(reference_data)
                    print(f"No threshold in metadata, calculated with Otsu: {reference_threshold}")
                
                reference_binary = reference_data > reference_threshold
                reference_volume = np.sum(reference_binary)
                reference_variance = np.var(reference_data[reference_binary])
                del reference_binary
                
                if method == 'reference-calibrated':
                    reference_calib = reference_calibration(
                        reference_raw, reference_threshold,
                        self._scan_state(directory, reference, reference_metadata, reference_raw),
                    )
                    reference_raw = None
                    print(f"Reference calibration: {reference_calib}")

                print(f"Reference threshold: {reference_threshold}")
                print(f"Reference volume: {reference_volume}")
                print(f"Reference variance: {reference_variance}")
            elif ref_required:
                reference_threshold = reference_metadata['threshold']
                print(f"Using existing threshold from reference metadata: {reference_threshold}")

            # What every target scan compares against, computed once from the reference
            # instead of once per scan (same values; only the reference enters them).
            reference_stats = {'threshold': reference_threshold, 'calibration': reference_calib}
            if method == 'percentile-matching':
                reference_stats['percentile_rank'] = (
                    np.sum(reference_data <= reference_threshold) / reference_data.size) * 100
            elif method == 'histogram-matching':
                reference_stats['histogram_peak'] = self._histogram_matching_peak(reference_data)
                reference_stats['data'] = reference_data
            if method != 'histogram-matching':
                # Only Histogram Matching reads the reference voxels per scan.
                reference_data = None
                _release_scan_memory()

            # Scans are independent (each writes only its own metadata), so several run at
            # once when the machine has the cores and free RAM for them
            # (_plan_threshold_workers); every scan gets the same threshold as in a serial
            # run. AURORA_THRESHOLD_WORKERS=1 restores one at a time.
            workers, resource_tier = _plan_threshold_workers(directory, scan_names, method)
            print(f"Align thresholds: {resource_tier['reason']} [{resource_tier['level']}]")
            batch_progress = _BackgroundBatchProgress(total_scans, resource_tier)
            # One governed batch (pipeline/resourceGovernor.py): a scan only starts while the memory
            # free at that moment still allows it, the run is measured, and a scan that runs out of
            # memory beside others is rolled back by its transaction and run again alone.
            governed = resourceGovernor.batch_for('align_thresholds', workers, resource_tier, total_scans)

            def run_one(scan_name):
                try:
                    # CRASH-SAFE PROTOCOL (see pipeline/crashSafety.py): everything written for this
                    # subject is one transaction. A crash or an exception rolls back only this subject;
                    # the subjects already finished stay done. New derivative files go inside this
                    # block, written with the atomic_* helpers.
                    with subject_transaction(directory, scan_name, 'apply_threshold'):
                        self._threshold_one_scan(directory, scan_name, method, reference, reference_stats, batch_progress)
                except Exception as e:
                    if governed.retry_alone(e):
                        batch_progress.retried()
                        raise
                    print(f"Error processing {scan_name}: {str(e)}")
                finally:
                    if not governed.retrying():
                        batch_progress.finished()

            with governed:
                run_governed = governed.guard(run_one)
                if workers <= 1:
                    for scan_name in scan_names:
                        run_governed(scan_name)
                else:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                        list(executor.map(run_governed, scan_names))
            
            return Response({"status": "success", "message": "Threshold application completed"})
            
        except Exception as e:
            print(f"Error analyzing reference scan: {str(e)}")
            return Response({"status": "error", "message": f"Error analyzing reference scan: {str(e)}"}, 
                          status=status.HTTP_500_INTERNAL_SERVER_ERROR)

    def _threshold_one_scan(self, directory, scan_name, method, reference, reference_stats, progress):
        """New threshold of one target scan, written to its metadata (the per-scan body of ``post``).

        Runs inside the scan's subject transaction (see ``post``), possibly on a worker
        thread next to other scans. ``reference_stats`` holds what the method needs
        from the reference (threshold, calibration, percentile rank or histogram peak),
        computed once in ``post``.
        """
        reference_threshold = reference_stats['threshold']
        # Find the latest edit for this scan
        latest_edit = 0
        while glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.gz")):
            latest_edit += 1
        latest_edit -= 1

        # Send progress update
        progress.started(scan_name, f'Applying threshold to {scan_name}...')

        # Load the scan data
        if latest_edit >= 0:
            scan_path = glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.gz"))[0]
        else:
            scan_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}.nii.gz")

        # Load the scan's metadata
        with open(os.path.join(directory, "extracted", scan_name, f"{scan_name}.json"), 'r') as jf:
            scan_metadata = json.load(jf)

        scan_data = None
        if method != 'same-threshold':
            # Load the scan data
            nifti_img = nib.load(scan_path)
            scan_original_dtype = nifti_img.get_data_dtype()
            scan_data = nifti_voxels(nifti_img, scan_original_dtype)
            calibration_info = None
            scan_offset = None
            if method in ('reference-calibrated', 'otsus-method', 'li-method'):
                # What this scan holds below the specimen (air + tissue, clipped
                # air, clipped background / bone only, single background), read
                # from its stored voxels; Li / Otsu depend on it (Calibrated only
                # records it in its provenance). The other methods never read it.
                scan_offset = self._scan_state(directory, scan_name, scan_metadata, scan_data)
            if method == 'reference-calibrated':
                # Edge position on unblurred voxels, like the reference.
                threshold_value, calibration_info = calibrated_threshold(
                    scan_data, reference_stats['calibration'], scan_offset)
            # Same array as scipy's gaussian_filter, in threaded slabs (parallelVolumeOps).
            scan_data = parallel_gaussian_filter(scan_data, 1.0)

        # Apply preprocessing based on method
        if method == 'reference-calibrated':
            pass  # computed above from the reference's edge position
        elif method == 'histogram-matching':
            threshold_value = self._find_histogram_matching_threshold(
                scan_data, reference_stats['data'], reference_threshold, reference_stats['histogram_peak'])
        elif method == 'otsus-method':
            # Calculate threshold using Otsu's method for each scan individually
            threshold_value = self._find_otsu_threshold(scan_data, scan_offset)
        elif method == 'li-method':
            # Calculate threshold using Li's method for each scan individually
            threshold_value = self._find_li_threshold(scan_data, scan_offset)
        elif method == 'kapur-entropy':
            # Calculate threshold using Kapur's entropy method for each scan individually
            threshold_value = self._find_kapur_threshold(scan_data)
        elif method == 'same-threshold':
            threshold_value = reference_threshold
        elif method == 'percentile-matching':
            # Find the percentile matching threshold
            threshold_value = self._find_percentile_matching_threshold(
                scan_data, reference_stats['percentile_rank'], reference_threshold)
        else:
            raise ValueError(f"Invalid threshold method: {method}")

        # Update metadata with the new threshold
        if method != "same-threshold":
            if threshold_value < np.min(scan_data):
                threshold_value = np.min(scan_data)
        scan_data = None
        # Per-edit thresholds: only the newest edit takes the new value;
        # older edits are pinned at the threshold they show now.
        from .rigidAlignment import set_current_edit_threshold
        set_current_edit_threshold(
            scan_metadata,
            os.path.join(directory, "extracted", scan_name),
            scan_name,
            float(threshold_value),
        )
        if method == 'reference-calibrated':
            # Provenance: rule (edge_position / percentile), reference and scan edge positions, seed, phi slope.
            calibration_info['reference'] = reference
            scan_metadata['threshold_calibration'] = calibration_info
        else:
            scan_metadata.pop('threshold_calibration', None)  # set by another method now
        print(f"New threshold for {scan_name}: {threshold_value}")
        atomic_write_json(os.path.join(directory, "extracted", scan_name, f"{scan_name}.json"), scan_metadata, indent=4)

        print(f"Applied threshold of {threshold_value} to {scan_name}")


    def _scan_state(self, directory, scan_name, metadata, stored_data):
        """Scan profile from the stored (unblurred) voxels (referenceCalibratedThreshold.ScanState).

        The scenario is read from the voxels; metadata only supplies the
        Background Offset shift that converts stored to original grey values.
        """
        from .rigidAlignment import list_subject_threshold_edit_stems
        scan_dir = os.path.join(directory, "extracted", scan_name)
        shift = offset_shift_from_metadata(metadata or {}, list_subject_threshold_edit_stems(scan_dir, scan_name))
        return scan_profile(stored_data, shift)

    def _find_otsu_threshold(self, data, offset):
        """Otsu's method above the background peaks (same rule as ``_find_li_threshold``).

        Otsu on the whole volume splits the two largest classes, air and soft
        tissue, instead of tissue and specimen; falls back to all values when
        the histogram has too few peaks.
        """
        threshold = otsu_above_background_peaks(data, offset)
        return threshold if threshold is not None else otsu_on_all(data)

    def _find_li_threshold(self, data, offset):
        """Li's method with the same rule as the automatic threshold after extraction.

        Li's method on the whole volume splits air from soft tissue whenever
        both are large (Bmp6 P15 skulls: ~32,300 between air 31,780 and
        tissue 32,870, instead of bone ~33,300), so it is run on the values
        above the background histogram peaks (air and tissue being the two
        highest; after a tissue offset both sit in the pile at 0, see
        referenceCalibratedThreshold.OffsetState), falling back to all values.
        The 95th-percentile initial guess keeps Li's non-convex objective out
        of a local minimum.
        """
        try:
            threshold = li_above_background_peaks(data, offset)
            if threshold is None:
                threshold = li_on_all(data)
            return int(threshold)
        except Exception as e:
            # Previously returned an error string, which then failed in float().
            print(f"Li thresholding failed: {e}.")
            raise

    def _find_percentile_matching_threshold(self, scan_data, percentile_rank, reference_threshold):
        # percentile_rank: the percentile rank of the reference threshold in the (blurred)
        # reference data, i.e. what percentile the threshold represents in the reference
        # scan; computed once in post() (np.sum(reference_data <= threshold) / size * 100).
        
        # Now find the threshold value that corresponds to the same percentile in the scan data.
        # percentiles_like_numpy = np.percentile(scan_data, rank), from a threaded value
        # histogram for 8/16-bit scans instead of a full partition (exact, see
        # percentileNormalization; other dtypes call np.percentile).
        matching_threshold = percentiles_like_numpy(scan_data, [percentile_rank])[0]
        print(f"Reference threshold {reference_threshold} is at {percentile_rank:.2f} percentile")
        print(f"Matching threshold: {matching_threshold}")
        return matching_threshold
    
    

    @staticmethod
    def _histogram_matching_peak(data):
        """Grey value of the highest histogram peak above Otsu's threshold (Histogram Matching).

        64-bin histogram of a stride-2 sample; the bins below Otsu's threshold are set to
        the volume's minimum so the peak is taken above it. Used for the reference (once
        per run, in post) and for each target scan.
        """
        hist, bins = np.histogram(data[::2, ::2, ::2], bins=64)

        # Ignore all idxs below otsu threshold
        otsu_threshold = threshold_otsu(data)
        hist[0:np.argmin(np.abs(bins - otsu_threshold))] = np.min(data)

        # Find highest frequency peak in the histogram
        peak_idx = np.argmax(hist)

        # Calculate bin centers
        bin_centers = (bins[:-1] + bins[1:]) / 2

        # Calculate intensity value at the peak location
        return bin_centers[peak_idx]

    def _find_histogram_matching_threshold(self, scan_data, reference_data, reference_threshold, ref_peak_value=None):
        # Histogram matching only needs memory for the arrays themselves plus small histogram buffers
        required_memory = (scan_data.size + reference_data.size) * 8 / (1024**3)  # Memory in GB
        available_memory = psutil.virtual_memory().available / (1024**3)  # Available memory in GB
        print(f"Required memory: {required_memory:.2f} GB, Available: {available_memory:.2f} GB")

        # The reference's peak is the same for every scan; post() computes it once.
        if ref_peak_value is None:
            ref_peak_value = self._histogram_matching_peak(reference_data)
        scan_peak_value = self._histogram_matching_peak(scan_data)
        
        # Calculate shift between peaks
        intensity_shift = ref_peak_value - scan_peak_value
        print(f"Scan peak: {scan_peak_value}, Ref peak: {ref_peak_value}, Shift: {intensity_shift}")
        
        # Apply shift to reference threshold
        threshold_value = reference_threshold - intensity_shift
        if threshold_value < np.min(scan_data):
            threshold_value = np.min(scan_data)

        print(f"Adjusted threshold: {threshold_value} (original: {reference_threshold})")

        """
        # Find the two highest peaks in each histogram
        # Use signal.find_peaks for more robust peak detection
        scan_peaks, _ = signal.find_peaks(scan_hist, distance=7)
        ref_peaks, _ = signal.find_peaks(ref_hist, distance=7)
        
        if len(scan_peaks) == 0 or len(ref_peaks) == 0:
            print("Warning: Could not find peaks in histograms, using original threshold")
            threshold_value = reference_threshold
        else:
            # Find the first two highest peaks in each histogram.
            scan_peaks = scan_peaks[np.argsort(scan_hist[scan_peaks])[0:2]]
            ref_peaks = ref_peaks[np.argsort(ref_hist[ref_peaks])[0:2]]

            print(scan_hist[scan_peaks])
            print(ref_hist[ref_peaks])

            print(scan_peaks)
            print(ref_peaks)

            # The highest intensity value (not frequency) should be our reference of signal to threshold gap, even if it's not the second highest peak       
            scan_peak_idx = scan_peaks[0] if scan_peaks[0] > scan_peaks[1] else scan_peaks[1]
            ref_peak_idx = ref_peaks[0] if ref_peaks[0] > ref_peaks[1] else ref_peaks[1]
            
            # Calculate bin centers
            scan_bin_centers = (scan_bins[:-1] + scan_bins[1:]) / 2
            ref_bin_centers = (ref_bins[:-1] + ref_bins[1:]) / 2
            
            # Calculate intensity values at peak locations
            scan_peak_value = scan_bin_centers[scan_peak_idx]
            ref_peak_value = ref_bin_centers[ref_peak_idx]            
            
            # Calculate shift between peaks
            intensity_shift = ref_peak_value - scan_peak_value
            print(f"Scan peak: {scan_peak_value}, Ref peak: {ref_peak_value}, Shift: {intensity_shift}")
            
            # Apply shift to reference threshold
            threshold_value = reference_threshold - intensity_shift
            print(f"Adjusted threshold: {threshold_value} (original: {reference_threshold})")
        """
        
        # Free memory (gc + malloc_trim; cleanup_memory() also slept 3 s and ran
        # os.sync() per scan, which only delayed the run: nothing is written here).
        _release_scan_memory()

        return int(threshold_value)

    def _find_kapur_threshold(self, scan_data):
        """
        Kapur entropy-based thresholding (Kapur, Sahoo & Wong, 1985).
        Finds the threshold that maximises the sum of Shannon entropies
        of the background and foreground distributions.
        Fully vectorised — O(bins) after the histogram is built.
        """
        # Subsample to save memory on large 3-D volumes (every other voxel)
        hist, bin_edges = np.histogram(scan_data[::2, ::2, ::2].ravel(), bins=256)

        # Normalised probability distribution
        prob = hist.astype(np.float64)
        prob /= prob.sum()

        # Cumulative probability (background weight at each threshold)
        c_prob = prob.cumsum()
        c_prob_fg = 1.0 - c_prob

        # Guard: avoid log(0) and division by zero
        eps = 1e-10
        c_prob    = np.clip(c_prob,    eps, 1.0)
        c_prob_fg = np.clip(c_prob_fg, eps, 1.0)

        # Cumulative raw entropy terms: cumsum of  -p * log(p)
        # (using 0 * log(0) → 0 convention)
        raw_ent = np.where(prob > eps, -prob * np.log(prob), 0.0)
        c_ent = raw_ent.cumsum()
        c_ent_fg = c_ent[-1] - c_ent

        # Per-threshold entropy of each partition
        h_bg = c_ent    / c_prob    + np.log(c_prob)
        h_fg = c_ent_fg / c_prob_fg + np.log(c_prob_fg)

        best_t = np.argmax(h_bg + h_fg)

        # Map bin index back to actual intensity value
        threshold_value = float(bin_edges[best_t + 1])
        print(f"Kapur entropy threshold: {threshold_value} (bin {best_t})")
        return threshold_value

class RemoveBackgroundView(APIView):
    # CRASH-SAFE PROTOCOL (see pipeline/crashSafety.py): every file this writes goes through
    # an atomic_* helper, so a crash never leaves a half-written file. Subject data written
    # here is covered by the transaction that the calling view or batch loop opens. Adding a
    # new derivative file? Use an atomic_* helper and keep it inside that transaction.
    def _apply_backremove_mask_to_sibling(self, directory, sibling_name, removal_mask_path, mask_affine, threshold, min_value):
        """Apply a removal mask from background removal to a same-shape linked sibling scan."""
        # Skip if has elastic registration
        if has_elastic_registration(sibling_name, directory):
            print(f"      Skipping {sibling_name}: elastic registration present")
            return {'scan_name': sibling_name, 'status': 'skipped', 'reason': 'elastic registration present'}
        
        # Find latest non-elastic edit
        latest_edit = 0
        while glob.glob(os.path.join(directory, "extracted", sibling_name, f"{sibling_name}_edit_{latest_edit}_*.nii.gz")):
            latest_edit += 1
        latest_edit -= 1
        
        if latest_edit >= 0:
            edit_files = glob.glob(os.path.join(directory, "extracted", sibling_name, f"{sibling_name}_edit_{latest_edit}_*.nii.gz"))
            if edit_files:
                edit_file = os.path.basename(edit_files[0])
                if 'elastic' in edit_file.lower():
                    print(f"      Skipping {sibling_name}: latest edit is elastic")
                    return {'scan_name': sibling_name, 'status': 'skipped', 'reason': 'latest edit is elastic'}
                nifti_path = os.path.join(directory, "extracted", sibling_name, edit_file)
            else:
                nifti_path = os.path.join(directory, "extracted", sibling_name, f"{sibling_name}.nii.gz")
        else:
            nifti_path = os.path.join(directory, "extracted", sibling_name, f"{sibling_name}.nii.gz")
        
        # Load removal mask (read in place: the source file is never renamed)
        removal_mask = nifti_voxels(load_nifti_readonly(removal_mask_path), bool, round_values=True)
        
        # Load sibling nifti
        sibling_img = nib.load(nifti_path)
        sibling_dtype = sibling_img.get_data_dtype()
        sibling_data = nifti_voxels(sibling_img, sibling_dtype)
        
        # Check shape match
        if sibling_data.shape != removal_mask.shape:
            print(f"      Skipping {sibling_name}: shape mismatch: {sibling_data.shape} vs {removal_mask.shape}")
            return {
                'scan_name': sibling_name,
                'status': 'skipped',
                'reason': f'shape mismatch: {sibling_data.shape} vs {removal_mask.shape}',
            }
        
        # Load sibling metadata
        json_path = os.path.join(directory, "extracted", sibling_name, f"{sibling_name}.json")
        with open(json_path, 'r') as jf:
            sibling_metadata = json.load(jf)
        
        # Get minimum value for sibling
        sibling_min_value = np.min(sibling_data)
        
        # Apply removal mask to sibling
        sibling_data[removal_mask] = sibling_min_value
        
        # Find next edit number for sibling
        new_edit_number = 0
        while glob.glob(os.path.join(directory, "extracted", sibling_name, f"{sibling_name}_edit_{new_edit_number}_*.nii.gz")):
            new_edit_number += 1
        
        # Save backremoved sibling
        new_nifti = nib.Nifti1Image(sibling_data, sibling_img.affine)
        output_path = os.path.join(directory, "extracted", sibling_name, f"{sibling_name}_edit_{new_edit_number}_backremoved.nii.gz")
        atomic_nib_save(new_nifti, output_path)
        
        # Save lossy version
        RegistrationTools().save_as_lossy_nifti(
            sibling_data,
            sibling_metadata['voxel_size'],
            json_path,
            os.path.join(directory, "extracted", sibling_name, f"{sibling_name}_lossy_edit_{new_edit_number}_backremoved.nii.gz")
        )
        
        # Copy paired mask if exists
        try:
            if latest_edit >= 0:
                source_base = os.path.basename(nifti_path).replace('.nii.gz', '')
            else:
                source_base = sibling_name
            src_mask_full = os.path.join(directory, "extracted", sibling_name, f"{source_base}.nii.mask.gz")
            if os.path.isfile(src_mask_full):
                dst_mask_full = os.path.join(directory, "extracted", sibling_name, f"{sibling_name}_edit_{new_edit_number}_backremoved.nii.mask.gz")
                atomic_copy(src_mask_full, dst_mask_full)
        except Exception as me:
            print(f"      Error copying paired mask for {sibling_name}: {me}")
        
        # Copy paired landmarks if exist
        try:
            if latest_edit >= 0:
                source_landmark_base = os.path.basename(nifti_path).replace('.nii.gz', '')
            else:
                source_landmark_base = sibling_name
            # Landmark schemes: copy every scheme's landmarks (landmarks only, as before),
            # else a custom scheme would lose its points on this edit.
            landmark_dir = os.path.join(directory, "extracted", sibling_name)
            copy_landmark_files_all_schemes(directory, landmark_dir, source_landmark_base, landmark_dir, f"{sibling_name}_edit_{new_edit_number}_backremoved",
                                            include_distances=False, log=False)
        except Exception as le:
            print(f"      Error copying landmarks for {sibling_name}: {le}")

        return {
            'scan_name': sibling_name,
            'status': 'success',
            'edit': f"{sibling_name}_lossy_edit_{new_edit_number}_backremoved.nii.gz",
        }
    
    def remove_background(self, directory, reference, flag_filter='off', propagate_linked=False):
        print(f"Removing background for all scans in directory: {directory}")
        linked_propagation_results = []

        # Make a list of faulty files
        faulty_files = []
        for file in list_extracted_scan_names(directory, log_prefix="RemoveBackground"):
            json_path = os.path.join(directory, "extracted", file, f"{file}.json")
            with open(json_path, 'r') as jf:
                metadata = json.load(jf)
                if metadata.get('faulty', False):
                    faulty_files.append(file)
        
        # Find all unique scan names by listing subdirectories in extracted folder
        scan_names = [d for d in list_extracted_scan_names(directory) if d not in faulty_files]

        scan_names, skipped_preserved_meshes = partition_voxel_and_preserved_mesh_scans(directory, scan_names)
        if not scan_names:
            raise ValueError(voxel_only_all_meshes_message('Remove Background'))

        scan_names.sort()

        print(f"Scan names: {scan_names}")
        print(f"Reference: {reference}")

        # Remove reference from scan_names
        if reference in scan_names:
            scan_names.remove(reference)
            print(f"Reference removed from scan_names: {reference}")
                
        # Iterate over every scan and if the latest edit is already background removed, remove it from scan_names
        scans_to_remove = []
        for scan_name in scan_names:
            # Find the latest edit for this scan
            latest_edit = 0
            while len(glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*"))) > 0:
                latest_edit += 1
            latest_edit -= 1
            
            # Remove from scan_names if the latest edit is already background removed
            if latest_edit >= 0:
                for edit in range(0, latest_edit+1):
                    latest_edit_files = glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{edit}_*"))
                    if any("backremoved" in file for file in latest_edit_files):
                        print(f"Skipping {scan_name} as it's already background removed")
                        scans_to_remove.append(scan_name)
                        break
            
            # Remove from scan_names if it has elastic registration
            if has_elastic_registration(scan_name, directory):
                scans_to_remove.append(scan_name)
        
        # Remove scans that are already aligned
        for scan_name in scans_to_remove:
            if scan_name in scan_names:
                scan_names.remove(scan_name)
            else:
                print(f"Scan {scan_name} not found in scan_names")
        
        print(f"After filtering, {len(scan_names)} scans need background removal")

        flagged_set = load_flagged_subject_names(directory)
        scan_names = apply_flag_filter(scan_names, flagged_set, flag_filter)
        scan_names = filter_out_linked_children(directory, scan_names)
        print(f"Remove background flag filter: {flag_filter}, remaining scans: {len(scan_names)}")

        if not scan_names:
            raise ValueError(voxel_only_no_eligible_targets_message('Remove Background'))
        if skipped_preserved_meshes:
            print(f"Skipping preserved mesh subjects for background removal: {skipped_preserved_meshes}")

        # Initialize WebSocket progress tracking
        total_scans = len(scan_names)
        channel_layer = get_channel_layer()
        if channel_layer is not None and total_scans > 0:
            print("Sending initial progress update")
            async_to_sync(channel_layer.group_send)(
                'progress_group',
                {
                    'type': 'send_progress',
                    'progress': 0,
                    'scan_name': 'All scans',
                    'custom_message': f'Loading scans for background removal...',
                    'total': total_scans,
                    'current': 0,
                }
            )

        for idx, scan_name in enumerate(scan_names):
            try:
                # Update progress
                # CRASH-SAFE PROTOCOL (see pipeline/crashSafety.py): everything written for this
                # subject is one transaction. A crash or an exception rolls back only this subject;
                # the subjects already finished stay done. New derivative files go inside this
                # block, written with the atomic_* helpers.
                with subject_transaction(directory, scan_name, 'remove_background', linked=propagate_linked):
                    if channel_layer is not None:
                        progress = idx / total_scans
                        async_to_sync(channel_layer.group_send)(
                            'progress_group',
                            {
                                'type': 'send_progress',
                                'progress': progress,
                                'scan_name': scan_name,
                                'custom_message': f'Removing background from {scan_name}...',
                                'total': total_scans,
                                'current': idx + 1,
                            }
                        )
                
                    # Find the latest edit for this scan
                    latest_edit = 0
                    while glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.gz")):
                        latest_edit += 1
                    latest_edit -= 1
                
                    # Determine the file to process
                    if latest_edit >= 0:
                        edit_files = glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.gz"))
                        if edit_files:
                            edit_file = os.path.basename(edit_files[0])
                            nifti_path = os.path.join(directory, "extracted", scan_name, edit_file)
                        else:
                            nifti_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}.nii.gz")
                    else:
                        nifti_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}.nii.gz")
                
                    # Load metadata to get threshold
                    json_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}.json")
                    with open(json_path, 'r') as jf:
                        scan_metadata = json.load(jf)
                
                    threshold = scan_metadata['threshold']
                    print(f"Processing {scan_name} with threshold {threshold}")
                
                    # Load the scan data
                    nifti_img = nib.load(nifti_path)
                    original_dtype = nifti_img.get_data_dtype()
                    nifti_data = nifti_voxels(nifti_img, original_dtype)
                
                    # Compute removal mask BEFORE modifying nifti_data (True where background will be removed)
                    removal_mask = (nifti_data < threshold)
                
                    # Get the minimum value for the current scan
                    min_value = np.min(nifti_data)
                
                    # Set background (values below threshold) to minimum value
                    nifti_data[removal_mask] = min_value
                
                    # Create new nifti image
                    new_nifti = nib.Nifti1Image(nifti_data, nifti_img.affine)
                
                    # Save the processed image with new edit number
                    new_edit = latest_edit + 1
                    output_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{new_edit}_backremoved.nii.gz")
                    atomic_nib_save(new_nifti, output_path)
                
                    # Save the lossy version
                    lossy_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}_lossy_edit_{new_edit}_backremoved.nii.gz")
                    RegistrationTools().save_as_lossy_nifti(
                        nifti_data,
                        scan_metadata['voxel_size'],
                        json_path,
                        lossy_path
                    )
                
                    # Removal mask hand-off for same-shape linked children (deleted again right
                    # after the propagation below; only written when propagating).
                    removal_mask_path = None
                    if removal_mask is not None and propagate_linked:
                        removal_mask_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{new_edit}_backremoved.nii.removal_mask.gz")
                        atomic_nib_save(nib.Nifti1Image(removal_mask.astype(np.uint8), nifti_img.affine), removal_mask_path)
                        print(f"  Saved removal mask for linked propagation: {removal_mask_path}")
                
                    # Copy paired mask (non-geometry change) and generate lossy by downsampling from copied full-res
                    try:
                        source_base = os.path.basename(nifti_path).replace('.nii.gz', '') if latest_edit >= 0 else scan_name
                        src_mask_full = os.path.join(directory, "extracted", scan_name, f"{source_base}.nii.mask.gz")
                        dst_mask_full = os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{new_edit}_backremoved.nii.mask.gz")
                        dst_mask_lossy = os.path.join(directory, "extracted", scan_name, f"{scan_name}_lossy_edit_{new_edit}_backremoved.nii.mask.gz")

                        if os.path.isfile(src_mask_full):
                            atomic_copy(src_mask_full, dst_mask_full)
                            print(f"  Copied full-res mask to: {dst_mask_full}")

                            # Downsample copied full-res mask to create lossy mask
                            resolution_factor = 2
                            lc = scan_metadata.get('lossy_compression', None)
                            if isinstance(lc, list) and len(lc) > 0:
                                try:
                                    resolution_factor = int(lc[-1].get('resolution_factor', resolution_factor))
                                except Exception:
                                    pass
                            elif isinstance(lc, dict) and lc:
                                try:
                                    resolution_factor = int(lc.get('resolution_factor', resolution_factor))
                                except Exception:
                                    pass

                            # load the lossy destination nifti image to get the affine
                            lossy_nifti_img = nib.load(lossy_path)
                            lossy_affine = lossy_nifti_img.affine

                            mask_temp = dst_mask_full.replace('.nii.mask.gz', '_mask.nii.gz')
                            lossy_temp = dst_mask_lossy.replace('.nii.mask.gz', '_mask.nii.gz')
                            mask_img = load_nifti_readonly(dst_mask_full)
                            mask_dtype = mask_img.get_data_dtype()
                            # Round before astype to avoid truncating floats
                            mask_arr = nifti_voxels(mask_img, mask_dtype, round_values=True)
                            slices = [slice(None, None, resolution_factor) for _ in range(3)]
                            lossy_mask = mask_arr[slices[0], slices[1], slices[2]].astype(mask_dtype, copy=False)
                            atomic_nib_save(nib.Nifti1Image(lossy_mask, lossy_affine), dst_mask_lossy)
                            print(f"  Generated lossy mask: {dst_mask_lossy}")
                        else:
                            print("  No source full-res mask found; skipping.")
                    except Exception as me:
                        print(f"  Error handling paired mask (backremoved): {me}")
                
                    # Copy paired landmark files (non-geometry change) if they exist
                    try:
                        if latest_edit >= 0:
                            source_landmark_base = os.path.basename(nifti_path).replace('.nii.gz', '')
                        else:
                            source_landmark_base = scan_name
                    
                        dest_landmark_base = f"{scan_name}_edit_{new_edit}_backremoved"
                        # Landmark schemes: copy every scheme's landmarks + distances (main keeps the
                        # legacy names), else a custom scheme would lose its points on this edit.
                        landmark_dir = os.path.join(directory, "extracted", scan_name)
                        copy_landmark_files_all_schemes(directory, landmark_dir, source_landmark_base, landmark_dir, dest_landmark_base)
                    except Exception as le:
                        print(f"  Error handling paired landmark files (backremoved): {le}")
                
                    # Propagate removal mask to same-shape linked children if requested
                    if propagate_linked and removal_mask_path and os.path.isfile(removal_mask_path):
                        try:
                            siblings, err = get_same_shape_siblings(directory, scan_name)
                            if err:
                                print(f"  Could not get same-shape siblings for {scan_name}: {err}")
                            elif siblings:
                                print(f"  Propagating background removal from {scan_name} to {len(siblings)} same-shape linked children")
                                # Linked sync + provenance (linkedScans.py): each sibling's newest
                                # edit must match the edit this removal read; the copies share
                                # the main edit's op so a delete can take them together.
                                backremove_op, backremove_source = linked_op_for_edit(
                                    directory, scan_name, f"{scan_name}_edit_{new_edit}_backremoved", 'backremoved'
                                )
                                for sibling_name in siblings:
                                    try:
                                        sync_reason = check_linked_edit_in_sync(
                                            directory, scan_name, backremove_source, sibling_name, None
                                        )
                                        if sync_reason:
                                            linked_propagation_results.append({
                                                'scan_name': sibling_name, 'status': 'skipped', 'reason': sync_reason,
                                            })
                                            print(f"    Skipped {sibling_name}: {sync_reason}")
                                            continue
                                        sib_top_before = latest_edit_stem_any(directory, sibling_name)
                                        sib_result = self._apply_backremove_mask_to_sibling(
                                            directory, sibling_name, removal_mask_path, nifti_img.affine, threshold, min_value
                                        )
                                        sib_top_after = latest_edit_stem_any(directory, sibling_name)
                                        if backremove_op and sib_top_after != sib_top_before:
                                            record_linked_edit_op(directory, sibling_name, sib_top_after, backremove_op)
                                        if isinstance(sib_result, dict):
                                            linked_propagation_results.append(sib_result)
                                        else:
                                            linked_propagation_results.append({
                                                'scan_name': sibling_name,
                                                'status': 'success',
                                            })
                                        print(f"    Propagated to {sibling_name}")
                                    except Exception as sib_err:
                                        linked_propagation_results.append({
                                            'scan_name': sibling_name,
                                            'status': 'failed',
                                            'reason': str(sib_err),
                                        })
                                        print(f"    Failed to propagate to {sibling_name}: {sib_err}")
                            else:
                                print(f"  No same-shape linked children found for {scan_name}")
                        except Exception as prop_err:
                            print(f"  Error during linked propagation for {scan_name}: {prop_err}")
                    if removal_mask_path and os.path.isfile(removal_mask_path):
                        tracked_remove(removal_mask_path)  # hand-off only; never kept as a derivative
                
                    print(f"Successfully removed background from {scan_name}")
                
                    # Clean up memory after each scan
                    cleanup_memory()
                                
            except Exception as e:
                print(f"Error processing {scan_name}: {str(e)}")
        
        # Final progress update
        if channel_layer is not None:
            async_to_sync(channel_layer.group_send)(
                'progress_group',
                {
                    'type': 'send_progress',
                    'progress': 1.0,
                    'scan_name': 'All scans',
                    'custom_message': 'Background removal completed for all scans',
                    'total': total_scans,
                    'current': total_scans,
                }
            )
        return linked_propagation_results if propagate_linked else None
    
    def post(self, request, format=None):
        directory = request.data.get('directory')
        reference = request.data.get('reference')
        flag_filter = normalize_flag_filter_value(
            request.data.get('flagFilter', 'off') if request.data else 'off',
            only_current_scan=False,
        )
        # Linking is the opt-in: children skipped by the batch inherit the main's result.
        propagate_linked = bool(request.data.get('propagate_linked', True))
        try:
            linked_propagation = self.remove_background(directory, reference, flag_filter, propagate_linked)
        except ValueError as e:
            return Response({"status": "error", "message": str(e)}, status=status.HTTP_400_BAD_REQUEST)
        return Response({
            "status": "success",
            "message": "Background removal completed",
            "linked_propagation": linked_propagation,
        })

class MatchHistogramView(APIView):
    def match_histogram_full(self, directory, reference, scan_names, reference_data, reference_threshold, reference_metadata, total_scans, channel_layer):
        """Full histogram matching (original approach)"""
        # Create reference foreground mask
        reference_mask = reference_data > reference_threshold

        for idx, scan_name in enumerate(scan_names):
            try:
                # Update progress
                # CRASH-SAFE PROTOCOL (see pipeline/crashSafety.py): everything written for this
                # subject is one transaction. A crash or an exception rolls back only this subject;
                # the subjects already finished stay done. New derivative files go inside this
                # block, written with the atomic_* helpers.
                with subject_transaction(directory, scan_name, 'match_histogram'):
                    if channel_layer is not None:
                        progress = idx / total_scans
                        async_to_sync(channel_layer.group_send)(
                            'progress_group',
                            {
                                'type': 'send_progress',
                                'progress': progress,
                                'scan_name': scan_name,
                                'custom_message': f'Matching histogram of {scan_name} to {reference}...',
                                'total': total_scans,
                                'current': idx + 1,
                            }
                        )
                
                    print(f"Processing {scan_name} ({idx+1}/{total_scans})")
                
                    # Load scan
                    latest_edit = 0
                    while glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.gz")):
                        latest_edit += 1
                    latest_edit -= 1
                    scan_path = glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.gz"))[0]
                    print(f"Using scan file: {os.path.basename(scan_path)}")
                
                    scan_img = nib.load(scan_path)
                    scan_affine = scan_img.affine
                    scan_original_dtype = scan_img.get_data_dtype()
                    scan_data = nifti_voxels(scan_img, scan_original_dtype)

                    # Get the scan threshold from metadata
                    with open(os.path.join(directory, "extracted", scan_name, f"{scan_name}.json"), 'r') as jf:
                        scan_metadata = json.load(jf)
                    scan_threshold = scan_metadata['threshold']
                
                    # Create scan foreground mask
                    scan_mask = scan_data > scan_threshold
                
                    # Create a copy of the scan data to modify
                    matched_data = scan_data.copy()
                
                    # Apply histogram matching only to foreground voxels
                    print(f"Matching histogram of {scan_name} to {reference} (foreground only)")
                    ref_foreground = reference_data[reference_mask]
                    scan_foreground = scan_data[scan_mask]
                
                    if scan_foreground.size > 0 and ref_foreground.size > 0:
                        # Match histograms of foreground regions only
                        matched_foreground = match_histograms(scan_foreground, ref_foreground, channel_axis=None)
                    
                        # Replace foreground voxels in the output with the matched values
                        matched_data[scan_mask] = matched_foreground
                    else:
                        print(f"Warning: Empty foreground in either reference or scan {scan_name}")

                    print("Completed histogram matching, saving...")

                    # Save results using consistent helper
                    self._save_processed_scan(directory, scan_name, matched_data, scan_affine, latest_edit + 1, 
                                            "histmatched", reference_metadata, scan_metadata)
                
                    # Clean up memory after each scan
                    del scan_data, scan_img, matched_data
                    cleanup_memory()
                
            except Exception as e:
                print(f"Error processing {scan_name}: {str(e)}")

    def match_histogram_align_peaks(self, directory, reference, scan_names, reference_data, reference_threshold, reference_metadata, total_scans, channel_layer):
        """Align intensity values by matching thresholds"""
        print(f"Reference threshold for alignment: {reference_threshold}")
        
        for idx, scan_name in enumerate(scan_names):
            try:
                # Update progress
                # CRASH-SAFE PROTOCOL (see pipeline/crashSafety.py): everything written for this
                # subject is one transaction. A crash or an exception rolls back only this subject;
                # the subjects already finished stay done. New derivative files go inside this
                # block, written with the atomic_* helpers.
                with subject_transaction(directory, scan_name, 'match_histogram'):
                    if channel_layer is not None:
                        progress = idx / total_scans
                        async_to_sync(channel_layer.group_send)(
                            'progress_group',
                            {
                                'type': 'send_progress',
                                'progress': progress,
                                'scan_name': scan_name,
                                'custom_message': f'Aligning threshold of {scan_name} to {reference}...',
                                'total': total_scans,
                                'current': idx + 1,
                            }
                        )
                
                    print(f"Processing {scan_name} ({idx+1}/{total_scans})")
                
                    # Load scan
                    latest_edit = 0
                    while glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.gz")):
                        latest_edit += 1
                    latest_edit -= 1
                    scan_path = glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.gz"))[0]
                
                    scan_img = nib.load(scan_path)
                    scan_affine = scan_img.affine
                    scan_original_dtype = scan_img.get_data_dtype()
                    scan_data = nifti_voxels(scan_img, scan_original_dtype)
                
                    # Get scan threshold
                    with open(os.path.join(directory, "extracted", scan_name, f"{scan_name}.json"), 'r') as jf:
                        scan_metadata = json.load(jf)
                    scan_threshold = scan_metadata['threshold']
                
                    # Calculate shift needed to align thresholds
                    shift = reference_threshold - scan_threshold
                    print(f"Scan {scan_name} threshold: {scan_threshold}, reference threshold: {reference_threshold}, shift: {shift}")
                
                    # Apply linear shift to ALL values
                    aligned_data = scan_data.astype(np.float32) + shift
                
                    # Determine valid range based on data type
                    if np.issubdtype(scan_original_dtype, np.integer):
                        min_val = 0
                        max_val = np.iinfo(scan_original_dtype).max
                    else:
                        min_val = 0.0
                        max_val = np.finfo(scan_original_dtype).max
                
                    # Clip values to valid range
                    aligned_data = np.clip(aligned_data, min_val, max_val)
                    aligned_data = aligned_data.astype(scan_original_dtype)
                
                    print(f"Values clipped to range [{min_val}, {max_val}]")
                
                    # Save results using consistent helper
                    self._save_processed_scan(
                        directory, scan_name, aligned_data, scan_affine, latest_edit + 1,
                        "histmatched", reference_metadata, scan_metadata,
                        stored_offset=float(shift),
                    )
                
                    # Clean up
                    del scan_data, scan_img, aligned_data
                    cleanup_memory()
                
            except Exception as e:
                print(f"Error processing {scan_name}: {str(e)}")
    
    def match_histogram_tissue_aware(self, directory, reference, scan_names, reference_data, reference_threshold, reference_metadata, total_scans, channel_layer):
        """Normalize intensity ranges with tissue-aware scaling"""
        # Calculate reference statistics focused on tissue distribution
        reference_foreground = reference_data[reference_data > reference_threshold]
        if reference_foreground.size == 0:
            print("Warning: No foreground values in reference")
            return
        
        # Find the soft tissue peak (mode of lower intensity values)
        ref_hist, ref_bins = np.histogram(reference_foreground, bins=256)
        ref_peak_idx = np.argmax(ref_hist)
        ref_peak = ref_bins[ref_peak_idx]
        
        # Define tissue-specific ranges based on peak
        # Soft tissue range: peak ± some window (where most registration features are)
        soft_tissue_window = ref_peak * 0.5  # Adjustable parameter
        ref_soft_min = max(reference_threshold, ref_peak - soft_tissue_window)
        ref_soft_max = ref_peak + soft_tissue_window
        
        # Bone range: everything above soft tissue
        ref_bone_min = ref_soft_max
        ref_bone_max = np.percentile(reference_foreground, 99)
        
        print(f"Reference tissue ranges - Peak: {ref_peak:.1f}, Soft: {ref_soft_min:.1f}-{ref_soft_max:.1f}, Bone: {ref_bone_min:.1f}-{ref_bone_max:.1f}")
        
        for idx, scan_name in enumerate(scan_names):
            try:
                # Update progress
                # CRASH-SAFE PROTOCOL (see pipeline/crashSafety.py): everything written for this
                # subject is one transaction. A crash or an exception rolls back only this subject;
                # the subjects already finished stay done. New derivative files go inside this
                # block, written with the atomic_* helpers.
                with subject_transaction(directory, scan_name, 'match_histogram'):
                    if channel_layer is not None:
                        progress = idx / total_scans
                        async_to_sync(channel_layer.group_send)(
                            'progress_group',
                            {
                                'type': 'send_progress',
                                'progress': progress,
                                'scan_name': scan_name,
                                'custom_message': f'Tissue-aware normalizing {scan_name} to match {reference}...',
                                'total': total_scans,
                                'current': idx + 1,
                            }
                        )
                
                    print(f"Processing {scan_name} ({idx+1}/{total_scans})")
                
                    # Load scan
                    latest_edit = 0
                    while glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.gz")):
                        latest_edit += 1
                    latest_edit -= 1
                    scan_path = glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.gz"))[0]
                
                    scan_img = nib.load(scan_path)
                    scan_affine = scan_img.affine
                    scan_original_dtype = scan_img.get_data_dtype()
                    scan_data = nifti_voxels(scan_img, scan_original_dtype)
                
                    # Get scan threshold
                    with open(os.path.join(directory, "extracted", scan_name, f"{scan_name}.json"), 'r') as jf:
                        scan_metadata = json.load(jf)
                    scan_threshold = scan_metadata['threshold']
                
                    # Find scan tissue ranges
                    scan_foreground = scan_data[scan_data > scan_threshold]
                    if scan_foreground.size == 0:
                        print(f"Warning: No foreground values in scan {scan_name}")
                        continue
                
                    scan_hist, scan_bins = np.histogram(scan_foreground, bins=256)
                    scan_peak_idx = np.argmax(scan_hist)
                    scan_peak = scan_bins[scan_peak_idx]
                
                    # Define corresponding tissue ranges for scan
                    scan_soft_window = scan_peak * 0.5
                    scan_soft_min = max(scan_threshold, scan_peak - scan_soft_window)
                    scan_soft_max = scan_peak + scan_soft_window
                    scan_bone_min = scan_soft_max
                    scan_bone_max = np.percentile(scan_foreground, 99)
                
                    print(f"Scan {scan_name} tissue ranges - Peak: {scan_peak:.1f}, Soft: {scan_soft_min:.1f}-{scan_soft_max:.1f}, Bone: {scan_bone_min:.1f}-{scan_bone_max:.1f}")
                
                    # Create normalized data
                    normalized_data = scan_data.copy().astype(np.float32)
                    foreground_mask = scan_data > scan_threshold
                
                    # Apply tissue-specific normalization
                    # Soft tissue range (most important for registration)
                    soft_tissue_mask = foreground_mask & (scan_data >= scan_soft_min) & (scan_data <= scan_soft_max)
                    if np.any(soft_tissue_mask) and (scan_soft_max - scan_soft_min) > 0:
                        normalized_data[soft_tissue_mask] = (
                            (scan_data[soft_tissue_mask].astype(np.float32) - scan_soft_min) / 
                            (scan_soft_max - scan_soft_min) * (ref_soft_max - ref_soft_min) + ref_soft_min
                        )
                
                    # Bone range (preserve relative spacing but don't let it dominate)
                    bone_mask = foreground_mask & (scan_data > scan_soft_max)
                    if np.any(bone_mask) and (scan_bone_max - scan_bone_min) > 0:
                        normalized_data[bone_mask] = (
                            (scan_data[bone_mask].astype(np.float32) - scan_bone_min) / 
                            (scan_bone_max - scan_bone_min) * (ref_bone_max - ref_bone_min) + ref_bone_min
                        )
                
                    # Ensure values stay within valid range
                    normalized_data = np.clip(normalized_data, 0, np.iinfo(scan_original_dtype).max if np.issubdtype(scan_original_dtype, np.integer) else normalized_data.max())
                    normalized_data = normalized_data.astype(scan_original_dtype)
                
                    # Save results using consistent helper
                    self._save_processed_scan(directory, scan_name, normalized_data, scan_affine, latest_edit + 1, 
                                            "histmatched", reference_metadata, scan_metadata)
                
                    # Clean up
                    del scan_data, scan_img, normalized_data
                    cleanup_memory()
                
            except Exception as e:
                print(f"Error processing {scan_name}: {str(e)}")
    
    def match_histogram_percentile_normalize(self, directory, reference, scan_names, reference_data, reference_threshold, reference_metadata, total_scans, channel_layer, percentile_low=2, percentile_high=99.5):
        """Clip to [percentile_low, percentile_high] (foreground) and linearly map to the full data type range.

        Scans are independent, so several are normalized at once when the machine has the
        cores and free RAM for them (_plan_percentile_workers); every scan's result is the
        same as in a serial run. AURORA_PERCENTILE_WORKERS=1 restores one at a time.
        """
        workers, resource_tier = _plan_percentile_workers(directory, scan_names)
        # One governed batch (pipeline/resourceGovernor.py): a scan only starts while the memory
        # free at that moment still allows it, the run is measured, and a scan that runs out of
        # memory beside others is rolled back by its transaction and run again alone.
        governed = resourceGovernor.batch_for('percentile_normalization', workers, resource_tier, len(scan_names))
        print(f"Percentile normalization: {resource_tier['reason']} [{resource_tier['level']}]")
        batch_progress = _BackgroundBatchProgress(total_scans, resource_tier)

        def _normalize_one(scan_name):
            idx = scan_names.index(scan_name)
            try:
                # CRASH-SAFE PROTOCOL (see pipeline/crashSafety.py): everything written for this
                # subject is one transaction. A crash or an exception rolls back only this subject;
                # the subjects already finished stay done. New derivative files go inside this
                # block, written with the atomic_* helpers.
                with subject_transaction(directory, scan_name, 'match_histogram'):
                    batch_progress.started(
                        scan_name,
                        f'Percentile normalizing {scan_name} ({percentile_low}–{percentile_high}%)...')

                    # Find the latest edit file or use raw file
                    latest_edit = 0
                    while glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.gz")):
                        latest_edit += 1
                    latest_edit -= 1
                
                    # Choose the appropriate file path
                    if latest_edit >= 0:
                        scan_path = glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.gz"))[0]
                    else:
                        scan_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}.nii.gz")

                    print(f"Processing {scan_name} ({idx+1}/{total_scans}) using file: {os.path.basename(scan_path)}")

                    scan_img = nib.load(scan_path)
                    scan_affine = scan_img.affine
                    scan_original_dtype = scan_img.get_data_dtype()
                    scan_data = nifti_voxels(scan_img, scan_original_dtype)

                    with open(os.path.join(directory, "extracted", scan_name, f"{scan_name}.json"), 'r') as jf:
                        scan_metadata = json.load(jf)
                    scan_threshold = scan_metadata['threshold']

                    # FIXED: Calculate percentiles on ENTIRE image data, not just foreground
                    # This matches what the frontend shows
                    # Same np.float64 values as np.percentile(scan_data.reshape(-1), q) for each q
                    # (from a value histogram for 8/16-bit scans, see percentileNormalization).
                    p_low, p_high = percentiles_like_numpy(scan_data, [percentile_low, percentile_high])

                    print(f"  Percentiles for {scan_name}: {percentile_low}% = {p_low:.1f}, {percentile_high}% = {p_high:.1f}")

                    if not np.isfinite(p_low) or not np.isfinite(p_high) or p_high <= p_low:
                        print(f"Invalid percentiles in {scan_name} (p{percentile_low}={p_low}, p{percentile_high}={p_high}); skipping")
                        return

                    # Determine output range based on dtype
                    if np.issubdtype(scan_original_dtype, np.integer):
                        out_min = 0
                        out_max = np.iinfo(scan_original_dtype).max
                    else:
                        out_min = 0.0
                        out_max = 1.0

                    # Was: clip(float32 copy, p_low, p_high) -> (x - p_low) / (p_high - p_low)
                    # -> * (out_max - out_min) + out_min -> clip(out_min, out_max) -> astype.
                    # percentile_normalize_voxels evaluates that same expression on slabs in
                    # threads (identical voxels, no full-size float64 temporaries).
                    normalized_data = percentile_normalize_voxels(
                        scan_data, p_low, p_high, scan_original_dtype)

                    # Calculate the new threshold using the linear mapping
                    # Map the original threshold through the same transformation
                    if scan_threshold <= p_low:
                        new_threshold = out_min
                    elif scan_threshold >= p_high:
                        new_threshold = out_max
                    else:
                        # Linear interpolation
                        new_threshold = ((scan_threshold - p_low) / (p_high - p_low)) * (out_max - out_min) + out_min

                    # Update reference_metadata with the calculated threshold before saving
                    reference_metadata_copy = reference_metadata.copy()
                    reference_metadata_copy['threshold'] = float(new_threshold)
                    reference_metadata_copy['filename'] = f"Percentile normalized ({percentile_low}%-{percentile_high}%)"

                    # Determine next edit number
                    next_edit = latest_edit + 1

                    in_span = float(p_high - p_low)
                    out_span = float(out_max - out_min)
                    percentile_scale = out_span / in_span if in_span else 1.0
                    percentile_offset = float(out_min) - percentile_scale * float(p_low)
                    self._save_processed_scan(
                        directory, scan_name, normalized_data, scan_affine, next_edit,
                        "histmatched", reference_metadata_copy, scan_metadata,
                        stored_scale=percentile_scale,
                        stored_offset=percentile_offset,
                    )

                    del scan_data, scan_img, normalized_data
                    # gc + malloc_trim; cleanup_memory() also slept 3 s and ran os.sync() per scan,
                    # which the fsyncing atomic_* writers make unnecessary.
                    _release_scan_memory()

            except Exception as e:
                if governed.retry_alone(e):
                    batch_progress.retried()
                    raise
                print(f"Error processing {scan_name}: {str(e)}")
            finally:
                if not governed.retrying():
                    batch_progress.finished()

        with governed:
            normalize_governed = governed.guard(_normalize_one)
            if workers <= 1:
                for scan_name in scan_names:
                    normalize_governed(scan_name)
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                    list(executor.map(normalize_governed, scan_names))
    
    # CRASH-SAFE PROTOCOL (see pipeline/crashSafety.py): every file this writes goes through
    # an atomic_* helper, so a crash never leaves a half-written file. Subject data written
    # here is covered by the transaction that the calling view or batch loop opens. Adding a
    # new derivative file? Use an atomic_* helper and keep it inside that transaction.
    def _save_processed_scan(self, directory, scan_name, processed_data, affine, edit_number, method_suffix, reference_metadata, scan_metadata, stored_scale=1.0, stored_offset=0.0):
        """Helper method to save processed scan data and metadata"""
        # Determine source base before saving (previous latest edit or base scan)
        try:
            prev_latest = 0
            while len(glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{prev_latest}_*"))) > 0:
                prev_latest += 1
            prev_latest -= 1
            if prev_latest >= 0:
                prev_source_path = glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{prev_latest}_*.nii.gz"))[0]
                source_base_for_mask = os.path.basename(prev_source_path).replace('.nii.gz', '')
            else:
                source_base_for_mask = scan_name
        except Exception as _:
            source_base_for_mask = scan_name

        # Save the processed data
        output_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{edit_number}_{method_suffix}.nii.gz")
        scan_img = nib.Nifti1Image(processed_data, affine)
        # Same header and voxel bytes as nib.save; gzip compressed on several cores.
        atomic_nib_save_parallel(scan_img, output_path)
        print(f"  Saved processed data to: {output_path}")
        
        # Update metadata
        json_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}.json")
        reference_file = reference_metadata.get('filename', 'unknown')
        from .rigidAlignment import (
            normalize_threshold_edit_stem,
            snapshot_previous_edit_threshold,
        )
        previous_stem = normalize_threshold_edit_stem(source_base_for_mask, scan_name)
        previous_threshold = scan_metadata.get('threshold')
        # scan_dir given: pin every older edit so the reference threshold below
        # reaches only the new histogram-matched edit (per-edit thresholds).
        snapshot_previous_edit_threshold(
            scan_metadata,
            previous_stem,
            previous_threshold,
            scan_dir=os.path.join(directory, "extracted", scan_name),
            scan_name=scan_name,
        )
        scan_metadata['histogram_matched_to'] = reference_file
        scan_metadata['histogram_matched_old_threshold'] = scan_metadata['threshold']
        scan_metadata['threshold'] = float(reference_metadata['threshold'])
        intensity_norm = reference_metadata.get('intensity_norm_settings')
        if isinstance(intensity_norm, dict):
            scan_metadata['intensity_norm_settings'] = intensity_norm
        
        atomic_write_json(json_path, scan_metadata, indent=4)
        print(f"  Updated metadata with threshold: {reference_metadata['threshold']}")
        
        # Save lossy version
        lossy_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}_lossy_edit_{edit_number}_{method_suffix}.nii.gz")
        registration_tools = RegistrationTools()
        registration_tools.save_as_lossy_nifti(
            processed_data, 
            reference_metadata['voxel_size'],
            json_path,
            lossy_path,
            stored_scale=stored_scale,
            stored_offset=stored_offset,
        )
        print(f"  Saved lossy version to: {lossy_path}")

        # Copy paired mask (non-geometry change) and generate lossy by downsampling from copied full-res
        try:
            src_mask_full = os.path.join(directory, "extracted", scan_name, f"{source_base_for_mask}.nii.mask.gz")
            dst_mask_full = os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{edit_number}_{method_suffix}.nii.mask.gz")
            dst_mask_lossy = os.path.join(directory, "extracted", scan_name, f"{scan_name}_lossy_edit_{edit_number}_{method_suffix}.nii.mask.gz")

            if os.path.isfile(src_mask_full):
                atomic_copy(src_mask_full, dst_mask_full)
                print(f"  Copied full-res mask to: {dst_mask_full}")

                # Downsample copied full-res mask to create lossy mask
                resolution_factor = 2
                lc = scan_metadata.get('lossy_compression', None)
                if isinstance(lc, list) and len(lc) > 0:
                    try:
                        resolution_factor = int(lc[-1].get('resolution_factor', resolution_factor))
                    except Exception:
                        pass
                elif isinstance(lc, dict) and lc:
                    try:
                        resolution_factor = int(lc.get('resolution_factor', resolution_factor))
                    except Exception:
                        pass

                # load the lossy destination nifti image to get the affine
                lossy_nifti_img = nib.load(lossy_path)
                lossy_affine = lossy_nifti_img.affine

                mask_temp = dst_mask_full.replace('.nii.mask.gz', '_mask.nii.gz')
                lossy_temp = dst_mask_lossy.replace('.nii.mask.gz', '_mask.nii.gz')
                mask_img = load_nifti_readonly(dst_mask_full)
                mask_dtype = mask_img.get_data_dtype()
                # Round before astype to avoid truncating floats
                mask_arr = nifti_voxels(mask_img, mask_dtype, round_values=True)
                slices = [slice(None, None, resolution_factor) for _ in range(3)]
                lossy_mask = mask_arr[slices[0], slices[1], slices[2]].astype(mask_dtype, copy=False)
                atomic_nib_save(nib.Nifti1Image(lossy_mask, lossy_affine), dst_mask_lossy)
                print(f"  Generated lossy mask: {dst_mask_lossy}")
            else:
                print("  No source full-res mask found; skipping.")
        except Exception as me:
            print(f"  Error handling paired mask (histmatched): {me}")
        
        # Copy paired landmark files (non-geometry change) if they exist
        try:
            dest_landmark_base = f"{scan_name}_edit_{edit_number}_{method_suffix}"
            # Landmark schemes: copy every scheme's landmarks + distances (main keeps the
            # legacy names), else a custom scheme would lose its points on this edit.
            landmark_dir = os.path.join(directory, "extracted", scan_name)
            copy_landmark_files_all_schemes(directory, landmark_dir, source_base_for_mask, landmark_dir, dest_landmark_base)
        except Exception as le:
            print(f"  Error handling paired landmark files (histmatched): {le}")


    def match_histogram(self, directory, reference, method="histogram_match", percentile_low=2, percentile_high=99.5, onlyCurrentScan=False, selectedScan=None, flag_filter='off'):
        print(f"Starting histogram matching with reference: {reference}, method: {method}")
        
        # Load the reference and find scan names (existing logic)
        edit_number = 0
        while glob.glob(os.path.join(directory, "extracted", reference, f"{reference}_edit_{edit_number}_*.nii.gz")):
            edit_number += 1
        edit_number -= 1

        try:
            reference_metadata = load_extracted_scan_metadata(directory, reference)
        except (FileNotFoundError, json.JSONDecodeError):
            raise ValueError(f"Reference scan '{reference}' was not found.")
        if is_preserved_mesh_metadata(reference_metadata):
            raise ValueError(
                "Intensity Normalization requires a voxel-based reference. "
                "The selected reference is a preserved PLY mesh."
            )

        # Make a list of faulty files
        faulty_files = []
        for file in list_extracted_scan_names(directory, log_prefix="MatchHistogram"):
            if file != reference:
                json_path = os.path.join(directory, "extracted", file, f"{file}.json")
                with open(json_path, 'r') as jf:
                    metadata = json.load(jf)
                    if metadata.get('faulty', False):
                        faulty_files.append(file)
        
        # Find all unique scan names by listing subdirectories in extracted folder
        scan_names = [d for d in list_extracted_scan_names(directory) if d not in faulty_files]

        scan_names, skipped_preserved_meshes = partition_voxel_and_preserved_mesh_scans(directory, scan_names)
        if not scan_names:
            raise ValueError(voxel_only_all_meshes_message('Intensity Normalization'))

        scan_names.sort()
        
        # For percentile normalization, include the reference scan; for others, exclude it
        if method == "percentile_normalize":
            print(f"Percentile normalization: including reference {reference} in processing list")
        else:
            # Remove reference from the list of scans to process for other methods
            if reference in scan_names:
                scan_names.remove(reference)
        print(f"Found {len(scan_names)} scans to process: {scan_names}")

        # Filter to only current scan if requested
        if onlyCurrentScan and selectedScan:
            try:
                selected_metadata = load_extracted_scan_metadata(directory, selectedScan)
            except (FileNotFoundError, json.JSONDecodeError):
                raise ValueError(f"Selected scan '{selectedScan}' not found in scan list")
            if is_preserved_mesh_metadata(selected_metadata):
                raise ValueError(
                    f"Selected scan '{selectedScan}' is a preserved PLY mesh. "
                    "Intensity Normalization only works with voxel-based volumes."
                )
            if selectedScan in scan_names:
                scan_names = [selectedScan]
                print(f"Filtering to process only current scan: {selectedScan}")
            else:
                raise ValueError(f"Selected scan '{selectedScan}' not found in scan list")
        elif onlyCurrentScan and not selectedScan:
            raise ValueError("onlyCurrentScan flag set but no selectedScan provided")

        # Filter out already processed scans
        scans_to_remove = []
        for scan_name in scan_names:
            latest_edit = 0
            while len(glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*"))) > 0:
                latest_edit += 1
            latest_edit -= 1
            
            if latest_edit >= 0:
                for edit in range(0, latest_edit+1):
                    latest_edit_files = glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{edit}_*"))
                    if any("histmatched" in file for file in latest_edit_files):
                        print(f"Skipping {scan_name} as it's already histogram matched")
                        scans_to_remove.append(scan_name)
                        break

            # Remove from scan_names if it has elastic registration
            if has_elastic_registration(scan_name, directory):
                scans_to_remove.append(scan_name)
        
        for scan_name in scans_to_remove:
            if scan_name in scan_names:
                scan_names.remove(scan_name)
            else:
                print(f"Scan {scan_name} not found in scan_names")
        
        print(f"After filtering, {len(scan_names)} scans need histogram matching")

        flagged_set = load_flagged_subject_names(directory)
        scan_names = apply_flag_filter(scan_names, flagged_set, flag_filter)
        if not (onlyCurrentScan and selectedScan):
            scan_names = filter_out_linked_children(directory, scan_names)
        print(f"Match histogram flag filter: {flag_filter}, remaining scans: {len(scan_names)}")

        if not scan_names:
            raise ValueError(voxel_only_no_eligible_targets_message('Intensity Normalization'))
        if skipped_preserved_meshes:
            print(f"Skipping preserved mesh subjects for intensity normalization: {skipped_preserved_meshes}")

        # Initialize WebSocket progress tracking
        total_scans = len(scan_names)
        channel_layer = get_channel_layer()
        if channel_layer is not None and total_scans > 0:
            async_to_sync(channel_layer.group_send)(
                'progress_group',
                {
                    'type': 'send_progress',
                    'progress': 0,
                    'scan_name': reference,
                    'custom_message': f'Loading reference scan {reference} for histogram matching...',
                    'total': total_scans,
                    'current': 0,
                }
            )

        # Load the reference (only needed for non-percentile methods that use reference data)
        if method != "percentile_normalize":
            print(f"Loading reference scan from: {directory}/extracted/{reference}")
            if edit_number >= 0:
                reference_path = glob.glob(os.path.join(directory, "extracted", reference, f"{reference}_edit_{edit_number}_*.nii.gz"))[0]
            else:
                reference_path = os.path.join(directory, "extracted", reference, f"{reference}.nii.gz")
            reference_file = os.path.basename(reference_path)
            print(f"Using reference file: {reference_file}")
            reference_img = nib.load(reference_path)
            reference_original_dtype = reference_img.get_data_dtype()
            reference_data = nifti_voxels(reference_img, reference_original_dtype)
            
            reference_metadata['filename'] = reference_file
            reference_threshold = reference_metadata['threshold']
            print(f"Reference threshold: {reference_threshold}")
        else:
            # For percentile normalization, we don't need reference data, but we need reference metadata for saving
            reference_metadata['filename'] = f"Normalized (no reference)"  # Placeholder filename
            reference_data = None
            reference_img = None
            reference_threshold = None

        reference_metadata['intensity_norm_settings'] = {
            "method": method,
            "percentile_low": percentile_low,
            "percentile_high": percentile_high,
        }
        
        # Select and execute method
        if method == "histogram_match":
            self.match_histogram_full(directory, reference, scan_names, reference_data, reference_threshold, reference_metadata, total_scans, channel_layer)
        elif method == "peak_align":
            self.match_histogram_align_peaks(directory, reference, scan_names, reference_data, reference_threshold, reference_metadata, total_scans, channel_layer)
        elif method == "tissue_aware":
            self.match_histogram_tissue_aware(directory, reference, scan_names, reference_data, reference_threshold, reference_metadata, total_scans, channel_layer)
        elif method == "percentile_normalize":
            self.match_histogram_percentile_normalize(directory, reference, scan_names, reference_data, reference_threshold, reference_metadata, total_scans, channel_layer, percentile_low, percentile_high)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Final progress update
        if channel_layer is not None:
            async_to_sync(channel_layer.group_send)(
                'progress_group',
                {
                    'type': 'send_progress',
                    'progress': 1.0,
                    'scan_name': 'All scans',
                    'custom_message': f'Histogram matching completed for all scans using {method}',
                    'total': total_scans,
                    'current': total_scans,
                }
            )
        
        # Clean up reference data
        del reference_data, reference_img
        cleanup_memory()
        print("Histogram matching completed")

    def post(self, request):
        directory = request.data.get('directory')
        reference = request.data.get('reference')
        method = request.data.get('method', 'histogram_match')
        percentile_low = request.data.get('percentile_low', 2)
        # 99.5 rather than 98: percentiles count every voxel (air included), so on small
        # specimens the 98th percentile can land inside the brightest anatomy.
        percentile_high = request.data.get('percentile_high', 99.5)
        onlyCurrentScan = request.data.get('onlyCurrentScan', False)
        selectedScan = request.data.get('selectedScan', None)
        flag_filter = normalize_flag_filter_value(
            request.data.get('flagFilter', 'off') if request.data else 'off',
            only_current_scan=onlyCurrentScan,
        )
        print(f"Received histogram matching request. Directory: {directory}, Reference: {reference}, Method: {method}")
        if method == "percentile_normalize":
            print(f"Percentiles: {percentile_low}% - {percentile_high}%")
        if onlyCurrentScan and not selectedScan:
            return Response({"status": "error", "message": "onlyCurrentScan flag set but no selectedScan provided"}, status=400)
        try:
            self.match_histogram(directory, reference, method, percentile_low, percentile_high, onlyCurrentScan, selectedScan, flag_filter)
            return Response({"status": "success", "message": f"Histogram matching completed using {method}"})
        except ValueError as e:
            return Response({"status": "error", "message": str(e)}, status=400)

# For a batch of scans inside a directory, do cleanupMesh on the latest edit, and save the result in original and lossy formats
class BatchCleanupMeshView(APIView):
    # CRASH-SAFE PROTOCOL (see pipeline/crashSafety.py): every file this writes goes through
    # an atomic_* helper, so a crash never leaves a half-written file. Subject data written
    # here is covered by the transaction that the calling view or batch loop opens. Adding a
    # new derivative file? Use an atomic_* helper and keep it inside that transaction.
    def _apply_removal_mask_to_sibling(
        self,
        directory,
        sibling_name,
        removal_mask_path,
        mask_affine,
        threshold,
        cleanup_settings=None,
        source_name=None,
    ):
        """
        Apply a removal mask to a same-shape linked sibling scan.
        Returns dict with scan_name, status, and edit or reason.
        """
        # Skip if already has elastic registration
        if has_elastic_registration(sibling_name, directory):
            return {'scan_name': sibling_name, 'status': 'skipped', 'reason': 'elastic registration present'}
        
        # Find latest non-elastic edit
        latest_edit = 0
        while glob.glob(os.path.join(directory, "extracted", sibling_name, f"{sibling_name}_edit_{latest_edit}_*.nii.gz")):
            latest_edit += 1
        latest_edit -= 1
        
        if latest_edit >= 0:
            edit_files = glob.glob(os.path.join(directory, "extracted", sibling_name, f"{sibling_name}_edit_{latest_edit}_*.nii.gz"))
            if edit_files:
                edit_file = os.path.basename(edit_files[0])
                if 'elastic' in edit_file.lower():
                    return {'scan_name': sibling_name, 'status': 'skipped', 'reason': 'latest edit is elastic'}
                nifti_path = os.path.join(directory, "extracted", sibling_name, edit_file)
            else:
                nifti_path = os.path.join(directory, "extracted", sibling_name, f"{sibling_name}.nii.gz")
        else:
            nifti_path = os.path.join(directory, "extracted", sibling_name, f"{sibling_name}.nii.gz")
        
        # Load removal mask (read in place: the source file is never renamed)
        removal_mask = nifti_voxels(load_nifti_readonly(removal_mask_path), bool, round_values=True)
        
        # Load sibling nifti
        sibling_img = nib.load(nifti_path)
        sibling_dtype = sibling_img.get_data_dtype()
        sibling_data = nifti_voxels(sibling_img, sibling_dtype)
        
        # Check shape match
        if sibling_data.shape != removal_mask.shape:
            return {'scan_name': sibling_name, 'status': 'skipped', 'reason': f'shape mismatch: {sibling_data.shape} vs {removal_mask.shape}'}
        
        # Load sibling metadata to get threshold
        json_path = os.path.join(directory, "extracted", sibling_name, f"{sibling_name}.json")
        with open(json_path, 'r') as jf:
            sibling_metadata = json.load(jf)
        sibling_threshold = sibling_metadata.get('threshold', threshold)
        
        # Compute background value as mode below threshold (same logic as CleanupMeshView)
        vals = sibling_data[::2, ::2, ::2]
        thr = float(sibling_threshold)
        if np.issubdtype(sibling_dtype, np.integer) and sibling_dtype == np.uint8:
            low = 2
            thri = int(np.clip(thr, 0, 255))
            if thri <= low:
                background_value = 0
            else:
                mask_bg = (vals >= low) & (vals <= thri)
                if not np.any(mask_bg):
                    background_value = 0
                else:
                    sel = vals[mask_bg].astype(np.int16, copy=False)
                    hist = np.bincount(sel, minlength=256)
                    hist[:low] = 0
                    if thri + 1 < hist.size:
                        hist[thri + 1:] = 0
                    background_value = int(np.argmax(hist))
        elif np.issubdtype(sibling_dtype, np.integer) and sibling_dtype == np.uint16:
            low = 1000
            thri = int(np.clip(thr, 0, np.iinfo(np.uint16).max))
            if thri <= low:
                mask_bg = (vals > 0) & (vals < thri)
                background_value = int(round(float(np.mean(vals[mask_bg])))) if np.any(mask_bg) else 0
            else:
                edges = np.arange(low, thri + 500, 500, dtype=np.int64)
                if edges.size < 2:
                    edges = np.array([low, thri], dtype=np.int64)
                hist, _ = np.histogram(vals, bins=edges)
                if hist.size == 0 or hist.max() == 0:
                    mask_bg = (vals > 0) & (vals < thri)
                    background_value = int(round(float(np.mean(vals[mask_bg])))) if np.any(mask_bg) else 0
                else:
                    k = int(np.argmax(hist))
                    lo, hi = int(edges[k]), int(edges[min(k + 1, edges.size - 1)])
                    in_bin = vals[(vals >= lo) & (vals < hi)]
                    background_value = int(round(float(np.mean(in_bin)))) if in_bin.size > 0 else lo
        else:
            mask_bg = (vals > 0) & (vals < thr)
            background_value = int(round(float(np.mean(vals[mask_bg])))) if np.any(mask_bg) else 0
        
        background_value = np.array(background_value, dtype=sibling_dtype)
        
        # Apply removal mask to sibling
        sibling_data[removal_mask] = background_value
        
        # Find next edit number for sibling
        new_edit_number = 0
        while glob.glob(os.path.join(directory, "extracted", sibling_name, f"{sibling_name}_edit_{new_edit_number}_*.nii.gz")):
            new_edit_number += 1
        
        # Save cleaned sibling
        new_nifti = nib.Nifti1Image(sibling_data, sibling_img.affine)
        output_path = os.path.join(directory, "extracted", sibling_name, f"{sibling_name}_edit_{new_edit_number}_cleaned.nii.gz")
        atomic_nib_save(new_nifti, output_path)
        
        # Save lossy version
        RegistrationTools().save_as_lossy_nifti(
            sibling_data,
            sibling_metadata['voxel_size'],
            json_path,
            os.path.join(directory, "extracted", sibling_name, f"{sibling_name}_lossy_edit_{new_edit_number}_cleaned.nii.gz")
        )

        if isinstance(cleanup_settings, dict):
            try:
                write_subject_json_settings(
                    json_path, 'mesh_cleanup_settings', cleanup_settings, metadata=sibling_metadata
                )
                append_mesh_cleanup_history(
                    json_path, output_path, cleanup_settings, metadata=sibling_metadata,
                    origin='linked_replay', linked_source=source_name,
                )
            except Exception as meta_err:
                print(f"  Warning: could not save mesh_cleanup_settings for {sibling_name}: {meta_err}")
        
        # Copy paired mask if exists
        try:
            if latest_edit >= 0:
                source_base = os.path.basename(nifti_path).replace('.nii.gz', '')
            else:
                source_base = sibling_name
            src_mask_full = os.path.join(directory, "extracted", sibling_name, f"{source_base}.nii.mask.gz")
            if os.path.isfile(src_mask_full):
                dst_mask_full = os.path.join(directory, "extracted", sibling_name, f"{sibling_name}_edit_{new_edit_number}_cleaned.nii.mask.gz")
                atomic_copy(src_mask_full, dst_mask_full)
        except Exception as me:
            print(f"  Error copying paired mask for {sibling_name}: {me}")
        
        # Copy paired landmarks if exist
        try:
            if latest_edit >= 0:
                source_landmark_base = os.path.basename(nifti_path).replace('.nii.gz', '')
            else:
                source_landmark_base = sibling_name
            # Landmark schemes: copy every scheme's landmarks (landmarks only, as before),
            # else a custom scheme would lose its points on this edit.
            landmark_dir = os.path.join(directory, "extracted", sibling_name)
            copy_landmark_files_all_schemes(directory, landmark_dir, source_landmark_base, landmark_dir, f"{sibling_name}_edit_{new_edit_number}_cleaned",
                                            include_distances=False, log=False)
        except Exception as le:
            print(f"  Error copying landmarks for {sibling_name}: {le}")
        
        return {
            'scan_name': sibling_name,
            'status': 'success',
            'edit': f"{sibling_name}_lossy_edit_{new_edit_number}_cleaned.nii.gz"
        }
    
    def post(self, request):
        directory = request.data.get('directory')
        gaussian_blur = request.data.get('gaussian_blur', None)
        use_island_volume_threshold = bool(request.data.get('use_island_volume_threshold', False))
        min_island_volume_percent = _clamp_island_volume_percent(
            request.data.get('min_island_volume_percent', 1.0)
        )
        flag_filter = normalize_flag_filter_value(
            request.data.get('flagFilter', 'off') if request.data else 'off',
            only_current_scan=False,
        )
        # Linking is the opt-in: children skipped by the batch inherit the main's result.
        propagate_linked = bool(request.data.get('propagate_linked', True))
        # Beta (cleanMeshNecks.py): bridge cross-section in mm^2, turned into voxel faces per
        # scan from its voxel size (faces = area / voxel_size^2). 0 = off.
        try:
            neck_area_mm2 = max(0.0, float(request.data.get('neck_area_mm2', 0) or 0))
        except (TypeError, ValueError):
            neck_area_mm2 = 0.0
        try:
            neck_min_piece_percent = min(100.0, max(0.0, float(request.data.get('neck_min_piece_percent', 0) or 0)))
        except (TypeError, ValueError):
            neck_min_piece_percent = 0.0

        # Make a list of faulty files
        faulty_files = []
        for file in list_extracted_scan_names(directory, log_prefix="BatchCleanupMesh"):
            json_path = os.path.join(directory, "extracted", file, f"{file}.json")
            with open(json_path, 'r') as jf:
                metadata = json.load(jf)
                if metadata.get('faulty', False):
                    faulty_files.append(file)

        # Find all unique scan names by listing subdirectories in extracted folder
        scan_names = [d for d in list_extracted_scan_names(directory) if d not in faulty_files]
        
        # Remove voxel-based scans that have elastic registration; preserved meshes use PLY edits.
        elastic_scan_names = []
        for scan_name in scan_names:
            try:
                metadata = load_extracted_scan_metadata(directory, scan_name)
            except (FileNotFoundError, json.JSONDecodeError):
                continue
            if is_preserved_mesh_metadata(metadata):
                continue
            if has_elastic_registration(scan_name, directory):
                elastic_scan_names.append(scan_name)
        for scan_name in elastic_scan_names:
            if scan_name in scan_names:
                scan_names.remove(scan_name)

        # Order scan names alphabetically
        scan_names.sort()

        flagged_set = load_flagged_subject_names(directory)
        scan_names = apply_flag_filter(scan_names, flagged_set, flag_filter)
        scan_names = filter_out_linked_children(directory, scan_names)
        print(f"Batch cleanup mesh flag filter: {flag_filter}, remaining scans: {len(scan_names)}")
        
        if not scan_names:
            return Response({
                'message': 'No eligible scans found for batch cleanup',
                'results': [],
            }, status=status.HTTP_400_BAD_REQUEST)
        
        # Initialize WebSocket progress tracking
        total_scans = len(scan_names)
        channel_layer = get_channel_layer()
        if channel_layer is not None and total_scans > 0:
            print("Sending progress update")
            async_to_sync(channel_layer.group_send)(
                'progress_group',
                {
                    'type': 'send_progress',
                    'progress': 0,
                    'scan_name': scan_names[0] if scan_names else "",
                    'custom_message': 'Starting batch cleanup of all scans...',
                    'total': total_scans,
                    'current': 0,
                }
            )
        
        cleanup_mesh_view = CleanupMeshView()
        preserved_mesh_cleanup_view = ApplyMeshCleanupView()
        voxel_cleanup_settings = build_mesh_cleanup_settings(
            use_island_volume_threshold=use_island_volume_threshold,
            min_island_volume_percent=min_island_volume_percent,
            gaussian_blur=gaussian_blur,
            geometry='voxel',
        )
        
        # Process each scan
        results = []
        for idx, scan_name in enumerate(scan_names):
            try:
                # CRASH-SAFE PROTOCOL (see pipeline/crashSafety.py): everything written for this
                # subject is one transaction. A crash or an exception rolls back only this subject;
                # the subjects already finished stay done. New derivative files go inside this
                # block, written with the atomic_* helpers.
                with subject_transaction(directory, scan_name, 'batch_cleanup_mesh', linked=propagate_linked):
                    json_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}.json")
                    with open(json_path, 'r') as jf:
                        json_metadata = json.load(jf)
                    is_preserved_mesh = is_preserved_mesh_metadata(json_metadata)

                    # Send progress update
                    if channel_layer is not None:
                        progress = ((idx) / total_scans)
                        cleanup_label = "preserved mesh" if is_preserved_mesh else "voxel mesh"
                        async_to_sync(channel_layer.group_send)(
                            'progress_group',
                            {
                                'type': 'send_progress',
                                'progress': progress,
                                'scan_name': scan_name,
                                'custom_message': f'Cleaning up {cleanup_label} for {scan_name}...',
                                'total': total_scans,
                                'current': idx + 1,
                            }
                        )

                    if is_preserved_mesh:
                        mesh_result = preserved_mesh_cleanup_view.cleanup_preserved_mesh(
                            directory,
                            scan_name,
                            edit="latest",
                            use_island_volume_threshold=use_island_volume_threshold,
                            min_island_volume_percent=min_island_volume_percent,
                        )
                        results.append({
                            'scan_name': scan_name,
                            'mode': 'preserved_mesh',
                            **mesh_result,
                        })
                        cleanup_memory()
                        continue

                    # Find the latest edit for this voxel-based scan
                    latest_edit = 0
                    while glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.gz")):
                        latest_edit += 1
                    latest_edit -= 1
                
                    # Determine the file to process
                    if latest_edit >= 0:
                        edit_files = glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.gz"))
                        if edit_files:
                            edit_file = os.path.basename(edit_files[0])
                        else:
                            edit_file = None
                    else:
                        edit_file = None

                    # If edit file is elastic, skip
                    if edit_file and 'elastic' in edit_file.lower():
                        print(f"Skipping {scan_name} - elastic registration detected")
                        results.append({
                            'scan_name': scan_name,
                            'status': 'skipped',
                            'mode': 'voxel',
                            'message': 'Elastic registration detected, skipping cleanup'
                        })
                        continue

                    # If latest edit is already cleaned, skip
                    if edit_file and 'cleaned' in edit_file.lower():
                        print(f"Skipping {scan_name} - latest edit is already cleaned")
                        results.append({
                            'scan_name': scan_name,
                            'status': 'skipped',
                            'mode': 'voxel',
                            'message': 'Latest edit is already cleaned'
                        })
                        continue
                
                    # Get threshold from json metadata
                    threshold = json_metadata.get('threshold')
                
                    # Get the 3D nifti file and load it into a numpy array
                    if edit_file is None:
                        nifti_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}.nii.gz")
                    else:
                        nifti_path = os.path.join(directory, "extracted", scan_name, edit_file)
                
                    print(f"Processing voxel scan {scan_name} with file {nifti_path}")
                
                    # Load the nifti file
                    nifti_img = nib.load(nifti_path)
                    original_dtype = nifti_img.get_data_dtype()
                    nifti_data = nifti_voxels(nifti_img, original_dtype)
                
                    # Neck area in voxel faces for this scan's voxel size (beta, 0 = off).
                    scan_neck_area = 0.0
                    if neck_area_mm2 > 0:
                        try:
                            scan_voxel_size = float(json_metadata.get('voxel_size') or 0)
                            if scan_voxel_size > 0:
                                scan_neck_area = min(
                                    neck_area_mm2 / (scan_voxel_size * scan_voxel_size), float(MAX_NECK_AREA)
                                )
                        except (TypeError, ValueError):
                            scan_neck_area = 0.0
                    scan_neck_settings = build_mesh_cleanup_settings(
                        geometry='voxel',
                        neck_area_voxels=scan_neck_area,
                        neck_min_piece_percent=neck_min_piece_percent,
                        voxel_size=json_metadata.get('voxel_size'),
                    )
                    scan_neck_settings = {
                        k: v for k, v in scan_neck_settings.items()
                        if k in ('neck_area_voxels', 'neck_area_mm2', 'neck_min_piece_percent')
                    }

                    # Clean the mesh and check if cleanup was actually performed
                    cleaned_data, cleanup_performed, removal_mask, cleanup_outcome = cleanup_mesh_view.clean_mesh(
                        nifti_data,
                        threshold,
                        original_dtype,
                        gaussian_blur,
                        use_island_volume_threshold=use_island_volume_threshold,
                        min_island_volume_percent=min_island_volume_percent,
                        neck_area=scan_neck_area,
                        neck_min_piece_percent=neck_min_piece_percent,
                    )

                    source_edit_name = edit_file if edit_file else f"{scan_name}.nii.gz"
                
                    if not cleanup_performed:
                        print(f"Skipping {scan_name} - no islands removed, no cleanup needed")
                        try:
                            noop_settings = build_mesh_cleanup_settings(
                                use_island_volume_threshold=use_island_volume_threshold,
                                min_island_volume_percent=min_island_volume_percent,
                                gaussian_blur=gaussian_blur,
                                geometry='voxel',
                                cleanup_performed=False,
                                reason=(cleanup_outcome or {}).get('reason') or 'no_disconnected_components',
                                source_edit=source_edit_name,
                                components_found=(cleanup_outcome or {}).get('components_found'),
                            )
                            noop_settings.update(scan_neck_settings)
                            write_subject_json_settings(
                                json_path, 'mesh_cleanup_settings', noop_settings, metadata=json_metadata
                            )
                        except Exception as meta_err:
                            print(f"Warning: could not save mesh_cleanup_settings (no-op) for {scan_name}: {meta_err}")
                        results.append({
                            'scan_name': scan_name,
                            'status': 'skipped',
                            'mode': 'voxel',
                            'message': 'No islands removed, no cleanup needed',
                            'cleanup_performed': False,
                            'reason': (cleanup_outcome or {}).get('reason'),
                            'components_found': (cleanup_outcome or {}).get('components_found'),
                            'source_edit': source_edit_name,
                        })
                    
                        # Clean up memory after each scan
                        cleanup_memory()
                        continue
                
                    # Update progress message for actual file saving
                    if channel_layer is not None:
                        progress = ((idx) / total_scans)
                        async_to_sync(channel_layer.group_send)(
                            'progress_group',
                            {
                                'type': 'send_progress',
                                'progress': progress,
                                'scan_name': scan_name,
                                'custom_message': f'Saving cleaned mesh for {scan_name}...',
                                'total': total_scans,
                                'current': idx + 1,
                            }
                        )
                
                    # Create new nifti image with cleaned data
                    new_nifti = nib.Nifti1Image(cleaned_data, nifti_img.affine)
                
                    # Find the next edit number
                    edit_number = 0
                    while glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{edit_number}_*.nii.gz")):
                        edit_number += 1
                
                    # Save the cleaned image
                    output_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{edit_number}_cleaned.nii.gz")
                    atomic_nib_save(new_nifti, output_path)
                
                    # Generate the lossy version
                    RegistrationTools().save_as_lossy_nifti(
                        cleaned_data, 
                        json_metadata['voxel_size'], 
                        os.path.join(directory, "extracted", scan_name, f"{scan_name}.json"),
                        os.path.join(directory, "extracted", scan_name, f"{scan_name}_lossy_edit_{edit_number}_cleaned.nii.gz")
                    )

                    try:
                        performed_settings = {
                            **voxel_cleanup_settings,
                            **scan_neck_settings,
                            'cleanup_performed': True,
                            'reason': (cleanup_outcome or {}).get('reason') or 'components_removed',
                            'source_edit': os.path.basename(str(source_edit_name)),
                        }
                        if (cleanup_outcome or {}).get('components_found') is not None:
                            performed_settings['components_found'] = int(cleanup_outcome['components_found'])
                        write_subject_json_settings(
                            json_path, 'mesh_cleanup_settings', performed_settings, metadata=json_metadata
                        )
                        append_mesh_cleanup_history(
                            json_path, output_path, performed_settings, metadata=json_metadata, origin='batch'
                        )
                    except Exception as meta_err:
                        print(f"Warning: could not save mesh_cleanup_settings for {scan_name}: {meta_err}")

                    # Removal mask hand-off for same-shape linked children (deleted again right
                    # after the propagation below; only written when propagating).
                    removal_mask_path = None
                    if removal_mask is not None and propagate_linked:
                        removal_mask_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{edit_number}_cleaned.nii.removal_mask.gz")
                        atomic_nib_save(nib.Nifti1Image(removal_mask.astype(np.uint8), nifti_img.affine), removal_mask_path)
                        print(f"Saved removal mask for linked propagation: {removal_mask_path}")

                    # Copy paired mask (non-geometry change) and generate lossy by downsampling from copied full-res
                    try:
                        if latest_edit >= 0:
                            source_base = os.path.basename(nifti_path).replace('.nii.gz', '')
                        else:
                            source_base = scan_name
                    
                        src_mask_full = os.path.join(directory, "extracted", scan_name, f"{source_base}.nii.mask.gz")
                        dst_mask_full = os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{edit_number}_cleaned.nii.mask.gz")
                        dst_mask_lossy = os.path.join(directory, "extracted", scan_name, f"{scan_name}_lossy_edit_{edit_number}_cleaned.nii.mask.gz")
                        dst_nifti_lossy = os.path.join(directory, "extracted", scan_name, f"{scan_name}_lossy_edit_{edit_number}_cleaned.nii.gz")

                        if os.path.isfile(src_mask_full):
                            atomic_copy(src_mask_full, dst_mask_full)
                            print(f"Copied full-res mask to: {dst_mask_full}")

                            # Downsample copied full-res mask to create lossy mask
                            resolution_factor = 2
                            lc = json_metadata.get('lossy_compression', None)
                            if isinstance(lc, list) and len(lc) > 0:
                                try:
                                    resolution_factor = int(lc[-1].get('resolution_factor', resolution_factor))
                                except Exception:
                                    pass
                            elif isinstance(lc, dict) and lc:
                                try:
                                    resolution_factor = int(lc.get('resolution_factor', resolution_factor))
                                except Exception:
                                    pass

                            # load the lossy destination nifti image to get the affine
                            lossy_nifti_img = nib.load(dst_nifti_lossy)
                            lossy_affine = lossy_nifti_img.affine

                            mask_temp = dst_mask_full.replace('.nii.mask.gz', '_mask.nii.gz')
                            lossy_temp = dst_mask_lossy.replace('.nii.mask.gz', '_mask.nii.gz')
                            mask_img = load_nifti_readonly(dst_mask_full)
                            mask_dtype = mask_img.get_data_dtype()
                            # Round before astype to avoid truncating floats
                            mask_arr = nifti_voxels(mask_img, mask_dtype, round_values=True)
                            slices = [slice(None, None, resolution_factor) for _ in range(3)]
                            lossy_mask = mask_arr[slices[0], slices[1], slices[2]].astype(mask_dtype, copy=False)
                            atomic_nib_save(nib.Nifti1Image(lossy_mask, lossy_affine), dst_mask_lossy)
                            print(f"Generated lossy mask: {dst_mask_lossy}")
                        else:
                            print("No source full-res mask found; skipping.")
                    except Exception as me:
                        print(f"Error handling paired mask (batch cleaned): {me}")
                
                    # Copy paired landmark files (non-geometry change) if they exist
                    try:
                        if latest_edit >= 0:
                            source_landmark_base = os.path.basename(nifti_path).replace('.nii.gz', '')
                        else:
                            source_landmark_base = scan_name
                    
                        dest_landmark_base = f"{scan_name}_edit_{edit_number}_cleaned"
                        # Landmark schemes: copy every scheme's landmarks + distances (main keeps the
                        # legacy names), else a custom scheme would lose its points on this edit.
                        landmark_dir = os.path.join(directory, "extracted", scan_name)
                        copy_landmark_files_all_schemes(directory, landmark_dir, source_landmark_base, landmark_dir, dest_landmark_base)
                    except Exception as le:
                        print(f"Error handling paired landmark files (batch cleaned): {le}")
                
                    # Propagate cleanup removal mask to same-shape linked children if requested
                    linked_propagation = []
                    if propagate_linked and removal_mask_path and os.path.isfile(removal_mask_path):
                        try:
                            siblings, err = get_same_shape_siblings(directory, scan_name)
                            if err:
                                print(f"Could not get same-shape siblings for {scan_name}: {err}")
                            elif siblings:
                                print(f"Propagating cleanup removal mask from {scan_name} to {len(siblings)} same-shape linked children")
                                # Linked sync + provenance (linkedScans.py), as for remove background.
                                cleanup_op, cleanup_source = linked_op_for_edit(
                                    directory, scan_name, f"{scan_name}_edit_{edit_number}_cleaned", 'cleaned'
                                )
                                for sibling_name in siblings:
                                    try:
                                        sync_reason = check_linked_edit_in_sync(
                                            directory, scan_name, cleanup_source, sibling_name, None
                                        )
                                        if sync_reason:
                                            linked_propagation.append({'scan_name': sibling_name, 'status': 'skipped', 'reason': sync_reason})
                                            print(f"  Skipped cleanup for {sibling_name}: {sync_reason}")
                                            continue
                                        sib_top_before = latest_edit_stem_any(directory, sibling_name)
                                        sibling_result = self._apply_removal_mask_to_sibling(
                                            directory,
                                            sibling_name,
                                            removal_mask_path,
                                            nifti_img.affine,
                                            threshold,
                                            cleanup_settings={**voxel_cleanup_settings, **scan_neck_settings},
                                            source_name=scan_name,
                                        )
                                        sib_top_after = latest_edit_stem_any(directory, sibling_name)
                                        if cleanup_op and sib_top_after != sib_top_before:
                                            record_linked_edit_op(directory, sibling_name, sib_top_after, cleanup_op)
                                        linked_propagation.append(sibling_result)
                                        print(f"  Propagated cleanup to {sibling_name}: {sibling_result['status']}")
                                    except Exception as sib_err:
                                        print(f"  Failed to propagate cleanup to {sibling_name}: {sib_err}")
                                        linked_propagation.append({'scan_name': sibling_name, 'status': 'error', 'reason': str(sib_err)})
                            else:
                                print(f"No same-shape linked children found for {scan_name}")
                        except Exception as prop_err:
                            print(f"Error during linked propagation for {scan_name}: {prop_err}")
                    if removal_mask_path and os.path.isfile(removal_mask_path):
                        tracked_remove(removal_mask_path)  # hand-off only; never kept as a derivative
                
                    result_entry = {
                        'scan_name': scan_name,
                        'status': 'success',
                        'mode': 'voxel',
                        'edit': f"{scan_name}_lossy_edit_{edit_number}_cleaned.nii.gz"
                    }
                    if linked_propagation:
                        result_entry['linked_propagation'] = linked_propagation
                    results.append(result_entry)
                
                    print(f"Successfully cleaned {scan_name}")
                
                    # Clean up memory after each scan
                    cleanup_memory()
                
            except Exception as e:
                print(f"Error processing {scan_name}: {str(e)}")
                results.append({
                    'scan_name': scan_name,
                    'status': 'error',
                    'message': str(e)
                })
        
        # Send final progress update
        if channel_layer is not None:
            async_to_sync(channel_layer.group_send)(
                'progress_group',
                {
                    'type': 'send_progress',
                    'progress': 1.0,
                    'scan_name': "All scans",
                    'custom_message': 'Batch cleanup completed',
                    'total': total_scans,
                    'current': total_scans,
                }
            )
        
        return Response({
            'message': 'Batch cleanup completed',
            'results': results
        }, status=status.HTTP_200_OK)


def _n4_resource_tier():
    """Resource tier of N4 bias correction for the "Optimized" progress capsule.

    N4 runs one scan at a time with ITK's threads on every logical core
    (ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS, set at import above). Measured 2026-12-03
    (ANTsPy 0.6.3, 4 cores, 160^3): one N4 used ~3.1 of 4 cores, and four scans side by
    side in threads took the same total time as one after another, so a batch gains
    nothing from running scans at once. Splitting the cores between scans would also
    change the result: N4's B-spline fit sums per thread, and 1 vs 4 ITK threads gave
    outputs up to ~0.01 apart. Keeping all threads on one scan keeps results identical to
    before. The full-res save is compressed on several cores (parallelGzip).
    """
    try:
        threads = int(os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "") or 0)
    except ValueError:
        threads = 0
    threads = threads or (os.cpu_count() or 1)
    if threads <= 1:
        return {'level': 'limited', 'reason': "1 scan at a time, N4 on 1 CPU core"}
    return {'level': 'generous',
            'reason': f"1 scan at a time, N4 threaded on {threads} cores, multi-core save"}


class N4BiasCorrectionView(APIView):
    def post(self, request):
        directory = request.data.get('directory')
        filename = request.data.get('filename')
        flag_filter = normalize_flag_filter_value(
            request.data.get('flagFilter', 'off') if request.data else 'off',
            only_current_scan=(filename is not None),
        )
        parameters = request.data.get('parameters', {})
        try:
            self.n4_bias_correction(directory, filename, flag_filter=flag_filter, params=parameters)
        except ValueError as e:
            return Response({"status": "error", "message": str(e)}, status=status.HTTP_400_BAD_REQUEST)
        return Response({"status": "success", "message": "N4 bias correction completed"})

    def n4_bias_correction(self, directory, filename=None, flag_filter='off', params=None):
        """
        Apply N4 bias correction to the latest edit of every subject in the directory. If a filename is provided, only apply to that scan.
        
        Args:
            directory (str): Path to the main directory containing extracted scans
            flag_filter (str): For directory batch only: ``off`` | ``exclude`` (skip flagged) | ``only`` (flagged only). Ignored when ``filename`` is set.
        """

        if filename is not None:
            try:
                selected_metadata = load_extracted_scan_metadata(directory, filename)
            except (FileNotFoundError, json.JSONDecodeError):
                raise ValueError(f"Selected scan '{filename}' was not found.")
            if is_preserved_mesh_metadata(selected_metadata):
                raise ValueError(
                    f"Selected scan '{filename}' is a preserved PLY mesh. "
                    "N4 bias correction only works with voxel-based volumes."
                )
            scan_names = [filename]
        else:
            # Make a list of faulty files
            faulty_files = []
            for file in list_extracted_scan_names(directory, log_prefix="N4BiasCorrection"):
                json_path = os.path.join(directory, "extracted", file, f"{file}.json")
                with open(json_path, 'r') as jf:
                    metadata = json.load(jf)
                    if metadata.get('faulty', False):
                        faulty_files.append(file)

            # Find all unique scan names by listing subdirectories in extracted folder
            scan_names = [d for d in list_extracted_scan_names(directory) if d not in faulty_files]
            
            # Order scan names alphabetically
            scan_names.sort()

            scan_names, skipped_preserved_meshes = partition_voxel_and_preserved_mesh_scans(directory, scan_names)
            if not scan_names:
                raise ValueError(voxel_only_all_meshes_message('N4 bias correction'))

            # Remove any scans that are already corrected (n4 or legacy n3 output filenames)
            scan_names = [scan_name for scan_name in scan_names if not has_bias_correction_output(directory, scan_name)]

            # Completed = latest edit is elastic (has_elastic_registration);
            scan_names = [s for s in scan_names if not has_elastic_registration(s, directory)]

            flagged_set = load_flagged_subject_names(directory)
            scan_names = apply_flag_filter(scan_names, flagged_set, flag_filter)
            scan_names = filter_out_linked_children(directory, scan_names)
            print(f"N4 bias correction flag filter: {flag_filter}, remaining scans: {len(scan_names)}")

            if not scan_names:
                raise ValueError(voxel_only_no_eligible_targets_message('N4 bias correction'))
            if skipped_preserved_meshes:
                print(f"Skipping preserved mesh subjects for N4 bias correction: {skipped_preserved_meshes}")

        # Initialize WebSocket progress tracking (also for a single scan, so its progress
        # bar shows the scan and the "Optimized" capsule like the batch does).
        total_scans = len(scan_names)
        channel_layer = get_channel_layer()
        resource_tier = _n4_resource_tier()
        print(f"N4 bias correction: {resource_tier['reason']} [{resource_tier['level']}]")
        if channel_layer is not None and total_scans > 0:
            print("Sending progress update")
            async_to_sync(channel_layer.group_send)(
                'progress_group',
                {
                    'type': 'send_progress',
                    'progress': 0,
                    'scan_name': scan_names[0] if scan_names else "",
                    'custom_message': ('Starting N4 bias correction for all scans...' if filename is None
                                       else f'Starting N4 bias correction for {filename}...'),
                    'total': total_scans,
                    'current': 0,
                    'resource_tier': dict(resource_tier),
                }
            )
        
        processed_scans = []
        # Process each scan
        for idx, scan_name in enumerate(scan_names):
            try:
                # Find the latest edit for this scan
                # CRASH-SAFE PROTOCOL (see pipeline/crashSafety.py): everything written for this
                # subject is one transaction. A crash or an exception rolls back only this subject;
                # the subjects already finished stay done. New derivative files go inside this
                # block, written with the atomic_* helpers.
                with subject_transaction(directory, scan_name, 'n4_bias_correction'):
                    latest_edit = 0
                    while glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.gz")):
                        latest_edit += 1
                    latest_edit -= 1
                
                    # Send progress update
                    if channel_layer is not None:
                        progress = ((idx) / total_scans)
                        async_to_sync(channel_layer.group_send)(
                            'progress_group',
                            {
                                'type': 'send_progress',
                                'progress': progress,
                                'scan_name': scan_name,
                                'custom_message': f'Applying N4 bias correction to {scan_name}...',
                                'total': total_scans,
                                'current': idx + 1,
                                'resource_tier': dict(resource_tier),
                            }
                        )
                
                    # Determine the file to process
                    if latest_edit >= 0:
                        edit_files = glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.gz"))
                        if edit_files:
                            edit_file = os.path.basename(edit_files[0])
                            nifti_path = os.path.join(directory, "extracted", scan_name, edit_file)
                        else:
                            nifti_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}.nii.gz")
                    else:
                        nifti_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}.nii.gz")
                
                    print(f"Processing {scan_name} with file {nifti_path}")
                
                    # Load the nifti file
                    nifti_img = nib.load(nifti_path)
                    original_dtype = nifti_img.get_data_dtype()
                    # float32 for ANTs, passed without keeping a name so correct() can release
                    # it once ANTs holds its own copy (same values, 4 bytes per voxel less).
                    # Apply N4 bias correction
                    corrected_data = self.correct(nifti_voxels(nifti_img, np.float32), params)
                    print(f"Corrected data shape: {corrected_data.shape}")
                
                
                    # Convert back to original data type
                    # In-place clip: same values as np.clip(...) into a new float32 array.
                    np.clip(corrected_data, np.iinfo(original_dtype).min, np.iinfo(original_dtype).max, out=corrected_data)
                    corrected_data = corrected_data.astype(original_dtype)
                
                    # Create new nifti image with corrected data
                    new_nifti = nib.Nifti1Image(corrected_data, nifti_img.affine)
                
                    # Find the next edit number
                    edit_number = 0
                    while glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{edit_number}_*.nii.gz")):
                        edit_number += 1
                
                                    # Save the corrected image
                    output_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{edit_number}_n4corrected.nii.gz")
                    # Compressed on several cores; decompresses to the same bytes as nib.save.
                    atomic_nib_save_parallel(new_nifti, output_path)
                
                    # Load the metadata JSON
                    json_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}.json")
                    with open(json_path, 'r') as jf:
                        json_metadata = json.load(jf)
                    json_metadata['n4_bias_settings'] = build_n4_bias_settings(params)
                    atomic_write_json(json_path, json_metadata, indent=4)
                
                    # Generate the lossy version
                    RegistrationTools().save_as_lossy_nifti(
                        corrected_data, 
                        json_metadata['voxel_size'], 
                        json_path,
                        os.path.join(directory, "extracted", scan_name, f"{scan_name}_lossy_edit_{edit_number}_n4corrected.nii.gz")
                    )
                
                    print(f"Successfully applied N4 bias correction to {scan_name}")
                    processed_scans.append(scan_name)

                    # Copy paired mask (non-geometry change) and generate lossy by downsampling from copied full-res
                    try:
                        # Determine source base used as input
                        if latest_edit >= 0:
                            source_path = glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.gz"))[0]
                            source_base = os.path.basename(source_path).replace('.nii.gz', '')
                        else:
                            source_base = scan_name

                        src_mask_full = os.path.join(directory, "extracted", scan_name, f"{source_base}.nii.mask.gz")

                        dst_mask_full = os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{edit_number}_n4corrected.nii.mask.gz")
                        dst_mask_lossy = os.path.join(directory, "extracted", scan_name, f"{scan_name}_lossy_edit_{edit_number}_n4corrected.nii.mask.gz")
                        dst_nifti_lossy = os.path.join(directory, "extracted", scan_name, f"{scan_name}_lossy_edit_{edit_number}_n4corrected.nii.gz")

                        if os.path.isfile(src_mask_full):
                            atomic_copy(src_mask_full, dst_mask_full)
                            print(f"Copied full-res mask to: {dst_mask_full}")

                            # Downsample copied full-res mask to create lossy mask
                            resolution_factor = 2
                            lc = json_metadata.get('lossy_compression', None)
                            if isinstance(lc, list) and len(lc) > 0:
                                try:
                                    resolution_factor = int(lc[-1].get('resolution_factor', resolution_factor))
                                except Exception:
                                    pass
                            elif isinstance(lc, dict) and lc:
                                try:
                                    resolution_factor = int(lc.get('resolution_factor', resolution_factor))
                                except Exception:
                                    pass

                            # load the lossy destination nifti image to get the affine
                            lossy_nifti_img = nib.load(dst_nifti_lossy)
                            lossy_affine = lossy_nifti_img.affine

                            mask_temp = dst_mask_full.replace('.nii.mask.gz', '_mask.nii.gz')
                            lossy_temp = dst_mask_lossy.replace('.nii.mask.gz', '_mask.nii.gz')
                            mask_img = load_nifti_readonly(dst_mask_full)
                            mask_dtype = mask_img.get_data_dtype()
                            # Round before astype to avoid truncating floats
                            mask_arr = nifti_voxels(mask_img, mask_dtype, round_values=True)
                            slices = [slice(None, None, resolution_factor) for _ in range(3)]
                            lossy_mask = mask_arr[slices[0], slices[1], slices[2]].astype(mask_dtype, copy=False)
                            atomic_nib_save(nib.Nifti1Image(lossy_mask, lossy_affine), dst_mask_lossy)
                            print(f"Generated lossy mask: {dst_mask_lossy}")
                        else:
                            print("No source full-res mask found; skipping.")
                    except Exception as me:
                        print(f"Error handling paired mask (N4): {me}")
                
                    # Copy paired landmark files (non-geometry change) if they exist
                    try:
                        if latest_edit >= 0:
                            source_landmark_base = os.path.basename(nifti_path).replace('.nii.gz', '')
                        else:
                            source_landmark_base = scan_name
                    
                        dest_landmark_base = f"{scan_name}_edit_{edit_number}_n4corrected"
                        # Landmark schemes: copy every scheme's landmarks + distances (main keeps the
                        # legacy names), else a custom scheme would lose its points on this edit.
                        landmark_dir = os.path.join(directory, "extracted", scan_name)
                        copy_landmark_files_all_schemes(directory, landmark_dir, source_landmark_base, landmark_dir, dest_landmark_base)
                    except Exception as le:
                        print(f"Error handling paired landmark files (N4): {le}")

            except Exception as e:
                print(f"Error processing {scan_name}: {str(e)}")
        
        # Send final progress update
        if channel_layer is not None:
            async_to_sync(channel_layer.group_send)(
                'progress_group',
                {
                    'type': 'send_progress',
                    'progress': 1.0,
                    'scan_name': "All scans" if filename is None else filename,
                    'custom_message': 'N4 bias correction completed',
                    'total': total_scans,
                    'current': total_scans,
                    'resource_tier': dict(resource_tier),
                }
            )

    def correct(self, image_array, params=None):
        if params is None:
            params = {}
            
        shrink_factor = int(params.get('shrink_factor', 4))
        convergence_iters = int(params.get('convergence_iters', 50))
        convergence_tol_exp = int(params.get('convergence_tol_exp', 7))
        spline_param = int(params.get('spline_param', 200))

        convergence_tol = 10 ** (-convergence_tol_exp)

        image_ants = ants.from_numpy(image_array)
        # ANTs copied the voxels; drop our float32 array (the caller keeps no reference).
        image_array = None
        corrected_ants = ants.n4_bias_field_correction(
            image_ants,
            shrink_factor=shrink_factor,
            convergence={'iters': [convergence_iters] * 4, 'tol': convergence_tol},
            spline_param=spline_param,
            verbose=True           
        )
        image_ants = None
        corrected_array = corrected_ants.numpy()
        return corrected_array


# Backward compatibility (older code / bookmarks may still reference N3)
N3BiasCorrectionView = N4BiasCorrectionView


class SaveBackgroundValuesView(APIView):
    def post(self, request):
        print("Saving background values and applying background correction")
        directory = request.data.get('directory')
        values = request.data.get('values', {})
        
        if not directory or not values:
            return Response({
                'status': 'error', 
                'message': 'Directory and values are required'
            }, status=status.HTTP_400_BAD_REQUEST)
        
        # Filter out scans that don't have background values to update
        scans_to_process = {k: v for k, v in values.items() if 'background' in v}

        if not scans_to_process:
            return Response({
                'status': 'error', 
                'message': 'No background values provided'
            }, status=status.HTTP_400_BAD_REQUEST)
        
        updated_scans = []
        errors = []
    
        
        for idx, (scan_name, scan_values) in enumerate(scans_to_process.items()):            
            try:
                # If the background value is 0, then skip
                # CRASH-SAFE PROTOCOL (see pipeline/crashSafety.py): everything written for this
                # subject is one transaction. A crash or an exception rolls back only this subject;
                # the subjects already finished stay done. New derivative files go inside this
                # block, written with the atomic_* helpers.
                with subject_transaction(directory, scan_name, 'save_background_values'):
                    if scan_values['background'] == 0:
                        continue

                    # Find the latest edit for this scan
                    latest_edit = 0
                    while glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.gz")):
                        latest_edit += 1
                    latest_edit -= 1
                
                    # Load the scan data path
                    if latest_edit >= 0:
                        scan_path = glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.gz"))[0]
                    else:
                        scan_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}.nii.gz")
                
                    # Load the scan data
                    nifti_img = nib.load(scan_path)
                    original_dtype = nifti_img.get_data_dtype()
                    scan_data = nifti_voxels(nifti_img, original_dtype)
                
                    # Apply background correction using the HomogenizeBackgroundView method
                    background_value = float(scan_values['background'])
                    homogenizer = HomogenizeBackgroundView()
                    corrected_data = homogenizer._homogenize_background(scan_data, background_value)
                
                    # Save the corrected data
                    new_edit_number = latest_edit + 1
                    output_path = os.path.join(directory, "extracted", scan_name, 
                                              f"{scan_name}_edit_{new_edit_number}_backfixed.nii.gz")
                    output_path_lossy = os.path.join(directory, "extracted", scan_name, 
                                              f"{scan_name}_lossy_edit_{new_edit_number}_backfixed.nii.gz")
                
                    # Save the corrected data with the original data type
                    new_img = nib.Nifti1Image(corrected_data.astype(original_dtype), nifti_img.affine, nifti_img.header)
                    atomic_nib_save(new_img, output_path)
                
                    # Update threshold in metadata (subtract the background shift)
                    json_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}.json")
                    with open(json_path, 'r') as jf:
                        scan_metadata = json.load(jf)

                    from .rigidAlignment import (
                        normalize_threshold_edit_stem,
                        snapshot_previous_edit_threshold,
                        append_background_offset_history,
                    )
                    previous_stem = (
                        normalize_threshold_edit_stem(os.path.basename(scan_path), scan_name)
                        if latest_edit >= 0
                        else scan_name
                    )
                    # scan_dir given: pin every older edit so the shifted threshold
                    # below reaches only the new backfixed edit (per-edit thresholds).
                    snapshot_previous_edit_threshold(
                        scan_metadata,
                        previous_stem,
                        scan_dir=os.path.join(directory, "extracted", scan_name),
                        scan_name=scan_name,
                    )
                    applied_shift = int(background_value)
                    scan_metadata['threshold'] = scan_metadata['threshold'] - applied_shift
                    scan_metadata['backfixed_shift'] = applied_shift
                    scan_metadata['background_offset_settings'] = {
                        'mode': 'manual_per_scan',
                        'shift': applied_shift,
                    }
                    append_background_offset_history(
                        scan_metadata,
                        f"{scan_name}_edit_{new_edit_number}_backfixed",
                        'manual_per_scan',
                        applied_shift,
                    )
                
                    atomic_write_json(json_path, scan_metadata, indent=4)
                
                    # Save compressed version
                    RegistrationTools().save_as_lossy_nifti(
                        corrected_data, 
                        scan_metadata['voxel_size'], 
                        json_path,
                        output_path_lossy,
                        stored_offset=-float(applied_shift),
                    )

                    # Copy paired mask (non-geometry change) and generate lossy by downsampling from copied full-res
                    try:
                        source_base = os.path.basename(scan_path).replace('.nii.gz', '') if latest_edit >= 0 else scan_name
                        src_mask_full = os.path.join(directory, "extracted", scan_name, f"{source_base}.nii.mask.gz")

                        dst_mask_full = os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{new_edit_number}_backfixed.nii.mask.gz")
                        dst_mask_lossy = os.path.join(directory, "extracted", scan_name, f"{scan_name}_lossy_edit_{new_edit_number}_backfixed.nii.mask.gz")

                        if os.path.isfile(src_mask_full):
                            atomic_copy(src_mask_full, dst_mask_full)
                            print(f"Copied full-res mask to: {dst_mask_full}")

                            # Downsample copied full-res mask to create lossy mask
                            resolution_factor = 2
                            lc = scan_metadata.get('lossy_compression', None)
                            if isinstance(lc, list) and len(lc) > 0:
                                try:
                                    resolution_factor = int(lc[-1].get('resolution_factor', resolution_factor))
                                except Exception:
                                    pass
                            elif isinstance(lc, dict) and lc:
                                try:
                                    resolution_factor = int(lc.get('resolution_factor', resolution_factor))
                                except Exception:
                                    pass

                            # load the lossy destination nifti image to get the affine
                            lossy_nifti_img = nib.load(output_path_lossy)
                            lossy_affine = lossy_nifti_img.affine

                            mask_temp = dst_mask_full.replace('.nii.mask.gz', '_mask.nii.gz')
                            lossy_temp = dst_mask_lossy.replace('.nii.mask.gz', '_mask.nii.gz')
                            mask_img = load_nifti_readonly(dst_mask_full)
                            mask_dtype = mask_img.get_data_dtype()
                            # Round before astype to avoid truncating floats
                            mask_arr = nifti_voxels(mask_img, mask_dtype, round_values=True)
                            slices = [slice(None, None, resolution_factor) for _ in range(3)]
                            lossy_mask = mask_arr[slices[0], slices[1], slices[2]].astype(mask_dtype, copy=False)
                            atomic_nib_save(nib.Nifti1Image(lossy_mask, lossy_affine), dst_mask_lossy)
                            print(f"Generated lossy mask: {dst_mask_lossy}")
                        else:
                            print("No source full-res mask found; skipping.")
                    except Exception as me:
                        print(f"Error handling paired mask (backfixed values): {me}")

                    # Copy paired landmark files (non-geometry change) if they exist
                    try:
                        if latest_edit >= 0:
                            source_landmark_base = os.path.basename(scan_path).replace('.nii.gz', '')
                        else:
                            source_landmark_base = scan_name
                    
                        dest_landmark_base = f"{scan_name}_edit_{new_edit_number}_backfixed"
                        # Landmark schemes: copy every scheme's landmarks + distances (main keeps the
                        # legacy names), else a custom scheme would lose its points on this edit.
                        landmark_dir = os.path.join(directory, "extracted", scan_name)
                        copy_landmark_files_all_schemes(directory, landmark_dir, source_landmark_base, landmark_dir, dest_landmark_base)
                    except Exception as le:
                        print(f"Error handling paired landmark files (backfixed values): {le}")
                
                    updated_scans.append(scan_name)
                    print(f"Applied background correction to {scan_name} with value {background_value}")
                
                    # Clean up memory
                    cleanup_memory()
                
            except Exception as e:
                error_msg = f"Error processing {scan_name}: {str(e)}"
                errors.append(error_msg)
                print(error_msg)
        
        
        response_data = {
            'status': 'success',
            'message': f'Applied background correction to {len(updated_scans)} scans',
            'updated_scans': updated_scans
        }
        
        if errors:
            response_data['errors'] = errors
            response_data['message'] += f' with {len(errors)} errors'
        
        return Response(response_data, status=status.HTTP_200_OK)


class SaveThresholdValuesView(APIView):
    def post(self, request):
        print("Saving threshold values")
        directory = request.data.get('directory')
        values = request.data.get('values', {})
        
        if not directory or not values:
            return Response({
                'status': 'error', 
                'message': 'Directory and values are required'
            }, status=status.HTTP_400_BAD_REQUEST)
        
        updated_scans = []
        errors = []
        
        for scan_name, scan_values in values.items():
            try:
                # A Marketplace atlas keeps its published threshold (marketLink.py): refused
                # before its transaction opens (nothing to roll back or rewrite).
                if 'threshold' in scan_values:
                    from .marketLink import subject_threshold_lock
                    _market_lock = subject_threshold_lock(directory, scan_name)
                    if _market_lock:
                        errors.append(f"{scan_name}: {_market_lock}")
                        continue
                # Path to the scan's metadata JSON file
                # CRASH-SAFE PROTOCOL (see pipeline/crashSafety.py): everything written for this
                # subject is one transaction. A crash or an exception rolls back only this subject;
                # the subjects already finished stay done. New derivative files go inside this
                # block, written with the atomic_* helpers.
                with subject_transaction(directory, scan_name, 'save_threshold_values'):
                    json_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}.json")
                
                    if not os.path.exists(json_path):
                        errors.append(f"Metadata file not found for {scan_name}")
                        continue
                
                    # Load existing metadata
                    with open(json_path, 'r') as jf:
                        metadata = json.load(jf)
                
                    # A Marketplace atlas keeps its published threshold (marketLink.py).
                    if 'threshold' in scan_values:
                        from .marketLink import THRESHOLD_LOCKED_MESSAGE, threshold_locked
                        if threshold_locked(metadata):
                            errors.append(f"{scan_name}: {THRESHOLD_LOCKED_MESSAGE}")
                            continue

                    # Update threshold value if provided
                    if 'threshold' in scan_values:
                        # Per-edit thresholds: only the newest edit takes the new value;
                        # older edits are pinned at the threshold they show now.
                        from .rigidAlignment import set_current_edit_threshold
                        set_current_edit_threshold(
                            metadata,
                            os.path.join(directory, "extracted", scan_name),
                            scan_name,
                            float(scan_values['threshold']),
                        )
                        print(f"Updated threshold value for {scan_name}: {scan_values['threshold']}")
                
                    # Save updated metadata
                    atomic_write_json(json_path, metadata, indent=4)
                
                    updated_scans.append(scan_name)
                
            except Exception as e:
                error_msg = f"Error updating {scan_name}: {str(e)}"
                errors.append(error_msg)
                print(error_msg)
        
        response_data = {
            'status': 'success',
            'message': f'Updated threshold values for {len(updated_scans)} scans',
            'updated_scans': updated_scans
        }
        
        if errors:
            response_data['errors'] = errors
            response_data['message'] += f' with {len(errors)} errors'
        
        return Response(response_data, status=status.HTTP_200_OK)

class GetRotationMatrixView(APIView):
    """
    View to retrieve the rotation matrix from scan metadata.
    Returns the rotation matrix if it exists in the 'rotated_by_matrix' field,
    otherwise returns a 3x3 identity matrix (representing no rotation).
    """
    def post(self, request):
        """
        POST endpoint to get rotation matrix for a scan.
        
        Expected request data:
        {
            'directory': str,           # Path to the scans directory
            'scan_name': str            # Name of the scan
        }
        
        Returns:
        {
            'status': 'success' or 'error',
            'rotation_matrix': list of lists (3x3 matrix),
            'message': str (description of result)
        }
        """
        directory = request.data.get('directory')
        scan_name = request.data.get('scan_name')
        
        if not directory or not scan_name:
            return Response({
                'status': 'error',
                'message': 'Directory and scan_name are required'
            }, status=status.HTTP_400_BAD_REQUEST)
        
        # Identity matrix (no rotation)
        identity_matrix = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        
        try:
            # Path to the scan's metadata JSON file
            json_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}.json")
            
            if not os.path.exists(json_path):
                # Return identity matrix if metadata file doesn't exist
                return Response({
                    'status': 'success',
                    'rotation_matrix': identity_matrix,
                    'message': 'Metadata file not found, returning identity matrix'
                }, status=status.HTTP_200_OK)
            
            # Load metadata
            with open(json_path, 'r') as jf:
                metadata = json.load(jf)
            
            # Extract rotation matrix if it exists
            if 'rotated_by_matrix' in metadata and 'rotation_matrix' in metadata['rotated_by_matrix']:
                rotation_matrix = metadata['rotated_by_matrix']['rotation_matrix']
                return Response({
                    'status': 'success',
                    'rotation_matrix': rotation_matrix,
                    'message': 'Rotation matrix retrieved successfully'
                }, status=status.HTTP_200_OK)
            else:
                # Return identity matrix if rotation matrix doesn't exist in metadata
                return Response({
                    'status': 'success',
                    'rotation_matrix': identity_matrix,
                    'message': 'Rotation matrix not found in metadata, returning identity matrix'
                }, status=status.HTTP_200_OK)
        
        except Exception as e:
            error_msg = f"Error retrieving rotation matrix for {scan_name}: {str(e)}"
            print(error_msg)
            return Response({
                'status': 'error',
                'message': error_msg,
                'rotation_matrix': identity_matrix
            }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)