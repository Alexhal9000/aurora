from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
import json
import os
import glob
import numpy as np
import nibabel as nib
import time
from channels.layers import get_channel_layer
from asgiref.sync import async_to_sync
import gc
from skimage import exposure
import shutil
import concurrent.futures
import psutil

from .niftiVoxels import nifti_voxels  # stored-dtype voxel loads without get_fdata()'s float64 copy (same values)
from .registrationTools import RegistrationTools
# Threaded, lower-memory CLAHE, bit-identical to skimage's (see parallelVolumeOps.py).
from . import parallelVolumeOps
from . import resourceGovernor  # how many scans run at once, re-checked while a batch runs (2.0.3)
from .preprocessingTools import has_elastic_registration, build_restore_settings
# Batch progress with the "Optimized" capsule's resource tier, and per-scan memory release
# (gc + malloc_trim), shared with Background offset / Align thresholds / Percentile.
from .preprocessingTools import _BackgroundBatchProgress, _release_scan_memory
# Full-res .nii.gz on several cores: same voxels and header as nib.save (see parallelGzip.py).
from .parallelGzip import atomic_nib_save_parallel
from .batch_flag_filter import load_flagged_subject_names, apply_flag_filter, normalize_flag_filter_value
from .linkedScans import filter_out_linked_children
from .coordinateFrames import (
    is_preserved_mesh_metadata,
    load_extracted_scan_metadata,
    list_extracted_scan_names,
    partition_voxel_and_preserved_mesh_scans,
    voxel_only_all_meshes_message,
    voxel_only_no_eligible_targets_message,
)
# Crash-safe protocol (atomic writes, read-only mask loads, subject transactions): see crashSafety.py.
from .crashSafety import (
    subject_transaction,
    atomic_nib_save,
    atomic_write_json,
    atomic_copy,
    load_nifti_readonly,
)
from .landmarkSchemes import copy_landmark_files_all_schemes  # Landmark schemes: every edit carries every scheme forward


# Most scans restored at once. CLAHE is itself threaded (parallelVolumeOps), so side-by-side
# scans mainly overlap the single-core parts: the gzip load, the intensity rescaling, the
# full-res save and the lossy preview. More than this mostly adds disk contention.
RESTORE_MAX_WORKERS = 4


# CLAHE's memory, measured (bench 2026-12-08): ~42-44 bytes per voxel for any integer
# scan (uint8 or uint16 alike: the float32 0-1 copy, CLAHE's working images, its float
# result and the rescaled copies dominate), ~29 for float32, + ~0.6 GB fixed.
RESTORE_BYTES_PER_VOXEL = 44
RESTORE_FIXED_BYTES = int(0.6 * 1024 ** 3)


def _restore_scan_peak_bytes(voxels, itemsize, prefer_mask):
    """Peak memory of restoring one scan with CLAHE (used only to size the batch). The
    "inside mask only" option adds the mask, its boolean and the np.where result
    (~2 + itemsize per voxel)."""
    per_voxel = RESTORE_BYTES_PER_VOXEL
    if prefer_mask:
        per_voxel += 2 + itemsize
    return int(voxels) * per_voxel + RESTORE_FIXED_BYTES


def _plan_restore_workers(directory, scan_names, prefer_mask=False):
    """How many scans Restore (CLAHE) processes at once, and its resource tier.

    One per logical core, capped by RESTORE_MAX_WORKERS, by the number of scans and by
    memory: the largest scan's estimate (_restore_scan_peak_bytes, from the latest
    edit's NIfTI header) goes to resourceGovernor.plan_workers, which corrects it by
    what the tool really used on this computer and fits it into the free memory above
    the reserve. AURORA_RESTORE_WORKERS=N forces N (1 = one scan at a time, as before).
    Returns ``(workers, tier)`` with the generous / standard / limited levels of the
    "Optimized" progress capsule. The restored scans are the same at every level: each
    scan's CLAHE is bit-identical to skimage's whatever runs beside it.
    """
    peak = 0
    for scan_name in scan_names:
        scan_dir = os.path.join(directory, "extracted", scan_name)
        latest = 0
        while glob.glob(os.path.join(scan_dir, f"{scan_name}_edit_{latest}_*.nii.gz")):
            latest += 1
        latest -= 1
        if latest >= 0:
            path = glob.glob(os.path.join(scan_dir, f"{scan_name}_edit_{latest}_*.nii.gz"))[0]
        else:
            path = os.path.join(scan_dir, f"{scan_name}.nii.gz")
        try:
            header = nib.load(path).header
            voxels = int(np.prod([int(n) for n in header.get_data_shape()[:3]]))
            itemsize = int(header.get_data_dtype().itemsize)
        except Exception:
            peak = 0   # one scan of unknown size: the governor plans one at a time
            break
        peak = max(peak, _restore_scan_peak_bytes(voxels, itemsize, prefer_mask))
    return resourceGovernor.plan_workers(
        'restore_clahe', len(scan_names), peak, RESTORE_MAX_WORKERS,
        "AURORA_RESTORE_WORKERS", 'scan to restore')


def _load_mask_values(mask_img):
    """Mask voxels for the ``== mask_label`` test, without get_fdata()'s float64 copy when
    that is exact: integer storage with no scaling holds the same numbers as get_fdata()
    returns, so the comparison picks the same voxels. Anything else keeps get_fdata()."""
    mask_dtype = mask_img.get_data_dtype()
    slope = getattr(mask_img.dataobj, 'slope', None)
    inter = getattr(mask_img.dataobj, 'inter', None)
    if mask_dtype.kind in 'iub' and slope == 1 and inter == 0:
        return nifti_voxels(mask_img, mask_dtype)
    return mask_img.get_fdata()


class RestoreAllScansView(APIView):
    """
    View for applying restoration algorithms to all scans in a directory.
    Currently supports CLAHE (Contrast Limited Adaptive Histogram Equalization).

    Scans are independent, so several are restored at once when the machine has the cores
    and free RAM for them (_plan_restore_workers); each scan's result is the same as in a
    serial run. AURORA_RESTORE_WORKERS=1 restores one at a time.
    """
    
    def clahe_equalize(self, scan_data, kernel_size, clip_limit, nbins):
        """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)"""
        # Normalize data to 0-1 range
        data_min, data_max = scan_data.min(), scan_data.max()
        data_normalized = (scan_data.astype(np.float32) - data_min) / (data_max - data_min + 1e-8)
        
        # kernel_size=None means auto (1/8 of each dimension)
        kernel_size_param = None if kernel_size == 0 else int(kernel_size)
        
        # Apply CLAHE
        restored = parallelVolumeOps.equalize_adapthist(
            data_normalized,
            kernel_size=kernel_size_param,
            clip_limit=clip_limit,
            nbins=int(nbins)
        )
        
        # Scale back to original intensity range
        return (restored * (data_max - data_min) + data_min).astype(scan_data.dtype)
    
    def post(self, request):
        print("Restoring all scans")
        directory = request.data.get('directory')
        algorithm = request.data.get('algorithm', 'CLAHE')
        parameters = request.data.get('parameters', {})
        onlyCurrentScan = request.data.get('onlyCurrentScan', False)
        selectedScan = request.data.get('selectedScan', None)
        prefer_mask = request.data.get('prefer_mask', False)
        mask_label = request.data.get('mask_label', 1)
        flag_filter = normalize_flag_filter_value(
            request.data.get('flagFilter', 'off') if request.data else 'off',
            only_current_scan=onlyCurrentScan,
        )
        
        print(f"Algorithm: {algorithm}")
        print(f"Parameters: {parameters}")
        print(f"Only Current Scan: {onlyCurrentScan}")
        print(f"Selected Scan: {selectedScan}")
        print(f"Prefer Mask: {prefer_mask}, Label: {mask_label}")
        print(f"Flag filter: {flag_filter}")
        
        # Make a list of faulty files
        faulty_files = []
        for file in list_extracted_scan_names(directory, log_prefix="RestoreAllScans"):
            json_path = os.path.join(directory, "extracted", file, f"{file}.json")
            with open(json_path, 'r') as jf:
                metadata = json.load(jf)
                if metadata.get('faulty', False):
                    faulty_files.append(file)
        
        # Find all unique scan names
        scan_names = [d for d in list_extracted_scan_names(directory) if d not in faulty_files]

        if onlyCurrentScan and selectedScan:
            try:
                selected_metadata = load_extracted_scan_metadata(directory, selectedScan)
            except (FileNotFoundError, json.JSONDecodeError):
                return Response({
                    'status': 'error',
                    'message': f'Selected scan "{selectedScan}" not found in directory'
                }, status=status.HTTP_400_BAD_REQUEST)
            if is_preserved_mesh_metadata(selected_metadata):
                return Response({
                    'status': 'error',
                    'message': (
                        f'Selected scan "{selectedScan}" is a preserved PLY mesh. '
                        'Restore only works with voxel-based volumes.'
                    ),
                }, status=status.HTTP_400_BAD_REQUEST)

        scan_names, skipped_preserved_meshes = partition_voxel_and_preserved_mesh_scans(directory, scan_names)
        if not scan_names:
            return Response({
                'status': 'error',
                'message': voxel_only_all_meshes_message('Restore'),
            }, status=status.HTTP_400_BAD_REQUEST)
        
        # If only restoring current scan, filter to that specific scan
        if onlyCurrentScan and selectedScan:
            if selectedScan in scan_names:
                scan_names = [selectedScan]
            else:
                return Response({
                    'status': 'error',
                    'message': f'Selected scan "{selectedScan}" not found in directory'
                }, status=status.HTTP_400_BAD_REQUEST)
        
        # Skip if the latest scan edit already has restoration applied
        scan_names_to_remove = []
        for scan_name in scan_names:
            latest_edit = 0
            while glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.gz")):
                latest_edit += 1
            latest_edit -= 1
            if latest_edit >= 0:
                edit_files = glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.gz"))
                if edit_files and "_restored" in edit_files[0]:
                    scan_names_to_remove.append(scan_name)
        
        for scan_name in scan_names_to_remove:
            scan_names.remove(scan_name)
        
        scan_names.sort()

        flagged_set = load_flagged_subject_names(directory)
        scan_names = apply_flag_filter(scan_names, flagged_set, flag_filter)
        if not (onlyCurrentScan and selectedScan):
            scan_names = filter_out_linked_children(directory, scan_names)
        if not scan_names:
            return Response({
                'status': 'error',
                'message': voxel_only_no_eligible_targets_message('Restore'),
            }, status=status.HTTP_400_BAD_REQUEST)
        if skipped_preserved_meshes:
            print(f"Skipping preserved mesh subjects for restoration: {skipped_preserved_meshes}")
        
        total_scans = len(scan_names)
        channel_layer = get_channel_layer()
        workers, resource_tier = _plan_restore_workers(directory, scan_names, prefer_mask=prefer_mask)
        print(f"Restore ({algorithm}): {resource_tier['reason']} [{resource_tier['level']}]")
        batch_progress = _BackgroundBatchProgress(total_scans, resource_tier)
        # One governed batch (pipeline/resourceGovernor.py): a scan only starts while the memory
        # free at that moment still allows it, the run is measured, and a scan that runs out of
        # memory beside others is rolled back by its transaction and run again alone.
        governed = resourceGovernor.batch_for('restore_clahe', workers, resource_tier, total_scans)
        
        if channel_layer is not None and total_scans > 0:
            async_to_sync(channel_layer.group_send)(
                'progress_group',
                {
                    'type': 'send_progress',
                    'progress': 0,
                    'scan_name': scan_names[0] if scan_names else 'N/A',
                    'custom_message': f'Restoring all scans using {algorithm}...',
                    'total': total_scans,
                    'current': 0,
                    'resource_tier': {
                        'level': resource_tier.get('level'),
                        'reason': resource_tier.get('reason'),
                    },
                }
            )
        
        updated_scans = []
        errors = []
        
        def _restore_one(scan_name):
            idx = scan_names.index(scan_name)
            try:
                # Update progress
                # CRASH-SAFE PROTOCOL (see pipeline/crashSafety.py): everything written for this
                # subject is one transaction. A crash or an exception rolls back only this subject;
                # the subjects already finished stay done. New derivative files go inside this
                # block, written with the atomic_* helpers.
                with subject_transaction(directory, scan_name, 'restore'):
                    # Progress (with the "Optimized" capsule's tier) as each scan starts.
                    batch_progress.started(scan_name, f'Restoring {scan_name} using {algorithm}...')
                
                    print(f"Processing {scan_name} ({idx+1}/{total_scans})")
                
                    # Find the latest edit for this scan
                    latest_edit = 0
                    while glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.gz")):
                        latest_edit += 1
                    latest_edit -= 1
                
                    # Load the scan data
                    if latest_edit >= 0:
                        scan_path = glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.gz"))[0]
                    else:
                        scan_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}.nii.gz")
                
                    # Load metadata
                    with open(os.path.join(directory, "extracted", scan_name, f"{scan_name}.json"), 'r') as jf:
                        scan_metadata = json.load(jf)
                
                    # Load the scan
                    time_start = time.time()
                    nifti_img = nib.load(scan_path)
                    original_dtype = nifti_img.get_data_dtype()
                    scan_data = nifti_voxels(nifti_img, original_dtype)
                    scan_affine = nifti_img.affine
                    time_end = time.time()
                    print(f"Time taken to load {scan_name}: {time_end - time_start} seconds")
                
                    # Apply restoration algorithm
                    time_start = time.time()
                    if algorithm == 'CLAHE':
                        restored_data = self.clahe_equalize(
                            scan_data,
                            parameters.get('kernel_size', 0),
                            parameters.get('clip_limit', 0.01),
                            parameters.get('nbins', 256)
                        )
                    
                        if prefer_mask:
                            # Try to find exactly the mask file corresponding to the latest edit we loaded
                            # If latest_edit is e.g. 4, scan_path is likely ..._edit_4_something.nii.gz
                            # We want the mask ..._edit_4_something.nii.mask.gz
                            base_scan_name = os.path.basename(scan_path).replace('.nii.gz', '')
                            specific_mask_path = os.path.join(directory, "extracted", scan_name, f"{base_scan_name}.nii.mask.gz")
                        
                            if os.path.exists(specific_mask_path):
                                src_mask_full = [specific_mask_path]
                            else:
                                src_mask_full = glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.mask.gz"))
                                # Filter out lossy masks just in case
                                src_mask_full = [f for f in src_mask_full if "lossy" not in os.path.basename(f)]
                            
                                if not src_mask_full:
                                    src_mask_full = glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}.nii.mask.gz"))
                                    src_mask_full = [f for f in src_mask_full if "lossy" not in os.path.basename(f)]
                        
                            if src_mask_full:
                                try:
                                    mask_path = src_mask_full[0]
                                    temp_mask_path = mask_path.replace('.nii.mask.gz', '_mask_temp.nii.gz')
                                
                                    # Rename temporarily to load with nibabel
                                    mask_img = load_nifti_readonly(mask_path)
                                    # Same values as get_fdata() (see _load_mask_values), less memory.
                                    mask_data = _load_mask_values(mask_img)
                                    binary_mask = (np.rint(mask_data) == mask_label)   # rounded: scaled-integer masks (get_fdata 0.9999...) match
                                    restored_data = np.where(binary_mask, restored_data, scan_data)
                                except Exception as e:
                                    print(f"Warning: Could not load mask for {scan_name}, proceeding without mask. Error: {e}")
                    else:
                        raise ValueError(f"Unknown algorithm: {algorithm}")
                
                    time_end = time.time()
                    print(f"Time taken to restore {scan_name}: {time_end - time_start} seconds")
                
                    # Determine the next edit number
                    new_edit_number = latest_edit + 1
                
                    # Save the restored scan
                    output_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{new_edit_number}_restored.nii.gz")
                    output_img = nib.Nifti1Image(restored_data.astype(original_dtype), scan_affine)
                    # Compressed on several cores; decompresses to the same bytes as nib.save.
                    atomic_nib_save_parallel(output_img, output_path)
                    print(f"Saved restored scan to: {output_path}")
                
                    # Save lossy version using proper compression method
                    lossy_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}_lossy_edit_{new_edit_number}_restored.nii.gz")
                    registration_tools = RegistrationTools()
                    json_path = os.path.join(directory, "extracted", scan_name, f"{scan_name}.json")
                    registration_tools.save_as_lossy_nifti(
                        restored_data.astype(original_dtype),
                        scan_metadata['voxel_size'],
                        json_path,
                        lossy_path
                    )
                    print(f"Saved lossy version to: {lossy_path}")

                    # Persist restore provenance on subject JSON (forensic scientific report)
                    try:
                        with open(json_path, 'r') as jf:
                            _meta = json.load(jf)
                        _meta['restore_settings'] = build_restore_settings(
                            algorithm,
                            parameters,
                            prefer_mask=prefer_mask,
                            mask_label=mask_label,
                        )
                        atomic_write_json(json_path, _meta, indent=4)
                    except Exception as meta_err:
                        print(f"  Warning: could not save restore_settings: {meta_err}")
                
                    # Copy mask files if they exist
                    src_mask_full = glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.mask.gz"))
                    src_mask_lossy = glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_lossy_edit_{latest_edit}_*.nii.mask.gz"))
                    if src_mask_full:
                        dst_mask_full = os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{new_edit_number}_restored.nii.mask.gz")
                        atomic_copy(src_mask_full[0], dst_mask_full)

                    if src_mask_lossy:
                        dst_mask_lossy = os.path.join(directory, "extracted", scan_name, f"{scan_name}_lossy_edit_{new_edit_number}_restored.nii.mask.gz")
                        atomic_copy(src_mask_lossy[0], dst_mask_lossy)
                
                    # Copy paired landmark files (non-geometry change) if they exist
                    try:
                        if latest_edit >= 0:
                            source_landmark_base = glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_edit}_*.nii.gz"))[0].replace('.nii.gz', '')
                        else:
                            source_landmark_base = scan_name
                    
                        dest_landmark_base = f"{scan_name}_edit_{new_edit_number}_restored"
                        # Landmark schemes: copy every scheme's landmarks + distances (main keeps the
                        # legacy names), else a custom scheme would lose its points on this edit.
                        landmark_dir = os.path.join(directory, "extracted", scan_name)
                        copy_landmark_files_all_schemes(directory, landmark_dir, source_landmark_base, landmark_dir, dest_landmark_base)
                    except Exception as le:
                        print(f"  Error handling paired landmark files (restored): {le}")

                    updated_scans.append(scan_name)
                
                    # Clean up (gc + malloc_trim, so side-by-side scans give memory back)
                    del scan_data, restored_data, nifti_img
                    _release_scan_memory()
                
            except Exception as e:
                if governed.retry_alone(e):
                    batch_progress.retried()
                    raise
                error_msg = f"Error processing {scan_name}: {str(e)}"
                errors.append(error_msg)
                print(error_msg)
                import traceback
                traceback.print_exc()
            finally:
                if not governed.retrying():
                    batch_progress.finished()

        with governed:
            restore_governed = governed.guard(_restore_one)
            if workers <= 1:
                for scan_name in scan_names:
                    restore_governed(scan_name)
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                    list(executor.map(restore_governed, scan_names))
        # Scans may finish in any order when run side by side; report them in name order.
        updated_scans.sort(key=scan_names.index)
        errors.sort()
        
        response_data = {
            'status': 'success',
            'message': f'Restored {len(updated_scans)} scans using {algorithm}',
            'updated_scans': updated_scans
        }
        
        if errors:
            response_data['errors'] = errors
            response_data['message'] += f' with {len(errors)} errors'
        
        return Response(response_data, status=status.HTTP_200_OK)
