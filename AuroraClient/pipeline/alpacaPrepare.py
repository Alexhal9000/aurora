"""ALPACA "Align to reference": the preparation of a voxel subject (2.0.3+).

Moved here unchanged from pipeline/rigidAlignment.py (which imports every name back), so
that it does not depend on Django: pipeline/alpacaPrepareProcess.py runs it in a helper
process while the engine aligns the previous subject (see
pipeline/alpacaAhead.py). The one difference: the background value is the function
alpaca_background_value below (the view's get_background_value, moved here and called by
it) instead of the view method passed in ``options``, which a process cannot receive.

Every function gives the same result wherever it runs: the same code on the same inputs,
every step deterministic (checked: arrays prepared in the helper process, on a thread and
in line are identical).
"""

import gc
import glob
import os
import sys
import time

import fast_simplification
import nibabel as nib
import numpy as np
import psutil
from scipy import ndimage
from scipy.ndimage import gaussian_filter, zoom
from skimage import measure

from . import alpacaAhead
from . import alpacaLowMemory
from . import parallelVolumeOps
from . import rigidRefinement
from .ALPACA import ALPACA
from .niftiVoxels import nifti_voxels

# Stateless (its parameters never change): the same as rigidAlignment's instance.
alpaca = ALPACA()

# Longest axis kept when measuring post-threshold centroid size. Spacing is
# multiplied by the stride so the size stays in the original physical units.
_CENTROID_SIZE_MAX_AXIS = 256


def _release_scan_memory():
    """preprocessingTools._release_scan_memory (gc + malloc_trim on Linux), without its
    Django imports."""
    gc.collect()
    if sys.platform.startswith('linux'):
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def alpaca_background_value(scan_data, threshold):
    """AlignToReferenceView.get_background_value (moved here; the view's method
    calls it): the most common background grey value below the threshold."""
    # In slabs along the first axis: the values below the threshold used to be copied out
    # twice (near-full copies of a scan that is mostly background). Counts are integers, so
    # the sums over the slabs are the same numbers.
    rows = max(1, int(16_000_000 // max(1, scan_data[:1].size)))
    slabs = [scan_data[start:start + rows] for start in range(0, scan_data.shape[0], rows)]

    # Get the minimum value
    min_value = np.min(scan_data)

    # Count occurrences of the minimum value below the threshold, and find the lowest other
    # background value
    min_count = 0
    other_min = None
    for slab in slabs:
        if min_value < threshold:
            min_count += int(np.count_nonzero(slab == min_value))
        others = slab[(slab < threshold) & (slab > min_value)]
        if others.size:
            lowest = np.min(others)
            other_min = lowest if other_min is None or lowest < other_min else other_min

    if other_min is not None:
        # Create bins for other background values (excluding min_value)
        bins = np.arange(other_min, threshold, 100)
        # Ensure we have at least 2 bins
        if len(bins) < 2:
            bins = np.linspace(other_min, threshold, 2)

        # Calculate histogram of non-minimum background values
        hist = np.zeros(len(bins) - 1, dtype=np.int64)
        for slab in slabs:
            hist += np.histogram(slab[(slab < threshold) & (slab > min_value)], bins=bins)[0]
        bin_edges = bins

        # If count of min_value is greater than any other bin, return min_value
        if min_count > np.max(hist):
            return min_value

        # Otherwise return the mode
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        return bin_centers[np.argmax(hist)]
    else:
        # If all background values are at minimum, return minimum
        return min_value


def _alpaca_latest_voxel_scan_path(directory, scan_name):
    """The NIfTI that AlignToReferenceView.post loads for a voxel subject: its latest
    NIfTI edit, else the extracted scan (the same rule as in the loop)."""
    latest_nifti_edit = 0
    while glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_nifti_edit}_*.nii.gz")):
        latest_nifti_edit += 1
    latest_nifti_edit -= 1
    if latest_nifti_edit >= 0:
        return glob.glob(os.path.join(directory, "extracted", scan_name, f"{scan_name}_edit_{latest_nifti_edit}_*.nii.gz"))[0]
    return os.path.join(directory, "extracted", scan_name, f"{scan_name}.nii.gz")


def _alpaca_subject_facts(scan_path, scan_metadata, options):
    """What the ALPACA preparation of a voxel subject depends on, read without loading the
    scan (file identity, header shape and type, threshold, voxel size), or None when it
    cannot be read that way (the loop then uses its own statements and reports the error).

    ``key`` identifies the preparation: a subject prepared ahead is used only while the
    key computed when its turn comes is the same (alpacaAhead.AheadBatch.take).
    """
    try:
        file_stat = os.stat(scan_path)
        header_image = nib.load(scan_path)
        shape = tuple(int(n) for n in header_image.shape)
        itemsize = int(np.dtype(header_image.get_data_dtype()).itemsize)
        threshold = scan_metadata['threshold']
        voxel_size = scan_metadata['voxel_size']
        reference_voxel_size = options['reference_voxel_size']
        if round(voxel_size, 4) != round(reference_voxel_size, 4):
            zoom_factor = float(voxel_size / reference_voxel_size)
        else:
            zoom_factor = 1.0
    except Exception:  # noqa: BLE001 - not describable: prepared by the loop's own statements
        return None
    if len(shape) != 3 or min(shape) < 1:
        return None
    return {
        'scan_path': scan_path,
        'threshold': threshold,
        'voxel_size': voxel_size,
        'voxels': int(np.prod(shape, dtype=np.int64)),
        'itemsize': itemsize,
        'zoom': zoom_factor,
        # Refinement of a guidepoint alignment that already matched the size: no size step.
        'keep_size': rigidRefinement.size_already_matched(scan_metadata),
        'key': (scan_path, int(file_stat.st_size), int(file_stat.st_mtime_ns),
                repr(threshold), repr(voxel_size),
                rigidRefinement.size_already_matched(scan_metadata), options['key']),
    }


def _alpaca_prepare_voxel_subject(scan_name, facts, options, claim=None, log=print, progress=None,
                                  room=None):
    """Everything the ALPACA branch needs from a voxel subject before its alignment: the
    scan (resampled to the reference voxel size and, with scaling, to the reference's
    centroid size), its background value, its surface mesh and, with outer_surface, that
    mesh's outer surface.

    These are the statements the alignment loop ran in line, in the same order (the outer
    surface was built inside ALPACA.align_landmarks_to_mesh; it is the same call on the
    same arrays, see ALPACA.subject_outer_surface). Every step is deterministic, and the
    function only reads: so it gives the same result whether the loop calls it when the
    subject's turn comes or pipeline/alpacaAhead.py calls it earlier, on a background
    helper process (pipeline/alpacaPrepareProcess.py; a background thread when that is
    not available), while the previous subject is aligned.

    facts: _alpaca_subject_facts of the subject. options: what the whole batch shares
    (see AlignToReferenceView.post; plain values and arrays, so it can be sent to the
    helper process). claim(bytes) -> bool: the memory the next step needs
    in total (alpacaAhead's formulas); False means there is no room for it now: a scaled
    volume stops the preparation (alpacaAhead.NotNow), the outer surface is left to the
    alignment. log: print-like. progress(ninths, message): the loop's progress messages.
    room() -> bytes: given by the loop when it prepares the subject itself; the surface is
    then taken at a lower resolution if the full one does not fit (pipeline/
    alpacaLowMemory.py; 'mesh_factor' in the result). Without it (the subject is prepared
    ahead, which the governor allows only when it fits) always at full resolution.
    """
    claim = claim or (lambda _bytes: True)
    started = time.perf_counter()
    scan_path = facts['scan_path']
    reference_voxel_size = options['reference_voxel_size']
    interpolation_order = options['interpolation_order']
    outer_surface = options['outer_surface']

    # Load the scan data
    nifti_img = nib.load(scan_path)
    original_dtype = nifti_img.get_data_dtype()
    scan_data = nifti_voxels(nifti_img, original_dtype)

    # Get threshold from scan metadata
    threshold = facts['threshold']

    # Get background value as we have done it before using the histogram of the Gaussian smoothed nifti data
    background_value = alpaca_background_value(scan_data, threshold)
    log(f"Background value obtained: {background_value}")

    # Get voxel size from metadata and save original for landmark transformation
    voxel_size = facts['voxel_size']
    original_voxel_size = voxel_size

    # Resample scan data to match reference voxel size
    if round(voxel_size, 4) != round(reference_voxel_size, 4):
        zoom_factor = voxel_size / reference_voxel_size
        log(f"voxels size of subject {scan_name} is {round(voxel_size, 4)} vs reference {round(reference_voxel_size, 4)}")
        log("Resampling scan data by a factor of ", zoom_factor)
        if max(voxel_size / reference_voxel_size, reference_voxel_size / voxel_size) >= 2 or (
            round(voxel_size, 4) == 1.0 and max(voxel_size / reference_voxel_size, reference_voxel_size / voxel_size) > 1.2
        ):
            # Same rule as the menu warning (voxelSizeOutliers in mainAurora.js); never blocks.
            log(f"WARNING: voxel size of {scan_name} ({voxel_size}) is far from the reference's "
                f"({reference_voxel_size}); a missing or wrong voxel size makes it "
                f"{voxel_size / reference_voxel_size:.3g}x off in size. Check its voxel size "
                f"(1 is the default when a file stores none), or use Scaling.")
        prog_message = f'Resampling {scan_name} by a factor of {zoom_factor}...'
    else:
        zoom_factor = 1
        prog_message = f'No resampling needed for {scan_name}...'

    if progress is not None:
        progress(1, prog_message)

    if zoom_factor != 1:
        scan_data = zoom(scan_data, zoom_factor, order=1, mode='constant', cval=background_value) # linear interpolation
        voxel_size = reference_voxel_size
        log("Resampling done, the data type is ", scan_data.dtype)

    nifti_img = None
    _release_scan_memory()

    # Initial size match, after voxel spacing already matches the reference.
    # The volume is zoomed once here; later warps must not zoom again.
    scale_match = 1.0
    if options['scaling'] and not facts.get('keep_size'):
        subject_size_vertices = post_threshold_mesh_vertices(
            scan_data,
            threshold,
            voxel_size,
            smooth=True,
        )
        reference_points_for_scale = options['reference_size_vertices']
        if reference_points_for_scale is None and options['reference_vertices'] is not None:
            reference_points_for_scale = options['reference_vertices']
        if reference_points_for_scale is None or subject_size_vertices is None:
            log(
                f"Skipping centroid-size scale for {scan_name}: "
                "post-threshold mesh could not be measured"
            )
        else:
            raw_scale = centroid_size_scale_factor(
                reference_points_for_scale, subject_size_vertices
            )
            # The scaled volume's size is known only now: say what it needs.
            if np.isfinite(float(raw_scale)) and float(raw_scale) > 0.0 and abs(float(raw_scale) - 1.0) >= 1e-4:
                if not claim(alpacaAhead.rescaled_prepare_bytes(
                        scan_data.size, scan_data.dtype.itemsize, float(raw_scale))):
                    raise alpacaAhead.NotNow("no room for the scaled volume right now")
            scan_data, scale_match = zoom_volume_to_scale(
                scan_data,
                raw_scale,
                background_value,
                order=interpolation_order,
            )
            if scale_match != 1.0:
                log(
                    f"Centroid-size scale for {scan_name}: {scale_match:.6f} "
                    "(post-threshold mesh, after voxel-size match)"
                )

    if progress is not None:
        progress(1, f'Generating 3D mesh and landmarking {scan_name}...')
    log("Generating 3D mesh and landmarking ", scan_name)

    # Check available memory
    remaining_memory = psutil.virtual_memory().available / 1024 / 1024 / 1024
    log(f"Available memory: {remaining_memory:.2f} GB")

    # Print signal to noise ratio (in slabs: np.std copies the whole scan as float64)
    log("Signal to noise ratio: ", alpacaAhead.mean_over_std(scan_data))

    # Marching cubes to get the surface mesh
    # (blur: same array as scipy's gaussian_filter, in threaded slabs)
    mesh_factor = 1
    if room is not None:
        # Prepared by the loop: the mesh is counted first and must fit (alpacaLowMemory).
        vertices, faces, mesh_factor = alpacaLowMemory.surface_mesh(
            scan_data, threshold, reference_voxel_size, outer_surface, room, log=log)
    else:
        volume = parallelVolumeOps.gaussian_filter(scan_data, 1.0)

        # Print signal to noise ratio after gaussian filtering
        log("Signal to noise ratio after gaussian filtering: ", alpacaAhead.mean_over_std(volume))

        # Apply the Marching Cubes algorithm to extract the mesh's vertices and faces from the volume data
        vertices, faces, _, _ = measure.marching_cubes(volume, level=threshold, spacing=(reference_voxel_size, reference_voxel_size, reference_voxel_size))

    # Invert the faces
    faces = faces[:, ::-1]

    # Remove unused variables and collect garbage
    volume = None
    _release_scan_memory()

    if progress is not None:
        progress(2, f'Calculating rough mesh alignment from {scan_name} to the reference scan...')
    log("Calculating rough mesh alignment from ", scan_name, " to the reference scan")
    # Check available memory
    remaining_memory = psutil.virtual_memory().available / 1024 / 1024 / 1024
    log(f"Available memory: {remaining_memory:.2f} GB")

    # Decimate if the number of vertices is too high and outer_surface is False
    if len(vertices) > 15000000 and not outer_surface:
        decimation_factor = max(min(1, 1-(15000000/len(vertices))), 0)
        log("vertices before decimation: ", vertices.shape)
        # Simplify the mesh by decimation
        vertices, faces = fast_simplification.simplify(vertices, faces, decimation_factor)
        log("vertices after decimation: ", vertices.shape)
        _release_scan_memory()
    else:
        log("not simplifying mesh")

    # The subject's outer surface: ALPACA.align_landmarks_to_mesh built it from these
    # arrays as its first step; built here it can be ready before the alignment starts.
    subject_outer = None
    held = alpacaAhead.held_bytes(scan_data, vertices, faces)
    if outer_surface:
        if claim(held + alpacaAhead.outer_surface_bytes(len(faces))):
            subject_outer = alpaca.subject_outer_surface(vertices, faces)
            held += alpacaAhead.held_bytes(subject_outer['vertices'], subject_outer['faces'])
        else:
            log("[ALPACA ahead] no room for the outer surface right now; the alignment builds it")
    claim(held)

    return {
        'key': facts['key'],
        'held_bytes': held,
        'original_dtype': original_dtype,
        'scan_data': scan_data,
        'threshold': threshold,
        'background_value': background_value,
        'voxel_size': voxel_size,
        'original_voxel_size': original_voxel_size,
        'scale_match': scale_match,
        'vertices': vertices,
        'faces': faces,
        'outer_surface': subject_outer,
        'mesh_factor': mesh_factor,
        'seconds': time.perf_counter() - started,
    }


def centroid_size(points):
    """RMS distance from the centroid, matching mesh ``centroid_size`` elsewhere."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return 0.0
    centered = pts - np.mean(pts, axis=0)
    return float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))


def centroid_size_scale_factor(reference_points, subject_points):
    """Uniform scale that brings the subject centroid size onto the reference."""
    ref_cs = centroid_size(reference_points)
    sub_cs = centroid_size(subject_points)
    if ref_cs <= 0.0 or sub_cs <= 0.0 or not np.isfinite(ref_cs) or not np.isfinite(sub_cs):
        return 1.0
    scale = float(ref_cs / sub_cs)
    if not np.isfinite(scale) or scale <= 0.0:
        return 1.0
    return scale


def post_threshold_mesh_vertices(volume, level, spacing, smooth=False, max_axis=_CENTROID_SIZE_MAX_AXIS):
    """
    Physical-unit vertices of the isosurface at ``level``.

    Volumes whose longest axis exceeds ``max_axis`` are strided, and spacing is
    scaled by that stride, so centroid size stays in the original millimeters.
    """
    volume = np.asarray(volume)
    if volume.ndim != 3 or volume.size == 0:
        return None
    spacing = float(spacing)
    level = float(level)
    longest = int(max(volume.shape))
    stride = max(1, int(np.ceil(longest / float(max_axis))))
    sampled = volume[::stride, ::stride, ::stride] if stride > 1 else volume
    if sampled.shape[0] < 2 or sampled.shape[1] < 2 or sampled.shape[2] < 2:
        return None
    if smooth:
        sampled = gaussian_filter(np.asarray(sampled, dtype=np.float32), sigma=1.0)
    step = spacing * stride
    try:
        verts, _, _, _ = measure.marching_cubes(
            np.ascontiguousarray(sampled),
            level=level,
            spacing=(step, step, step),
        )
    except (ValueError, RuntimeError) as exc:
        print(f"Post-threshold centroid-size mesh failed: {exc}")
        return None
    if verts is None or len(verts) == 0:
        return None
    return np.asarray(verts, dtype=np.float64)


def zoom_volume_to_scale(scan_data, scale_match, background_value, order=1):
    """
    Resample ``scan_data`` about the array origin so its physical size matches
    ``scale_match``, leaving voxel spacing unchanged. Near-identity scales are
    left unapplied.
    """
    scale_match = float(scale_match)
    if not np.isfinite(scale_match) or scale_match <= 0.0 or abs(scale_match - 1.0) < 1e-4:
        return scan_data, 1.0
    zoomed = ndimage.zoom(
        scan_data,
        scale_match,
        order=int(order),
        mode='constant',
        cval=background_value,
    )
    return zoomed, scale_match
