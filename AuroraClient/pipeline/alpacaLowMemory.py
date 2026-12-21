"""ALPACA on scans that are too large for the normal path (2.0.5+).

Why this exists
---------------
The resource governor (pipeline/resourceGovernor.py) decides how many scans run at once,
and one is always allowed. A single scan whose own working memory is larger than the
computer's free memory was therefore started anyway: the system swapped until the
computer froze (shared Ubuntu server, very large scans, 2026-12-21). This module lets
"Align to reference" with ALPACA find out what one subject needs before each large step,
and run that step in a smaller way when it does not fit:

* Surface mesh. Its triangle count is the one size that cannot be read from the scan's
  header (it depends on the threshold, noise and texture), and the outer surface needs
  ~650 bytes for each. It is counted on the smoothed volume, in slabs, before the mesh
  is built (count_surface_triangles). When the mesh does not fit, the surface is taken
  from the block mean of the smoothed volume, 2 x 2 x 2 voxels first, then 3, ...
  (surface_mesh): the smoothed full-resolution volume is never held, and the triangles
  fall with the square of the factor. The alignment samples ~5000 points on that surface,
  so its pose does not need voxel resolution. THE ONLY STEP THAT CHANGES THE INPUT OF THE
  ALIGNMENT; the factor is logged and stored in the subject's provenance.
* Volume warp. pad_and_warp gives the same voxels, bit for bit, without the padded copy
  of the scan (several times the scan for some rotations): the reference canvas is filled
  in blocks, each from the part of the padded scan it reads. The aligned volume is always
  at full resolution.
* A scan that cannot even be loaded and written this way is refused with a message
  (check_scan_fits) instead of freezing the computer.

Everything is decided with the memory that is free at that moment. A scan that fits takes
exactly the path it took before.

NumPy / scikit-image only (no Django): tests in pipeline/tests/test_alpaca_low_memory.py.
"""

from __future__ import annotations

import numpy as np
from skimage import measure

from . import alpacaAhead
from . import parallelVolumeOps
from . import resourceGovernor

GB = 1024 ** 3

# Marching cubes on an integer volume: a float32 copy (4) and the mesh (~1.5).
_MARCHING_BYTES_PER_VOXEL = alpacaAhead._MESH_STEP_BYTES_PER_VOXEL
# Alignment on the full mesh (outer surface off): the Open3D copies and normals.
_PLAIN_MESH_BYTES_PER_TRIANGLE = 150
_FIXED_BYTES = int(0.2 * GB)
# Triangles per cell that the surface crosses (marching cubes average: 2.0).
_TRIANGLES_PER_ACTIVE_CELL = 2.05
_COUNT_SLAB_VOXELS = 8_000_000
# The surface is never reduced below about this many voxels along the longest axis.
_MIN_LONGEST_AXIS = 200
# Output block side of the blockwise warp. A rotated block reads a box of at most
# (side * sqrt(3))^3 voxels of the padded scan.
_WARP_BLOCK = 256


class ScanTooLargeError(RuntimeError):
    """One subject needs more memory than the computer has free, even in the smallest way."""


# ---------------------------------------------------------------------------
# What fits
# ---------------------------------------------------------------------------

def free_room():
    """Bytes a step may use now above the governor's reserve (None = unknown)."""
    return resourceGovernor.memory_budget_bytes()


def fits(need_bytes, room):
    """Whether a step's formula, with the governor's margin, fits in `room` (None = unknown:
    the normal path, as before)."""
    return room is None or need_bytes * resourceGovernor.CALIBRATION_MARGIN <= room


def smallest_scan_bytes(file_voxels, itemsize, zoom, reference_voxels, reference_itemsize):
    """The least one subject needs on the low-memory path: reading it, resampling it, and
    writing the aligned volume."""
    n0 = float(file_voxels)
    n = n0 * float(zoom) ** 3
    s = float(itemsize)
    resample = n0 * s + n * s if float(zoom) != 1.0 else 0.0
    write = max(n * s + float(reference_voxels) * float(reference_itemsize),
                2.0 * float(reference_voxels) * float(reference_itemsize))
    return max(2.0 * n0 * s, resample, write) + _FIXED_BYTES


def check_scan_fits(scan_name, facts, reference_voxels, reference_itemsize):
    """Refuse a subject that cannot be aligned here at all, before it is read. Compared with
    everything that is free (no reserve, no margin): only a scan that is certain to run the
    computer out of memory is refused."""
    memory = resourceGovernor.memory_now()
    if memory is None or not facts:
        return
    need = smallest_scan_bytes(facts['voxels'], facts['itemsize'], facts.get('zoom', 1.0),
                               reference_voxels, reference_itemsize)
    if need > memory['available']:
        raise ScanTooLargeError(
            f"{scan_name} needs at least {need / GB:.1f} GB of memory and "
            f"{memory['available'] / GB:.1f} GB is free")


# ---------------------------------------------------------------------------
# Surface mesh
# ---------------------------------------------------------------------------

def count_surface_triangles(volume, level):
    """Triangles marching cubes will make of `volume` at `level`, within a few percent,
    from the cells the surface crosses. In threaded slabs: a few bytes per slab voxel."""
    volume = np.asarray(volume)
    if volume.ndim != 3 or min(volume.shape) < 2:
        return 0
    rows = max(1, int(_COUNT_SLAB_VOXELS // max(1, volume[:1].size)))
    starts = list(range(0, volume.shape[0] - 1, rows))

    def _active(start):
        above = volume[start:start + rows + 1] > level
        any_above = above[:-1] | above[1:]
        all_above = above[:-1] & above[1:]
        any_above = any_above[:, :-1] | any_above[:, 1:]
        all_above = all_above[:, :-1] & all_above[:, 1:]
        any_above = any_above[:, :, :-1] | any_above[:, :, 1:]
        all_above = all_above[:, :, :-1] & all_above[:, :, 1:]
        return int(np.count_nonzero(any_above)) - int(np.count_nonzero(all_above))

    threads = parallelVolumeOps.plan_threads(len(starts), rows * volume[:1].size)
    return int(sum(parallelVolumeOps._run(_active, starts, threads)) * _TRIANGLES_PER_ACTIVE_CELL)


def alignment_mesh_bytes(n_triangles, outer_surface):
    """Working memory of the alignment on a mesh with n_triangles."""
    if outer_surface:
        return alpacaAhead.outer_surface_bytes(n_triangles)
    return float(n_triangles) * _PLAIN_MESH_BYTES_PER_TRIANGLE


def largest_factor(shape):
    """Largest reduction the surface may be taken at."""
    return max(1, int(max(shape)) // _MIN_LONGEST_AXIS)


def surface_mesh(volume, level, spacing, outer_surface, room, smooth=True, keep_bytes=0,
                 first_factor=1, log=print):
    """The isosurface ALPACA aligns: ``(vertices, faces, factor)``, faces as marching cubes
    gives them (the caller inverts them).

    volume: the scan (smooth=True: blurred here with sigma 1, as before) or an already
    blurred volume (smooth=False). room: callable -> bytes that may be used now, or None.
    keep_bytes: memory that has to stay free beside the alignment. first_factor: smallest
    reduction to try. factor 1 = the same mesh as before; factor f = the surface of the
    f x f x f block mean of the blurred volume, in the same physical coordinates.
    """
    volume = np.asarray(volume)
    n = float(volume.size)
    s = float(volume.dtype.itemsize)
    last = max(largest_factor(volume.shape), int(first_factor))
    factor = max(1, int(first_factor))

    if factor == 1:
        need = n * ((s if smooth else 0.0) + _MARCHING_BYTES_PER_VOXEL)
        if last == 1 or fits(need + keep_bytes, room()):
            blurred = parallelVolumeOps.gaussian_filter(volume, 1.0) if smooth else volume
            triangles = count_surface_triangles(blurred, level)
            mesh_need = alignment_mesh_bytes(triangles, outer_surface)
            # The blurred copy is given back before the alignment uses its memory.
            now = room()
            if last == 1 or now is None or fits(
                    mesh_need + keep_bytes, now + (n * s if smooth else 0.0)):
                vertices, faces, _, _ = measure.marching_cubes(
                    blurred, level=level, spacing=(spacing,) * 3)
                return vertices, faces, 1
            log(f"[ALPACA memory] ~{triangles / 1e6:.1f} million triangles need "
                f"{mesh_need / GB:.1f} GB and {(now + (n * s if smooth else 0.0)) / GB:.1f} GB is usable")
            blurred = None
        else:
            log(f"[ALPACA memory] the full-resolution surface mesh needs {need / GB:.1f} GB "
                f"and {(room() or 0) / GB:.1f} GB is usable")
        factor = 2

    while True:
        if smooth:
            small = parallelVolumeOps.gaussian_block_mean(volume, 1.0, factor)
        else:
            small = parallelVolumeOps.block_mean_padded(volume, factor)
        small = small.astype(np.float32, copy=False)
        triangles = count_surface_triangles(small, level)
        mesh_need = alignment_mesh_bytes(triangles, outer_surface)
        if factor >= last or fits(mesh_need + keep_bytes, room()):
            break
        factor += 1
    vertices, faces, _, _ = measure.marching_cubes(small, level=level, spacing=(spacing * factor,) * 3)
    # Sample i of the block mean is centred at i * factor + (factor - 1) / 2 voxels.
    vertices = vertices + np.asarray((factor - 1) / 2.0 * spacing, dtype=vertices.dtype)
    log(f"[ALPACA memory] surface mesh taken at 1/{factor} resolution "
        f"({len(faces) / 1e6:.1f} million triangles, {mesh_need / GB:.1f} GB); "
        f"the aligned volume stays at full resolution")
    return vertices, faces, factor


# ---------------------------------------------------------------------------
# Volume warp
# ---------------------------------------------------------------------------

def _padded_box(volume, pad_low, box_lo, box_hi, fill):
    """``np.pad(volume, ..., constant_values=fill)[box_lo:box_hi]`` without the rest."""
    box = np.empty(tuple(int(b - a) for a, b in zip(box_lo, box_hi)), dtype=volume.dtype)
    box[...] = fill
    source, target = [], []
    for axis in range(3):
        lo = max(int(box_lo[axis]) - int(pad_low[axis]), 0)
        hi = min(int(box_hi[axis]) - int(pad_low[axis]), volume.shape[axis])
        if hi <= lo:
            return box
        source.append(slice(lo, hi))
        start = lo + int(pad_low[axis]) - int(box_lo[axis])
        target.append(slice(start, start + hi - lo))
    box[tuple(target)] = volume[tuple(source)]
    return box


def warp_in_blocks(volume, pad_low, pad_high, fill, matrix, offset, translation,
                   keep_lo, keep_hi, rotate_order, shift_order, cval, out, block=_WARP_BLOCK):
    """rigidAlignment._alpaca_warp_kept_block of the padded volume, written into ``out``
    (the kept block of the canvas) block by block, without making the padded volume.

    Same voxels bit for bit (nearest and linear): every block goes through the same two
    resamplings with global coordinates (parallelVolumeOps.resample_block, ``in_origin``),
    from the box of the padded volume that its samples can touch, one voxel wider on every
    side and cut at the padded volume's own edges.
    """
    volume = np.asarray(volume)
    pad_low = np.asarray(pad_low, dtype=np.int64)
    shape = np.asarray(volume.shape, dtype=np.int64) + pad_low + np.asarray(pad_high, dtype=np.int64)
    matrix = np.asarray(matrix, dtype=np.float64)
    offset = np.broadcast_to(np.asarray(offset, dtype=np.float64), (3,))
    r = np.asarray(translation, dtype=np.float64).reshape(3)
    lo = np.asarray(keep_lo, dtype=np.int64)
    hi = np.asarray(keep_hi, dtype=np.int64)
    if np.any(hi <= lo):
        return

    def _rotated(a, b):
        corners = np.array([[(a, b - 1)[(k >> axis) & 1][axis] for axis in range(3)]
                            for k in range(8)], dtype=np.float64)
        reads = corners @ matrix.T + offset
        box_lo = np.clip(np.floor(reads.min(axis=0)).astype(np.int64) - 2, 0, shape - 1)
        box_hi = np.clip(np.ceil(reads.max(axis=0)).astype(np.int64) + 3, box_lo + 1, shape)
        box = _padded_box(volume, pad_low, box_lo, box_hi, fill)
        return parallelVolumeOps.resample_block(
            box, matrix, offset, a, b - a, rotate_order, mode='constant', cval=cval, in_origin=box_lo)

    for x in range(int(lo[0]), int(hi[0]), block):
        for y in range(int(lo[1]), int(hi[1]), block):
            for z in range(int(lo[2]), int(hi[2]), block):
                a = np.array([x, y, z], dtype=np.int64)
                b = np.minimum(a + block, hi)
                if not np.any(r):
                    piece = _rotated(a, b)
                else:
                    # The band the shift reads, as in rigidAlignment._rigid_warp_kept_block.
                    band_lo = np.clip(np.floor(a - r).astype(np.int64) - 1, 0, shape - 1)
                    band_hi = np.maximum(
                        np.minimum(np.floor(b - 1 - r).astype(np.int64) + 3, shape), band_lo + 1)
                    piece = parallelVolumeOps.resample_block(
                        _rotated(band_lo, band_hi), np.eye(3), -r, a, b - a, shift_order,
                        mode='constant', cval=cval, in_origin=band_lo)
                p, q = a - lo, b - lo
                out[p[0]:q[0], p[1]:q[1], p[2]:q[2]] = piece


def warp_needs_blocks(volume, pad_low, pad_high, keep_lo, keep_hi, rotate_order, shift_order, room):
    """True when the padded copy and the normal warp of this volume do not fit in `room`."""
    if not parallelVolumeOps.fast_ops_enabled() or int(rotate_order) > 1 or int(shift_order) > 1:
        return False   # blocks reproduce the nearest / linear path only
    s = float(volume.dtype.itemsize)
    padded = float(np.prod([float(n) + float(a) + float(b)
                            for n, a, b in zip(volume.shape, pad_low, pad_high)]))
    kept = float(np.prod([max(0.0, float(b) - float(a)) for a, b in zip(keep_lo, keep_hi)]))
    need = padded * s + 2.0 * kept * s + alpacaAhead._VOLUME_THREADS * alpacaAhead._WARP_THREAD_BYTES
    return not fits(need, room)
