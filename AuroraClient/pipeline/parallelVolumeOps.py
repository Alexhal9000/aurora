"""Multi-threaded, exact replacements for slow 3D steps (Aurora 1.9.4+).

1. ``binary_closing_ball(mask, radius)`` is used by edge detection (edgeTools.py). It
   gives the same result as ``skimage.morphology.binary_closing(mask, ball(radius))``.
   skimage dilates and then erodes with the ball footprint itself, so every voxel visits
   every footprint voxel. That costs O(N * r^3) on one core: on a 200^3 volume r=3 took
   0.6 s, r=6 took 4.2 s and r=10 took 21 s. Here both steps come from Euclidean
   distance transforms instead, whose cost does not grow with the radius:

       dilation(A)(x) = 1  <=>  some voxel of A lies within distance r of x
                            <=>  EDT(x to nearest A voxel)       <= r
       erosion(D)(x)  = 1  <=>  no voxel outside D lies within distance r of x
                            <=>  EDT(x to nearest non-D voxel)   >  r

   ``ball(r)`` is the set of integer offsets with dx^2 + dy^2 + dz^2 <= r^2, and both
   transforms measure exact distances between voxel centres, so the two definitions
   pick the same voxels. A squared distance between voxel centres is an integer, and
   the square root of a perfect square is exact in floating point, so the ``<= r``
   tests are exact at the ball surface too. The borders also follow skimage: dilation
   sees nothing beyond the volume, while erosion counts the outside as foreground
   (skimage ``mode='ignore'``; an EDT only finds background inside the array).

   The volume is cut into slabs along the first axis. Each slab is processed with a
   halo of 2r voxels on each cut side: a closed voxel depends on the dilation within r
   of it, and that depends on the mask within r of those voxels. The slabs are then
   independent and run in threads, since SciPy's EDT releases the GIL. Memory is
   bounded per slab (the EDT needs about 20 bytes per voxel of slab plus halo), not
   per volume.

2. ``equalize_adapthist(image, kernel_size, clip_limit, nbins)`` is used by restoration
   (restoreTools.py, CLAHE). It is skimage 0.25's ``equalize_adapthist`` (grayscale
   path) with the same arithmetic in the same order, so results are bit-identical.
   Only the scheduling changes:
     - The per-tile histograms come from one ``np.bincount`` over (tile, bin) pairs
       instead of a Python ``apply_along_axis`` loop over tiles, which was very slow
       for small kernels (many tiles).
     - The multilinear interpolation, which takes most of the time, runs over chunks
       of tiles in threads (NumPy's fancy indexing and arithmetic release the GIL).
       skimage built full-volume int64 and float64 temporaries for this step (more
       than 20 bytes per voxel); here they exist for one chunk at a time.
     - The per-tile histogram clipping (skimage's ``clip_histogram``, a Python call per
       tile, which dominated with small kernels: 100k+ tiles) is ``clip_histograms``: the
       same steps on all tiles at once as array operations, in threaded chunks of tiles.
       Tiles are independent and the integer arithmetic is the same, so the clipped
       histograms are identical (checked against skimage on random histograms).
   ``map_histogram`` is skimage's own function. RGB-like inputs (last axis of length 3 or
   4, which skimage converts through HSV) go straight to skimage.

3. ``affine_transform`` and ``shift`` are used by the rigid volume warp
   (rigidAlignment._apply_scipy_rigid_volume_warp). They give the same voxels as the
   ``scipy.ndimage`` functions of the same name for nearest and linear interpolation of
   3-D volumes, computed in output slabs on threads (see the section below); every
   other case calls SciPy directly.

4. ``block_mean_padded`` is used by the lossy preview (registrationTools.save_as_lossy_nifti,
   written after every edit). It gives the same float64 array as edge padding plus
   ``skimage.measure.block_reduce(..., np.mean)`` for integer volumes (see its section).
   It also serves average pooling at extraction (averagePooling.average_pool_volume).

5. ``gaussian_filter`` and ``gaussian_block_mean`` are used by the automatic threshold at
   extraction (views.ExtractScansView). They give the same arrays as
   ``scipy.ndimage.gaussian_filter`` (and that followed by ``block_mean_padded``) for
   3-D volumes, in threaded slabs with a halo of one kernel radius (see their section).

6. ``minimum_filter``, ``maximum_filter`` and ``binary_erosion`` are used by Align
   Thresholds "Calibrated to Reference" (referenceCalibratedThreshold._EdgeProfile: local
   levels once per scan, one erosion per edge-position evaluation, about 35 per scan).
   They give the same arrays as the ``scipy.ndimage`` functions of the same name (cubic
   ``size`` window, mode 'reflect'; default cross structure, one iteration, border 0)
   for 3-D volumes, in threaded slabs with a halo of the window radius (see their
   section).

Threads: one per logical core, capped by free RAM. AURORA_VOLUME_THREADS=N forces N
threads (1 = serial; the results are the same either way). AURORA_FAST_VOLUME_OPS=0
calls skimage / SciPy directly, as before.
"""

from __future__ import annotations

import math
import numbers
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import ndimage as ndi

# Never more threads than this: the steps are memory-bound and gain little beyond it.
_MAX_THREADS = 16
# Rough working memory per voxel of one slab or chunk (EDT: int32 feature indices for
# 3 axes + float64 distances; CLAHE: int64 mapped values + float64 products), used only
# to keep the thread count down when free RAM is short.
_BYTES_PER_WORK_VOXEL = 24


def fast_ops_enabled():
    """False when AURORA_FAST_VOLUME_OPS=0 asks for the plain skimage calls."""
    return os.environ.get("AURORA_FAST_VOLUME_OPS", "1").strip() != "0"


def plan_threads(n_tasks, work_voxels_per_task=0):
    """Number of threads for n_tasks independent pieces on this machine.

    One per logical core, capped by _MAX_THREADS, by n_tasks and by free RAM (each running
    piece needs about work_voxels_per_task * _BYTES_PER_WORK_VOXEL bytes). Overridden by
    AURORA_VOLUME_THREADS.
    """
    forced = os.environ.get("AURORA_VOLUME_THREADS", "").strip()
    if forced:
        try:
            threads = max(1, int(forced))
        except ValueError:
            threads = 1
    else:
        threads = min(_MAX_THREADS, os.cpu_count() or 1)
        if work_voxels_per_task > 0:
            # Memory new work may use now: the governor's rule (free RAM above the
            # reserve, minus what running batches were promised), not a share of "free".
            try:
                from . import resourceGovernor
                budget = resourceGovernor.memory_budget_bytes()
                if budget is not None:
                    threads = min(threads, max(1, int(budget // (work_voxels_per_task * _BYTES_PER_WORK_VOXEL))))
            except Exception:
                pass
    return max(1, min(threads, n_tasks))


def _run(fn, items, threads):
    """fn over items, in order; in threads when threads > 1."""
    if threads <= 1 or len(items) <= 1:
        return [fn(it) for it in items]
    with ThreadPoolExecutor(max_workers=threads) as ex:
        return list(ex.map(fn, items))


# ---------------------------------------------------------------------------
# Binary closing with a ball footprint (edge detection)
# ---------------------------------------------------------------------------

def _close_block(block, radius):
    """Closing of one block, exact at the block's own borders (skimage border rules)."""
    if not block.any():
        # Nothing to dilate: the closing is empty (erosion of an empty set).
        return np.zeros(block.shape, dtype=bool)
    # Distance from each voxel to the nearest mask voxel (EDT of the complement).
    dilated = ndi.distance_transform_edt(~block) <= radius
    if dilated.all():
        # No background inside the block, and the outside counts as foreground.
        return dilated
    # Distance from each voxel to the nearest background voxel of the dilation.
    return ndi.distance_transform_edt(dilated) > radius


def binary_closing_ball(mask, radius):
    """Same result as skimage.morphology.binary_closing(mask, footprint=ball(radius)).

    mask: 3D array (any dtype; nonzero = foreground). radius: int >= 0. Returns bool.
    See the module docstring for why this is exact and how it is split into threads.
    """
    from skimage import morphology

    radius = int(radius)
    mask = np.asarray(mask)
    if not fast_ops_enabled() or mask.ndim != 3 or radius < 1:
        return morphology.binary_closing(mask, footprint=morphology.ball(radius))
    mask = mask.astype(bool, copy=False)
    n0 = mask.shape[0]
    halo = 2 * radius
    plane = mask.shape[1] * mask.shape[2]

    # Slab thickness: aim for several slabs per thread, but keep the halo (which is
    # computed twice) small next to the slab itself.
    threads = plan_threads(n0, plane * (max(1, n0 // 8) + 2 * halo))
    if threads <= 1:
        return _close_block(mask, radius)
    thickness = max(4 * halo, int(math.ceil(n0 / (threads * 2))))
    if thickness >= n0:
        return _close_block(mask, radius)
    starts = list(range(0, n0, thickness))
    threads = plan_threads(len(starts), plane * (thickness + 2 * halo))

    out = np.empty(mask.shape, dtype=bool)

    def work(s):
        e = min(n0, s + thickness)
        lo, hi = max(0, s - halo), min(n0, e + halo)
        closed = _close_block(mask[lo:hi], radius)
        out[s:e] = closed[s - lo:s - lo + (e - s)]

    _run(work, starts, threads)
    return out


# ---------------------------------------------------------------------------
# CLAHE (restoration)
# ---------------------------------------------------------------------------

def equalize_adapthist(image, kernel_size=None, clip_limit=0.01, nbins=256):
    """skimage.exposure.equalize_adapthist, bit-identical, multi-threaded and lighter.

    Same arguments and return value (float image rescaled to [0, 1]).
    """
    from skimage import exposure

    image = np.asarray(image)
    rgb_like = image.ndim == 3 and image.shape[-1] in (3, 4)
    if not fast_ops_enabled() or rgb_like or image.ndim < 2:
        return exposure.equalize_adapthist(image, kernel_size=kernel_size,
                                           clip_limit=clip_limit, nbins=nbins)

    # --- skimage.exposure._adapthist.equalize_adapthist, grayscale path, unchanged ---
    # These are skimage internals (checked against 0.25.0); if a future skimage moves
    # them, fall back to the plain skimage call rather than fail the restoration.
    try:
        from skimage._shared.utils import _supported_float_type
        from skimage.util import img_as_uint
        from skimage.exposure import rescale_intensity
        from skimage.exposure._adapthist import NR_OF_GRAY, clip_histogram, map_histogram  # noqa: F401
    except ImportError:
        return exposure.equalize_adapthist(image, kernel_size=kernel_size,
                                           clip_limit=clip_limit, nbins=nbins)

    float_dtype = _supported_float_type(image.dtype)
    image = img_as_uint(image)
    image = np.round(rescale_intensity(image, out_range=(0, NR_OF_GRAY - 1))).astype(
        np.min_scalar_type(NR_OF_GRAY)
    )

    if kernel_size is None:
        kernel_size = tuple([max(s // 8, 1) for s in image.shape])
    elif isinstance(kernel_size, numbers.Number):
        kernel_size = (kernel_size,) * image.ndim
    elif len(kernel_size) != image.ndim:
        raise ValueError(f'Incorrect value of `kernel_size`: {kernel_size}')

    kernel_size = [int(k) for k in kernel_size]

    image = _clahe(image, kernel_size, clip_limit, nbins)
    image = image.astype(float_dtype, copy=False)
    return rescale_intensity(image)


# Tiles per chunk of clip_histograms (a chunk's temporaries: a few (tiles, nbins) arrays).
_CLIP_TILES_PER_CHUNK = 4096


def clip_histograms(hist, clip_limit):
    """skimage.exposure._adapthist.clip_histogram applied to every row of ``hist``.

    hist: (tiles, nbins) integer histograms, clipped in place (and returned), exactly as
    ``for t in range(tiles): clip_histogram(hist[t], clip_limit)`` would (skimage 0.25).
    Each step below is skimage's step for one row, written for all rows at once:

      1. Clip bins above the limit and count the excess pixels.
      2. Add the average increment (excess // nbins) to bins below limit - increment.
      3. Set bins between limit - increment and the limit to the limit (taking those
         pixels off the excess).
      4. While pixels are left, sweep index = 0, 1, ...: with step = max(1, bins under
         the limit // excess), add 1 to every under-limit bin at index, index + step, ...
         (under-limit tested before the additions, as skimage does), stop that row once
         its excess is spent; a row whose excess did not change in a full sweep stops.

    Only rows that still have excess take part in step 4, so it usually finishes after one
    or two sweep positions per row.
    """
    nbins = hist.shape[1]
    # 1. skimage: excess = hist[hist > limit]; n_excess = excess.sum() - excess.size * limit
    excess_mask = hist > clip_limit
    n_excess = np.where(excess_mask, hist - clip_limit, 0).sum(axis=1)
    hist[excess_mask] = clip_limit
    # 2. skimage: bin_incr = n_excess // hist.size; upper = limit - bin_incr; low bins += bin_incr
    bin_incr = n_excess // nbins
    upper = clip_limit - bin_incr
    low_mask = hist < upper[:, None]
    n_excess -= low_mask.sum(axis=1) * bin_incr
    hist += low_mask * bin_incr[:, None]
    # 3. skimage: mid bins (upper <= h < limit) set to the limit, n_excess += sum(mid - limit)
    mid_mask = (hist >= upper[:, None]) & (hist < clip_limit)
    n_excess += np.where(mid_mask, hist - clip_limit, 0).sum(axis=1)
    hist[mid_mask] = clip_limit
    del excess_mask, low_mask, mid_mask

    # 4. skimage: "while n_excess > 0" redistribution, rows with excess only.
    positions = np.arange(nbins)
    active = np.flatnonzero(n_excess > 0)
    while active.size:
        h = hist[active]
        left = n_excess[active].copy()
        before_sweep = left.copy()
        running = np.ones(active.size, dtype=bool)
        for index in range(nbins):
            rows = np.flatnonzero(running)
            if rows.size == 0:
                break
            h_rows = h[rows]
            left_rows = left[rows]
            under = h_rows < clip_limit
            step = np.maximum(1, np.count_nonzero(under, axis=1) // left_rows)
            # Bins index, index + step, ... that are under the limit (skimage:
            # hist[index::step][under_mask[index::step]] += 1).
            picked = under & (positions >= index) & ((positions - index) % step[:, None] == 0)
            h[rows] = h_rows + picked
            left[rows] = left_rows - np.count_nonzero(picked, axis=1)
            # skimage: "if n_excess <= 0: break" ends this row's sweep (and its while loop).
            running[rows] = left[rows] > 0
        hist[active] = h
        n_excess[active] = left
        # skimage: rows with excess left sweep again unless a full sweep changed nothing.
        active = active[(left > 0) & (left != before_sweep)]
    return hist


def _clahe(image, kernel_size, clip_limit, nbins):
    """skimage.exposure._adapthist._clahe with batched histograms and threaded,
    chunked interpolation. Comments marked "skimage:" follow the original's steps."""
    from skimage.exposure._adapthist import NR_OF_GRAY, map_histogram

    ndim = image.ndim
    dtype = image.dtype

    # skimage: pad so each dimension is a multiple of the kernel size and starts with
    # half a kernel.
    pad_start_per_dim = [k // 2 for k in kernel_size]
    pad_end_per_dim = [
        (k - s % k) % k + int(np.ceil(k / 2.0))
        for k, s in zip(kernel_size, image.shape)
    ]
    image = np.pad(
        image,
        [[p_i, p_f] for p_i, p_f in zip(pad_start_per_dim, pad_end_per_dim)],
        mode='reflect',
    )

    # skimage: gray value bins.
    bin_size = 1 + NR_OF_GRAY // nbins
    lut = np.arange(NR_OF_GRAY, dtype=np.min_scalar_type(NR_OF_GRAY))
    lut //= bin_size
    image = lut[image]

    # skimage: one contextual region (tile) per row.
    ns_hist = [int(s / k) - 1 for s, k in zip(image.shape, kernel_size)]
    hist_blocks_shape = np.array([ns_hist, kernel_size]).T.flatten()
    hist_blocks_axis_order = np.array(
        [np.arange(0, ndim * 2, 2), np.arange(1, ndim * 2, 2)]
    ).flatten()
    hist_slices = [slice(k // 2, k // 2 + n * k) for k, n in zip(kernel_size, ns_hist)]
    hist_blocks = image[tuple(hist_slices)].reshape(hist_blocks_shape)
    hist_blocks = np.transpose(hist_blocks, axes=hist_blocks_axis_order)
    hist_block_assembled_shape = hist_blocks.shape
    n_tiles = math.prod(ns_hist)
    tile_elements = math.prod(kernel_size)

    kernel_elements = math.prod(kernel_size)
    if clip_limit > 0.0:
        clim = int(np.clip(clip_limit * kernel_elements, 1, None))
    else:
        clim = kernel_elements

    # Histograms of all tiles, a chunk of tiles at a time: bincount of tile * nbins + bin.
    # Equal to skimage's per-tile np.bincount(minlength=nbins), since every bin index is
    # below nbins. (skimage makes the same (tiles, tile_elements) copy with this reshape.)
    hist_blocks = hist_blocks.reshape((n_tiles, -1))
    hist = np.empty((n_tiles, nbins), dtype=np.int64)
    tiles_per_chunk = max(1, (1 << 22) // max(1, tile_elements))
    hist_starts = list(range(0, n_tiles, tiles_per_chunk))

    def count(a):
        b = min(n_tiles, a + tiles_per_chunk)
        ids = hist_blocks[a:b].astype(np.int64)
        ids += (np.arange(a, b, dtype=np.int64) * nbins - a * nbins)[:, None]
        hist[a:b] = np.bincount(ids.reshape(-1), minlength=(b - a) * nbins).reshape(b - a, nbins)

    _run(count, hist_starts, plan_threads(len(hist_starts), tiles_per_chunk * tile_elements))
    del hist_blocks
    # skimage: clip and redistribute each tile's histogram. Same steps as skimage's
    # clip_histogram per tile, done on chunks of tiles at once (clip_histograms below).
    clip_starts = list(range(0, n_tiles, _CLIP_TILES_PER_CHUNK))

    def clip(a):
        clip_histograms(hist[a:a + _CLIP_TILES_PER_CHUNK], clim)

    _run(clip, clip_starts, plan_threads(len(clip_starts), _CLIP_TILES_PER_CHUNK * nbins))
    hist = map_histogram(hist, 0, NR_OF_GRAY - 1, kernel_elements)
    hist = hist.reshape(hist_block_assembled_shape[:ndim] + (-1,))

    # skimage: duplicate leading mappings in each dimension.
    map_array = np.pad(hist, [[1, 1] for _ in range(ndim)] + [[0, 0]], mode='edge')

    # skimage: rearrange the image into blocks (one per row) for the interpolation.
    ns_proc = [int(s / k) for s, k in zip(image.shape, kernel_size)]
    blocks_shape = np.array([ns_proc, kernel_size]).T.flatten()
    blocks_axis_order = np.array(
        [np.arange(0, ndim * 2, 2), np.arange(1, ndim * 2, 2)]
    ).flatten()
    blocks = image.reshape(blocks_shape)
    blocks = np.transpose(blocks, axes=blocks_axis_order)
    blocks_flattened_shape = blocks.shape
    blocks = np.reshape(blocks, (math.prod(ns_proc), math.prod(blocks.shape[ndim:])))
    del image

    # skimage: interpolation coefficients.
    coeffs = np.meshgrid(
        *tuple([np.arange(k) / k for k in kernel_size[::-1]]), indexing='ij'
    )
    coeffs = [np.transpose(c).flatten() for c in coeffs]
    inv_coeffs = [1 - c for dim, c in enumerate(coeffs)]
    edges = list(np.ndindex(*([2] * ndim)))
    edge_maps_all = []
    edge_coeffs_all = []
    for edge in edges:
        edge_maps = map_array[tuple([slice(e, e + n) for e, n in zip(edge, ns_proc)])]
        edge_maps_all.append(edge_maps.reshape((math.prod(ns_proc), -1)))
        edge_coeffs_all.append(np.prod(
            [[inv_coeffs, coeffs][e][d] for d, e in enumerate(edge[::-1])], 0
        ))

    # skimage: sum the contributions of the neighbouring regions, in the same edge order
    # and dtypes, so each block's result is identical. Rows (blocks) are independent and
    # are done in chunks, in threads.
    n_blocks, block_elements = blocks.shape
    result = np.empty(blocks.shape, dtype=dtype)
    # About 4M voxels per chunk keeps the temporaries small; at least a few chunks per thread.
    rows_per_chunk = max(1, min(n_blocks, (1 << 22) // max(1, block_elements)))
    threads = plan_threads(max(1, n_blocks // rows_per_chunk), rows_per_chunk * block_elements)
    rows_per_chunk = max(1, min(rows_per_chunk, int(math.ceil(n_blocks / (threads * 4)))))
    starts = list(range(0, n_blocks, rows_per_chunk))

    def work(s):
        e = min(n_blocks, s + rows_per_chunk)
        b = blocks[s:e]
        acc = np.zeros(b.shape, dtype=np.float32)
        for edge_maps, edge_coeffs in zip(edge_maps_all, edge_coeffs_all):
            edge_mapped = np.take_along_axis(edge_maps[s:e], b, axis=-1)
            acc += (edge_mapped * edge_coeffs).astype(acc.dtype)
        result[s:e] = acc.astype(dtype)

    _run(work, starts, threads)
    del blocks

    # skimage: rebuild the image from blocks and undo the padding.
    result = result.reshape(blocks_flattened_shape)
    blocks_axis_rebuild_order = np.array(
        [np.arange(0, ndim), np.arange(ndim, ndim * 2)]
    ).T.flatten()
    result = np.transpose(result, axes=blocks_axis_rebuild_order)
    padded_shape = [n * k for n, k in zip(ns_proc, kernel_size)]
    result = result.reshape(padded_shape)
    unpad_slices = tuple(
        [
            slice(p_i, s - p_f)
            for p_i, p_f, s in zip(pad_start_per_dim, pad_end_per_dim, padded_shape)
        ]
    )
    return result[unpad_slices]


# ---------------------------------------------------------------------------
# Affine resampling and shifts (rigid warps)
# ---------------------------------------------------------------------------
#
# SciPy resamples every output voxel o from the input alone, at the coordinate
#     c[h] = ((o0 * M[h, 0] + o1 * M[h, 1]) + o2 * M[h, 2]) + offset[h]
# (float64, in that order). The output is cut into slabs of rows; each slab builds
# exactly those coordinates from its *global* row indices and resamples them with
# ``scipy.ndimage.map_coordinates``, the same C routine (same interpolation, same
# boundary handling) that ``affine_transform`` runs. Same coordinates bit for bit,
# same routine: the same voxels, by construction. The slabs run in threads (NumPy's
# arithmetic and SciPy's resampling release the GIL).
#
# (Passing each slab ``offset + M[:, 0] * r0`` instead would reorder that sum and
# change the last bit of some coordinates; float64 tests show it, so it is not used.)
#
# ``shift(x, s)`` equals ``affine_transform(x, I, offset=-s)`` voxel for voxel
# (tested for orders 0 and 1, float32/float64/uint16), so it uses the same path.
#
# Only nearest (order 0) and linear (order 1) interpolation of 3-D volumes take this
# path: those orders have no spline prefilter, which spans the whole volume. Every
# other case (cubic splines, other ranks, matrix forms other than 3x3, a
# caller-supplied output array) is passed to SciPy unchanged, as is everything when
# AURORA_FAST_VOLUME_OPS=0. Tests: pipeline/tests/test_parallel_affine_transform.py.

# Output voxels per slab: bounds the per-thread coordinate arrays (~56 bytes/voxel).
_RESAMPLE_SLAB_VOXELS = 2_000_000
_RESAMPLE_BYTES_PER_VOXEL = 56


def _linear_3d_eligible(input, order, output):
    return (
        fast_ops_enabled()
        and int(order) in (0, 1)
        and np.ndim(input) == 3
        and (output is None or isinstance(output, (type, np.dtype, str)))
    )


def _resample_slabs(input, matrix, offset, shape, out_dtype, order, mode, cval,
                    out_origin=(0, 0, 0), in_origin=(0, 0, 0)):
    """Exact slab-parallel equivalent of ``ndi.affine_transform`` (orders 0 and 1, 3-D).

    ``out_origin``: global index of the block's first output voxel (the block is
    rows/columns/planes ``out_origin + [0, shape)`` of the full SciPy output).
    ``in_origin``: global index of ``input[0, 0, 0]`` when ``input`` is a sub-block of
    the conceptual full input. Coordinates are built from global indices in SciPy's
    order, then re-based by subtracting the integer ``in_origin``. For a sample inside
    the block (coordinate ≥ origin ≥ 0) that subtraction is exact in floating point,
    so the fractional part, and with it every interpolation weight, is unchanged.
    """
    out = np.empty(shape, dtype=out_dtype)
    oo = [float(v) for v in out_origin]
    io = [float(v) for v in in_origin]
    rows_per_slab = max(1, _RESAMPLE_SLAB_VOXELS // max(1, shape[1] * shape[2]))
    edges = list(range(0, shape[0], rows_per_slab)) + [shape[0]]
    slabs = list(zip(edges[:-1], edges[1:]))
    threads = plan_threads(len(slabs))
    try:
        import psutil
        free = psutil.virtual_memory().available
        per = rows_per_slab * shape[1] * shape[2] * _RESAMPLE_BYTES_PER_VOXEL
        threads = max(1, min(threads, int(free * 0.5 // max(per, 1))))
    except Exception:
        pass
    i1 = (np.arange(shape[1], dtype=np.float64) + oo[1])[None, :, None]
    i2 = (np.arange(shape[2], dtype=np.float64) + oo[2])[None, None, :]

    def _slab(bounds):
        r0, r1 = bounds
        i0 = (np.arange(r0, r1, dtype=np.float64) + oo[0])[:, None, None]
        coords = np.empty((3, r1 - r0, shape[1], shape[2]), dtype=np.float64)
        for h in range(3):
            # SciPy's order: ((o0*M[h,0] + o1*M[h,1]) + o2*M[h,2]) + offset[h].
            np.add(i0 * matrix[h, 0] + i1 * matrix[h, 1], i2 * matrix[h, 2], out=coords[h])
            coords[h] += offset[h]
            if io[h]:
                coords[h] -= io[h]
        ndi.map_coordinates(input, coords, output=out[r0:r1], order=order, mode=mode,
                            cval=cval, prefilter=False)

    _run(_slab, slabs, threads)
    return out


def resample_block(input, matrix, offset, out_origin, out_shape, order, mode="constant",
                   cval=0.0, in_origin=(0, 0, 0), output_dtype=None):
    """
    One block of ``scipy.ndimage.affine_transform(full_input, matrix, offset, ...)``:
    the output voxels ``out_origin + [0, out_shape)``, without computing the rest.

    ``input`` is ``full_input`` itself (``in_origin`` zero) or its sub-block starting at
    ``in_origin``. A sub-block must hold every voxel the requested outputs sample plus
    one voxel of margin, except where it reaches the full input's own edges (whose
    boundary handling is then the same). Nearest or linear interpolation, 3-D only.
    """
    if int(order) not in (0, 1) or np.ndim(input) != 3:
        raise ValueError("resample_block supports 3-D nearest/linear resampling only")
    shape = tuple(int(s) for s in out_shape)
    out_dtype = np.dtype(output_dtype) if output_dtype is not None else np.asarray(input).dtype
    if min(shape) <= 0:
        return np.empty(tuple(max(0, s) for s in shape), dtype=out_dtype)
    return _resample_slabs(
        np.asarray(input), np.asarray(matrix, dtype=np.float64),
        np.broadcast_to(np.asarray(offset, dtype=np.float64), (3,)).copy(),
        shape, out_dtype, int(order), mode, cval, out_origin=out_origin, in_origin=in_origin,
    )


def affine_transform(input, matrix, offset=0.0, output_shape=None, output=None, order=3,
                     mode="constant", cval=0.0, prefilter=True):
    """Same voxels as ``scipy.ndimage.affine_transform``; nearest/linear 3-D in threaded slabs."""
    input = np.asarray(input)
    matrix_a = np.asarray(matrix, dtype=np.float64)
    shape = tuple(int(s) for s in (output_shape if output_shape is not None else input.shape))
    if (
        not _linear_3d_eligible(input, order, output)
        or matrix_a.shape != (3, 3)
        or len(shape) != 3
        or plan_threads(shape[0]) <= 1
    ):
        return ndi.affine_transform(input, matrix, offset=offset, output_shape=output_shape,
                                    output=output, order=order, mode=mode, cval=cval,
                                    prefilter=prefilter)
    offset_v = np.broadcast_to(np.asarray(offset, dtype=np.float64), (3,)).copy()
    out_dtype = np.dtype(output) if output is not None else input.dtype
    return _resample_slabs(input, matrix_a, offset_v, shape, out_dtype, int(order), mode, cval)


def shift(input, shift, output=None, order=3, mode="constant", cval=0.0, prefilter=True):
    """Same voxels as ``scipy.ndimage.shift``; nearest/linear 3-D as ``affine_transform(I, -shift)``."""
    input = np.asarray(input)
    if not _linear_3d_eligible(input, order, output) or plan_threads(input.shape[0]) <= 1:
        return ndi.shift(input, shift, output=output, order=order, mode=mode, cval=cval,
                         prefilter=prefilter)
    s = np.broadcast_to(np.asarray(shift, dtype=np.float64), (3,))
    out_dtype = np.dtype(output) if output is not None else input.dtype
    return _resample_slabs(input, np.eye(3), -s, tuple(input.shape), out_dtype, int(order), mode, cval)


# ---------------------------------------------------------------------------
# Edge-padded block mean (lossy preview downsampling)
# ---------------------------------------------------------------------------
#
# ``RegistrationTools.save_as_lossy_nifti`` pads the volume with ``np.pad(mode='edge')``
# to a multiple of the factor ``f`` and mean-pools f x f x f blocks with
# ``skimage.measure.block_reduce(..., func=np.mean)``. For integer and boolean volumes
# ``np.mean`` sums each block in float64 and divides by f^3. Every partial sum is an
# integer below 2^53 (f^3 values of at most 32 bits), so it is exact in float64 in any
# order: summing in int64 and converting once gives the same float64 sum, and the one
# division by f^3 is the same correctly rounded IEEE operation. The result is therefore
# bit-identical. The work runs in slabs of output rows on threads (NumPy reductions
# release the GIL), padding each slab itself, so the padded full-size copy and the
# float64 view arithmetic of block_reduce are never built. Edge padding of a slab gives
# the same voxels as edge padding of the whole volume: along the last two axes the slab
# shares the volume's edges, and along the first axis only the last slab is padded, with
# the volume's last row. Floating-point or 64-bit integer volumes (where the order of
# summation could change the last bit) use the original two calls.
# Tests: pipeline/tests/test_block_mean_padded.py.

# Output voxels per slab (each needs ~8 int64 + 8 float64 bytes per output voxel).
_BLOCK_MEAN_SLAB_OUTPUT_VOXELS = 1_000_000


def _block_mean_reference(image, factor):
    """The original computation: edge pad to a multiple of factor, then block_reduce mean."""
    from skimage import measure
    sh = image.shape
    pad_widths = [(0, math.ceil(s / factor) * factor - s) for s in sh]
    padded = np.pad(image, pad_widths, mode='edge')
    return measure.block_reduce(padded, block_size=(factor,) * image.ndim, func=np.mean)


def block_mean_padded(image, factor):
    """
    Same float64 array as ``block_reduce(np.pad(image, to multiple of factor, 'edge'),
    (factor,)*3, np.mean)``, for 3-D integer/bool volumes, in threaded slabs.
    Everything else goes to the original computation.
    """
    image = np.asarray(image)
    f = int(factor)
    eligible = (
        fast_ops_enabled()
        and image.ndim == 3
        and f >= 1
        and (image.dtype == np.bool_
             or (np.issubdtype(image.dtype, np.integer) and image.dtype.itemsize <= 4))
        and min(image.shape) > 0
    )
    if not eligible:
        return _block_mean_reference(image, f)

    n0, n1, n2 = image.shape
    out_shape = tuple(math.ceil(s / f) for s in image.shape)
    out = np.empty(out_shape, dtype=np.float64)
    acc = _block_mean_accumulator(image.dtype, f)
    rows_per_slab = max(1, _BLOCK_MEAN_SLAB_OUTPUT_VOXELS // max(1, out_shape[1] * out_shape[2]))
    edges = list(range(0, out_shape[0], rows_per_slab)) + [out_shape[0]]
    slabs = list(zip(edges[:-1], edges[1:]))

    def _slab(bounds):
        r0, r1 = bounds
        _block_mean_rows(image[r0 * f:min(r1 * f, n0)], f, r1 - r0, out_shape, acc, out[r0:r1])

    _run(_slab, slabs, plan_threads(len(slabs), rows_per_slab * out_shape[1] * out_shape[2]))
    return out


def _block_mean_accumulator(dtype, f):
    """Integer accumulator wide enough for f^3 values of this dtype (no overflow)."""
    if dtype == np.bool_:
        largest = 1
    else:
        info = np.iinfo(dtype)
        largest = max(abs(int(info.min)), abs(int(info.max)))
    return np.int32 if (f ** 3) * largest < 2 ** 31 else np.int64


def _block_mean_rows(block, f, out_rows, out_shape, acc, out):
    """Block means of `block` (input rows for `out_rows` output rows, the last slab possibly
    short) into `out`, edge-padding the block itself to (out_rows*f, out_shape[1]*f,
    out_shape[2]*f)."""
    n1, n2 = block.shape[1], block.shape[2]
    pad_widths = ((0, out_rows * f - block.shape[0]),
                  (0, out_shape[1] * f - n1),
                  (0, out_shape[2] * f - n2))
    if any(p for _, p in pad_widths):
        block = np.pad(block, pad_widths, mode='edge')
    # Sum the f offsets along each axis in turn (strided slices, integer adds).
    sums = None
    for k in range(f):
        part = block[:, :, k::f]
        sums = part.astype(acc, copy=True) if sums is None else np.add(sums, part, out=sums, dtype=acc)
    rows = None
    for k in range(f):
        part = sums[:, k::f]
        rows = part.copy() if rows is None else np.add(rows, part, out=rows)
    total = None
    for k in range(f):
        part = rows[k::f]
        total = part.copy() if total is None else np.add(total, part, out=total)
    np.divide(total, float(f ** 3), out=out)


# ---------------------------------------------------------------------------
# Gaussian blur (extraction threshold)
# ---------------------------------------------------------------------------
#
# ``scipy.ndimage.gaussian_filter(image, sigma)`` (mode 'reflect', truncate 4) filters
# along axis 0, then axis 1, then axis 2, each pass written into an array of the
# input's dtype. Along axis 0 an output row depends only on the input rows within the
# kernel radius r = int(4 * sigma + 0.5) of it (reflected at the volume's own first and
# last rows); the passes along axes 1 and 2 stay inside each row. So a slab of rows
# [a, b) filtered on its own together with r rows of real neighbours on each cut side
# (none beyond the volume, where SciPy's reflection applies exactly as for the whole
# volume) gives the same rows bit for bit, including the rounding of each pass into
# the output dtype: the same C routine sees the same numbers in the same order. Slabs
# run in threads (SciPy's filters release the GIL). Extraction blurs every scan with
# sigma 2 before its automatic threshold; on the 925 x 437 x 428 C57 skull this took
# 3.0 s on one core and 1.2 s on 4.
# Tests: pipeline/tests/test_parallel_gaussian.py.

def _gaussian_eligible(image, sigma):
    return (
        fast_ops_enabled()
        and image.ndim == 3
        and min(image.shape) > 0
        and isinstance(sigma, numbers.Real)
        and float(sigma) > 0
        and (np.issubdtype(image.dtype, np.integer) or np.issubdtype(image.dtype, np.floating))
    )


def _gaussian_slab_rows(n0, radius, threads, multiple=1):
    """Rows per slab: about two slabs per thread, at least 4 radii (halo overhead <= 50%),
    rounded up to `multiple`."""
    rows = max(-(-n0 // max(1, 2 * threads)), 4 * radius, 1)
    return -(-rows // multiple) * multiple


def gaussian_filter(image, sigma):
    """Same array as ``scipy.ndimage.gaussian_filter(image, sigma)`` (mode 'reflect',
    truncate 4, output in the input's dtype) for 3-D volumes, in threaded slabs."""
    image = np.asarray(image)
    if not _gaussian_eligible(image, sigma):
        return ndi.gaussian_filter(image, sigma=sigma)
    n0 = image.shape[0]
    radius = int(4.0 * float(sigma) + 0.5)
    threads = plan_threads(max(1, n0 // max(1, 4 * radius)), image[:1].size * (4 * radius + 2))
    if threads <= 1:
        return ndi.gaussian_filter(image, sigma=sigma)
    rows = _gaussian_slab_rows(n0, radius, threads)
    edges = list(range(0, n0, rows)) + [n0]
    out = np.empty_like(image)

    def _slab(bounds):
        a, b = bounds
        lo, hi = max(0, a - radius), min(n0, b + radius)
        blurred = ndi.gaussian_filter(image[lo:hi], sigma=sigma)
        out[a:b] = blurred[a - lo:b - lo]

    _run(_slab, list(zip(edges[:-1], edges[1:])), threads)
    return out


def gaussian_block_mean(image, sigma, factor):
    """
    Same float64 array as ``block_mean_padded(scipy.ndimage.gaussian_filter(image, sigma),
    factor)`` (that is, edge padding to a multiple of the factor plus
    ``block_reduce(..., np.mean)``) for 3-D integer volumes of at most 32 bits, without
    holding the full-size blurred volume: each slab of rows (a multiple of the factor) is
    blurred with its halo and block-averaged right away. Only the last slab is short, and
    edge-padding it repeats the volume's last blurred row, as padding the whole volume does.
    """
    image = np.asarray(image)
    f = int(factor)
    eligible = (
        _gaussian_eligible(image, sigma) and f >= 1
        and np.issubdtype(image.dtype, np.integer) and image.dtype.itemsize <= 4
    )
    if not eligible:
        return block_mean_padded(ndi.gaussian_filter(image, sigma=sigma), f)
    n0 = image.shape[0]
    radius = int(4.0 * float(sigma) + 0.5)
    threads = plan_threads(max(1, n0 // max(1, 4 * radius)), image[:1].size * (4 * radius + 2 * f) * 3)
    out_shape = tuple(math.ceil(s / f) for s in image.shape)
    out = np.empty(out_shape, dtype=np.float64)
    acc = _block_mean_accumulator(image.dtype, f)
    rows = _gaussian_slab_rows(n0, radius, threads, multiple=f)
    edges = list(range(0, n0, rows)) + [n0]

    def _slab(bounds):
        a, b = bounds
        lo, hi = max(0, a - radius), min(n0, b + radius)
        blurred = ndi.gaussian_filter(image[lo:hi], sigma=sigma)[a - lo:b - lo]
        r0 = a // f
        r1 = math.ceil(b / f)
        _block_mean_rows(blurred, f, r1 - r0, out_shape, acc, out[r0:r1])

    _run(_slab, list(zip(edges[:-1], edges[1:])), threads)
    return out


# ---------------------------------------------------------------------------
# Local minimum / maximum and binary erosion in slabs (Align Thresholds)
# ---------------------------------------------------------------------------
# Align Thresholds "Calibrated to Reference" measures where a threshold sits on the
# specimen's edges (referenceCalibratedThreshold): a minimum and a maximum filter of the
# blurred sample give the local levels once per scan, and every evaluation of the edge
# position erodes the mask once (about 35 per scan, on up to 12 million voxels).
#
# Why slabs are exact. Each output voxel of these filters depends only on the input
# within the window around it: ``size // 2`` voxels for the cubic min / max window and
# 1 voxel for the erosion with SciPy's default cross structure. Each slab of rows along
# the first axis is filtered with that many extra rows (halo) on each side that has a
# neighbour, and only its own rows are kept. A kept row is then at least one window
# radius away from any cut, so it sees exactly the input SciPy sees; at the volume's own
# first and last rows the slab edge is the volume edge, so the boundary rule (mode
# 'reflect' for min / max, border_value 0 for the erosion) applies as in SciPy. Along
# the other two axes each slab holds whole rows. Min / max and erosion do no arithmetic,
# so there is no rounding to reproduce. SciPy's filters release the GIL, so the slabs
# run in threads.
# Tests: pipeline/tests/test_parallel_edge_filters.py.

# Below this many voxels a single SciPy call is about as fast as starting threads.
_EDGE_FILTER_MIN_VOXELS = 1_000_000


def _slab_filter(image, halo, fn, out_dtype):
    """``fn(image)`` for a 3-D array, computed in threaded slabs with ``halo`` rows of
    context (fn must depend on at most ``halo`` neighbouring rows along axis 0), or None
    when one call is as good (small volume, one thread, fast ops off)."""
    if not fast_ops_enabled() or image.ndim != 3 or image.size < _EDGE_FILTER_MIN_VOXELS:
        return None
    n0 = image.shape[0]
    # Working memory per slab: the slab with its halo, plus SciPy's output (and, for the
    # separable min / max, one intermediate) of the same size.
    threads = plan_threads(max(1, n0 // max(1, 4 * halo)), image[:1].size * (4 * halo + 2) * 3)
    if threads <= 1:
        return None
    rows = _gaussian_slab_rows(n0, halo, threads)
    edges = list(range(0, n0, rows)) + [n0]
    out = np.empty(image.shape, dtype=out_dtype)

    def _slab(bounds):
        a, b = bounds
        lo, hi = max(0, a - halo), min(n0, b + halo)
        out[a:b] = fn(image[lo:hi])[a - lo:b - lo]

    _run(_slab, list(zip(edges[:-1], edges[1:])), threads)
    return out


def _cubic_size(size):
    """The int window edge of a cubic ``size`` (int, or the same int on all 3 axes), or None."""
    if isinstance(size, numbers.Integral):
        size = int(size)
    elif isinstance(size, (tuple, list)) and len(size) == 3 and len(set(size)) == 1 \
            and isinstance(size[0], numbers.Integral):
        size = int(size[0])
    else:
        return None
    return size if size >= 1 else None


def minimum_filter(image, size):
    """Same array as ``scipy.ndimage.minimum_filter(image, size=size)`` (cubic window,
    mode 'reflect'), in threaded slabs for 3-D volumes."""
    image = np.asarray(image)
    edge = _cubic_size(size)
    out = None
    if edge is not None:
        out = _slab_filter(image, edge // 2, lambda block: ndi.minimum_filter(block, size=edge), image.dtype)
    return out if out is not None else ndi.minimum_filter(image, size=size)


def maximum_filter(image, size):
    """Same array as ``scipy.ndimage.maximum_filter(image, size=size)`` (cubic window,
    mode 'reflect'), in threaded slabs for 3-D volumes."""
    image = np.asarray(image)
    edge = _cubic_size(size)
    out = None
    if edge is not None:
        out = _slab_filter(image, edge // 2, lambda block: ndi.maximum_filter(block, size=edge), image.dtype)
    return out if out is not None else ndi.maximum_filter(image, size=size)


def binary_erosion(mask):
    """Same array as ``scipy.ndimage.binary_erosion(mask)`` (default cross structure,
    one iteration, border_value 0), in threaded slabs for 3-D volumes."""
    mask = np.asarray(mask)
    out = _slab_filter(mask, 1, ndi.binary_erosion, bool)
    return out if out is not None else ndi.binary_erosion(mask)


# ---------------------------------------------------------------------------
# Scans side by side (the "Optimized" progress capsule)
# ---------------------------------------------------------------------------
# Batch tools that process whole scans independently run several of them at once on
# threads. How many is decided in one place for every tool since 2.0.3:
# pipeline/resourceGovernor.py (plan_workers: free RAM above a reserve, each tool's formula
# corrected by what its runs really used on this computer, re-checked while the batch
# runs). plan_scan_workers is kept as the name the tools already call; it only forwards.

def plan_scan_workers(n_scans, peak_bytes_per_scan, max_workers, env_var, task='scan', tool=None,
                      shared_bytes=0):
    """How many scans a batch tool processes at once, and its resource tier.

    n_scans: scans to process; peak_bytes_per_scan: estimated working memory of the largest
    one (0 or less = unknown); max_workers: the tool's cap; env_var: name of the variable
    that forces N (1 = one at a time); task: word for the tier reason ("scan to clean");
    tool: the key the tool's memory measurements are kept under (default: derived from
    env_var, e.g. AURORA_REGISTERED_CLEANUP_WORKERS -> "registered_cleanup"); shared_bytes:
    memory the batch holds once, whatever the number of scans (a shared reference).
    Returns ``(workers, tier)``; tier ``{level, reason}`` uses the DINO-Reg levels for the
    "Optimized" capsule: generous = RAM allows every scan the cores and the cap allow,
    standard = RAM lowers it but still more than one at a time, limited = one at a time
    because of RAM or a single core. Only speed differs between levels.

    The rule itself is resourceGovernor.plan_workers (see there). Run the batch inside
    ``resourceGovernor.batch(tool, workers, tier, peak_bytes_per_scan, n_scans)`` so each
    scan's start is re-checked against the memory free at that moment.
    """
    from . import resourceGovernor
    return resourceGovernor.plan_workers(
        tool or scan_tool_key(env_var), n_scans, peak_bytes_per_scan, max_workers, env_var, task,
        shared_bytes=shared_bytes)


def scan_tool_key(env_var):
    """The governor's key for a tool known only by its worker variable."""
    name = str(env_var or 'scan_batch').lower()
    if name.startswith('aurora_'):
        name = name[len('aurora_'):]
    if name.endswith('_workers'):
        name = name[:-len('_workers')]
    return name or 'scan_batch'
