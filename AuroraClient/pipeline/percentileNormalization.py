"""Exact, faster building blocks of Percentile Normalization (Intensity Normalization menu).

``MatchHistogramView.match_histogram_percentile_normalize`` clips each scan to its
[p_low, p_high] percentiles (counted over every voxel) and maps that range linearly onto
the dtype's full range. These two functions give the same numbers as the original code,
bit for bit, using more cores and less memory:

1. ``percentiles_like_numpy(data, qs)``: the values of ``np.percentile(data.reshape(-1), q)``
   (method 'linear'), as np.float64 scalars like NumPy returns them. NumPy partitions a
   full copy of the volume for every call (1.5 s each on a 1.7e8-voxel uint16 scan, plus
   a C-order copy of Fortran-ordered NIfTI data). For 8/16-bit integer volumes the order
   statistics are read from a voxel-value histogram instead (np.bincount over threaded
   chunks): NumPy's result for q interpolates between the sorted values at positions
   floor(v) and floor(v) + 1, v = (n - 1) q / 100. When the sorted values from position
   floor(v) - 1 to floor(v) + 2 are all equal (the usual case on CT/MRI volumes with
   millions of voxels per grey level), the interpolation of two equal numbers is that
   number exactly in NumPy's lerp, so the histogram answer is NumPy's answer; the window
   of four positions also covers any rounding of v. Otherwise np.percentile itself is
   called for that q. Other dtypes always call np.percentile.

2. ``percentile_normalize_voxels(data, p_low, p_high, dtype)``: the original element-wise
   expression (float32 cast, clip to the percentiles, scale to the output range, clip,
   cast back), evaluated on slabs in threads (NumPy's element-wise ufuncs release the
   GIL). Each output voxel goes through exactly the same operations with the same
   dtypes (p_low/p_high are np.float64, so NumPy 2 computes in float64 as before), so
   the result is identical; the float64 temporaries exist per slab (a few MB) instead of
   three full-size copies (24 bytes per voxel). The output keeps the input's memory
   order, like the original ``astype``.

Threads: parallelVolumeOps.plan_threads (AURORA_VOLUME_THREADS=N forces N; 1 = serial).
AURORA_FAST_VOLUME_OPS=0 runs the original calls. Tests:
pipeline/tests/test_percentile_normalization.py.
"""

from __future__ import annotations

import numpy as np

from .parallelVolumeOps import _run, fast_ops_enabled, plan_threads

# Elements per chunk for the histogram and per slab for the mapping.
_CHUNK_ELEMENTS = 4_000_000
_SMALL_INT_DTYPES = (np.uint8, np.int8, np.uint16, np.int16)


def _flat_view(data):
    """A 1-D view of a contiguous array in its memory order (no copy), or None."""
    if data.flags['C_CONTIGUOUS'] or data.flags['F_CONTIGUOUS']:
        return data.ravel(order='K')
    return None


def _value_counts(flat):
    """Counts of each value of a 1-D 8/16-bit integer array, index = value - dtype min."""
    info = np.iinfo(flat.dtype)
    n_bins = int(info.max) - int(info.min) + 1
    as_unsigned = flat.view(np.dtype(flat.dtype.str.replace('i', 'u')))
    edges = list(range(0, flat.size, _CHUNK_ELEMENTS)) + [flat.size]
    chunks = list(zip(edges[:-1], edges[1:]))

    def _count(bounds):
        a, b = bounds
        return np.bincount(as_unsigned[a:b], minlength=n_bins)

    counts = np.zeros(n_bins, dtype=np.int64)
    for part in _run(_count, chunks, plan_threads(len(chunks))):
        counts += part
    if info.min < 0:
        # Signed values were counted by their two's-complement bit pattern: negative values
        # sit in the upper half. Rotate so index 0 is the most negative value.
        counts = np.roll(counts, -(n_bins // 2))
    return counts, int(info.min)


def percentiles_like_numpy(data, qs):
    """[np.percentile(data.reshape(-1), q) for q in qs], as np.float64 scalars."""
    data = np.asarray(data)
    qs = [float(q) for q in qs]
    flat = _flat_view(data) if data.size else None
    if (not fast_ops_enabled() or flat is None or data.dtype not in _SMALL_INT_DTYPES
            or not data.dtype.isnative or any(not 0.0 <= q <= 100.0 for q in qs)):
        return [np.percentile(data.reshape(-1), q) for q in qs]
    counts, value_min = _value_counts(flat)
    cumulative = np.cumsum(counts)
    n = int(cumulative[-1])

    def order_statistic(position):
        position = min(max(position, 0), n - 1)
        # Smallest value whose cumulative count exceeds the 0-based position.
        return int(np.searchsorted(cumulative, position, side='right')) + value_min

    results = [None] * len(qs)
    undecided = []
    for i, q in enumerate(qs):
        virtual = (q / 100.0) * (n - 1)
        k = int(np.floor(virtual))
        window = {order_statistic(k + d) for d in (-1, 0, 1, 2)}
        if len(window) == 1:
            results[i] = np.float64(window.pop())
        else:
            undecided.append(i)
    if undecided:
        # One NumPy call (one partition) for every q the histogram could not settle.
        values = np.percentile(data.reshape(-1), [qs[i] for i in undecided])
        for i, value in zip(undecided, values):
            results[i] = value
    return results


def _normalize_block(block, p_low, p_high, out_min, out_max, dtype):
    """The original expression of match_histogram_percentile_normalize, on one block."""
    clipped = np.clip(block.astype(np.float32), p_low, p_high)
    scaled = (clipped - p_low) / (p_high - p_low)
    normalized = (scaled * (out_max - out_min) + out_min)
    normalized = np.clip(normalized, out_min, out_max)
    return normalized.astype(dtype)


def percentile_normalize_voxels(data, p_low, p_high, dtype):
    """Same array as the original percentile mapping of `data` to `dtype`'s output range."""
    data = np.asarray(data)
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.integer):
        out_min, out_max = 0, np.iinfo(dtype).max
    else:
        out_min, out_max = 0.0, 1.0
    if not fast_ops_enabled() or data.ndim < 2 or data.size < 2 * _CHUNK_ELEMENTS:
        return _normalize_block(data, p_low, p_high, out_min, out_max, dtype)
    # Slabs along the slowest axis of the memory layout, output in the same layout.
    axis = data.ndim - 1 if (data.flags['F_CONTIGUOUS'] and not data.flags['C_CONTIGUOUS']) else 0
    out = np.empty_like(data, dtype=dtype)
    per_index = max(1, data.size // data.shape[axis])
    step = max(1, _CHUNK_ELEMENTS // per_index)
    edges = list(range(0, data.shape[axis], step)) + [data.shape[axis]]
    index = [slice(None)] * data.ndim

    def _slab(bounds):
        sl = list(index)
        sl[axis] = slice(bounds[0], bounds[1])
        sl = tuple(sl)
        out[sl] = _normalize_block(data[sl], p_low, p_high, out_min, out_max, dtype)

    slabs = list(zip(edges[:-1], edges[1:]))
    _run(_slab, slabs, plan_threads(len(slabs), step * per_index * 3))
    return out
