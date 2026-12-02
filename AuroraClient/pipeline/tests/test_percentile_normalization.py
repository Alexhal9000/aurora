"""Percentile Normalization's faster steps must not change a single value.

``percentileNormalization.percentiles_like_numpy`` is compared with
``np.percentile(data.reshape(-1), q)`` (value and type, np.float64), and
``percentile_normalize_voxels`` with the original element-wise expression of
``MatchHistogramView.match_histogram_percentile_normalize`` (float32 cast, clip, scale,
clip, cast back), frozen below. Inputs: uint8, int8, uint16, int16 (histogram path) and
int32, float32 (NumPy path); smooth objects with many voxels per grey level (the
histogram settles the value) and sparse random values (it must fall back to NumPy);
percentiles 0, 0.1, 2, 25, 50, 98.2, 99.5, 99.99, 100; C order, Fortran order and a
strided view; small chunks so the threaded paths run. "Same" means same dtype, shape,
memory order and bytes. AURORA_FAST_VOLUME_OPS=0 must reach the original calls.

Only numpy is needed (no Django).
Run from AuroraClient:  python manage.py test pipeline.tests.test_percentile_normalization
"""

import os
import unittest
from unittest import mock

import numpy as np

from pipeline import percentileNormalization as pn


QS = (0, 0.1, 2, 25, 50, 98.2, 99.5, 99.99, 100)


def _original_mapping(scan_data, p_low, p_high, dtype):
    """match_histogram_percentile_normalize before 2026-11-26 (verbatim arithmetic)."""
    clipped = np.clip(scan_data.astype(np.float32), p_low, p_high)
    if np.issubdtype(dtype, np.integer):
        out_min = 0
        out_max = np.iinfo(dtype).max
    else:
        out_min = 0.0
        out_max = 1.0
    scaled = (clipped - p_low) / (p_high - p_low)
    normalized_data = (scaled * (out_max - out_min) + out_min)
    normalized_data = np.clip(normalized_data, out_min, out_max)
    return normalized_data.astype(dtype)


def _same(a, b):
    return (a.dtype == b.dtype and a.shape == b.shape
            and a.flags['F_CONTIGUOUS'] == b.flags['F_CONTIGUOUS']
            and a.tobytes(order='A') == b.tobytes(order='A'))


class PercentileNormalizationTests(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(20261126)
        patcher = mock.patch.object(pn, '_CHUNK_ELEMENTS', 997)
        patcher.start()
        self.addCleanup(patcher.stop)
        env = mock.patch.dict(os.environ, {'AURORA_VOLUME_THREADS': '3'})
        env.start()
        self.addCleanup(env.stop)

    def _volumes(self, dtype):
        shape = (37, 29, 31)
        grid = np.indices(shape).astype(np.float64)
        r = np.sqrt(((grid - 15.0) ** 2).sum(axis=0))
        if np.issubdtype(dtype, np.integer):
            info = np.iinfo(dtype)
            lo, hi = float(max(info.min, -20000)), float(min(info.max, 60000))
            smooth = np.clip(lo + (hi - lo) * (r / r.max()) // 0.05 * 0.05, info.min, info.max).astype(dtype)
            sparse = self.rng.integers(info.min, info.max, size=shape, endpoint=True, dtype=dtype)
        else:
            smooth = (r // 2).astype(dtype)
            sparse = (self.rng.random(shape) * 1000).astype(dtype)
        return {'smooth': smooth, 'sparse': sparse}

    def test_percentiles_identical(self):
        for dtype in (np.uint8, np.int8, np.uint16, np.int16, np.int32, np.float32):
            for name, volume in self._volumes(dtype).items():
                for variant in (volume, np.asfortranarray(volume), volume[::2, :, ::-1]):
                    expected = [np.percentile(variant.reshape(-1), q) for q in QS]
                    got = pn.percentiles_like_numpy(variant, QS)
                    for q, e, g in zip(QS, expected, got):
                        self.assertIs(type(g), type(e), (dtype, name, q))
                        self.assertEqual(e, g, (dtype, name, q))

    def test_histogram_path_is_used_for_dense_grey_levels(self):
        volume = self._volumes(np.uint16)['smooth']
        with mock.patch.object(pn.np, 'percentile', wraps=np.percentile) as spy:
            pn.percentiles_like_numpy(volume, (25, 50))
            self.assertEqual(spy.call_count, 0)

    def test_mapping_identical(self):
        for dtype in (np.uint8, np.uint16, np.int16, np.float32):
            for name, volume in self._volumes(dtype).items():
                for variant in (volume, np.asfortranarray(volume), volume[::2, :, ::-1]):
                    p_low, p_high = (np.percentile(variant.reshape(-1), q) for q in (2, 99.5))
                    if not p_high > p_low:
                        continue
                    expected = _original_mapping(variant, p_low, p_high, variant.dtype)
                    got = pn.percentile_normalize_voxels(variant, p_low, p_high, variant.dtype)
                    self.assertTrue(_same(expected, got), (dtype, name))

    def test_switch_off_uses_numpy(self):
        volume = self._volumes(np.uint16)['smooth']
        with mock.patch.dict(os.environ, {'AURORA_FAST_VOLUME_OPS': '0'}), \
                mock.patch.object(pn.np, 'percentile', wraps=np.percentile) as spy:
            pn.percentiles_like_numpy(volume, (2, 99.5))
            self.assertEqual(spy.call_count, 2)


if __name__ == '__main__':
    unittest.main()
