"""The threaded affine resampling must not change a single voxel.

``parallelVolumeOps.affine_transform`` is compared with ``scipy.ndimage.affine_transform``
on small synthetic volumes: float32, uint8, uint16 and int16 inputs; nearest and linear
interpolation; random 3-D rotations with translations; output shapes equal to, larger
and smaller than the input; constant (with a non-zero cval) and nearest modes; output
dtypes given as a type; slabs of a few rows (the last one shorter), more threads than
slabs, and one thread. "Same" means same dtype, shape and bytes.
Cubic interpolation and non-3-D inputs must reach SciPy unchanged.

Only numpy and scipy are needed (no Django, ANTs or torch).
Run from AuroraClient:  python manage.py test pipeline.tests.test_parallel_affine_transform
"""

import itertools
import os
import unittest
from unittest import mock

import numpy as np
from scipy import ndimage

from pipeline import parallelVolumeOps as pvo


# Tiny slabs (a few rows, uneven last slab) so the multi-slab path is what gets tested.
SLAB_VOXELS = 2500


def _rotation(rng):
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _volume(rng, dtype, shape=(37, 29, 41)):
    if np.issubdtype(dtype, np.floating):
        return (rng.random(shape) * 3000.0 - 500.0).astype(dtype)
    info = np.iinfo(dtype)
    return rng.integers(info.min, info.max, size=shape, endpoint=True).astype(dtype)


class ParallelAffineTransformTests(unittest.TestCase):
    def assertSameArray(self, expected, actual, msg=""):
        self.assertEqual(expected.dtype, actual.dtype, f"dtype {msg}")
        self.assertEqual(expected.shape, actual.shape, f"shape {msg}")
        self.assertEqual(expected.tobytes(), actual.tobytes(), f"bytes {msg}")

    def _compare(self, vol, matrix, offset, output_shape, order, mode, cval, output=None, threads="7"):
        expected = ndimage.affine_transform(vol, matrix, offset=offset, output_shape=output_shape,
                                            output=output, order=order, mode=mode, cval=cval)
        with mock.patch.dict(os.environ, {"AURORA_VOLUME_THREADS": threads, "AURORA_FAST_VOLUME_OPS": "1"}), \
                mock.patch.object(pvo, "_RESAMPLE_SLAB_VOXELS", SLAB_VOXELS):
            actual = pvo.affine_transform(vol, matrix, offset=offset, output_shape=output_shape,
                                          output=output, order=order, mode=mode, cval=cval)
        return expected, actual

    def test_matches_scipy_voxel_for_voxel(self):
        rng = np.random.default_rng(20261123)
        dtypes = (np.float64, np.float32, np.uint8, np.uint16, np.int16)
        cases = itertools.product(dtypes, (0, 1), (1.0, 1.3, 0.7), ("constant", "nearest"))
        for dtype, order, grow, mode in cases:
            vol = _volume(rng, dtype)
            R = _rotation(rng)
            shape = tuple(max(1, int(round(s * grow))) for s in vol.shape)
            centre_in = (np.array(vol.shape) - 1) / 2.0
            centre_out = (np.array(shape) - 1) / 2.0
            offset = centre_in - R @ centre_out + rng.uniform(-4, 4, 3)
            cval = 0 if dtype == np.uint8 else 17
            expected, actual = self._compare(vol, R, offset, shape, order, mode, cval)
            self.assertSameArray(expected, actual, f"{np.dtype(dtype).name} order={order} grow={grow} {mode}")

    def test_thread_counts_and_output_dtype(self):
        rng = np.random.default_rng(7)
        vol = _volume(rng, np.uint16, (23, 31, 19))
        R = _rotation(rng)
        offset = np.array([1.5, -2.25, 0.75])
        for threads in ("1", "2", "3", "5", "64"):
            for output in (None, np.float32):
                expected, actual = self._compare(vol, R, offset, None, 1, "constant", 100,
                                                 output=output, threads=threads)
                self.assertSameArray(expected, actual, f"threads={threads} output={output}")

    def test_scalar_offset_and_identity(self):
        rng = np.random.default_rng(3)
        vol = _volume(rng, np.float32, (16, 18, 20))
        for matrix, offset in ((np.eye(3), 0.0), (np.eye(3), 2.5), (_rotation(rng), -1.0)):
            expected, actual = self._compare(vol, matrix, offset, None, 1, "constant", 0.0)
            self.assertSameArray(expected, actual, f"offset={offset}")

    def test_shift_matches_scipy(self):
        rng = np.random.default_rng(5)
        for dtype, order in itertools.product((np.float64, np.float32, np.uint16, np.uint8), (0, 1)):
            vol = _volume(rng, dtype, (41, 23, 27))
            for s in ([23.84, 10.33, -14.69], [-3.5, 0.25, 7.0], [0.4, -0.6, 0.0], [60.0, 0.0, 0.0], [-60.0, 1.5, 2.5]):
                expected = ndimage.shift(vol, s, order=order, mode="constant", cval=3)
                for threads in ("3", "7", "64"):
                    with mock.patch.dict(os.environ, {"AURORA_VOLUME_THREADS": threads, "AURORA_FAST_VOLUME_OPS": "1"}), \
                            mock.patch.object(pvo, "_RESAMPLE_SLAB_VOXELS", SLAB_VOXELS):
                        actual = pvo.shift(vol, s, order=order, mode="constant", cval=3)
                    self.assertSameArray(expected, actual, f"{np.dtype(dtype).name} order={order} shift={s} threads={threads}")

    def test_blocks_equal_slices_of_the_full_result(self):
        """resample_block: any output block, and the rigid-warp chain affine → shift → kept block."""
        rng = np.random.default_rng(13)
        for dtype, order in itertools.product((np.float64, np.float32, np.uint16), (0, 1)):
            vol = _volume(rng, dtype, (31, 26, 35))
            R = _rotation(rng)
            P = (44, 40, 47)  # padded-canvas-like output, larger than the input
            offset = (np.array(vol.shape) - 1) / 2.0 - R @ ((np.array(P) - 1) / 2.0)
            full = ndimage.affine_transform(vol, R, offset=offset, output_shape=P, order=order,
                                            mode="constant", cval=5)
            with mock.patch.object(pvo, "_RESAMPLE_SLAB_VOXELS", SLAB_VOXELS):
                for lo, hi in (((0, 0, 0), P), ((3, 5, 7), (30, 22, 41)), ((40, 0, 46), (44, 40, 47))):
                    blk = pvo.resample_block(vol, R, offset, lo, np.subtract(hi, lo), order, cval=5)
                    self.assertSameArray(full[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], blk,
                                         f"block {lo}-{hi} {np.dtype(dtype).name} o{order}")
                for resid in ([6.4, -2.75, 0.5], [-0.3, 0.6, -9.2], [60.0, -1.0, 2.0], [0.0, 0.0, 0.0]):
                    shifted = ndimage.shift(full, resid, order=order, mode="constant", cval=5)
                    for keep_lo, keep_hi in (((5, 4, 6), (33, 30, 40)), ((0, 0, 0), P), ((10, 12, 0), (44, 25, 47))):
                        r = np.asarray(resid, dtype=np.float64)
                        a_lo = np.maximum(0, np.floor(np.asarray(keep_lo) - r).astype(int) - 1)
                        a_hi = np.minimum(P, np.floor(np.asarray(keep_hi) - 1 - r).astype(int) + 3)
                        a_hi = np.maximum(a_hi, a_lo + 1)
                        a_sub = pvo.resample_block(vol, R, offset, a_lo, a_hi - a_lo, order, cval=5)
                        kept = pvo.resample_block(a_sub, np.eye(3), -r, keep_lo,
                                                  np.subtract(keep_hi, keep_lo), order, cval=5,
                                                  in_origin=a_lo)
                        self.assertSameArray(
                            shifted[keep_lo[0]:keep_hi[0], keep_lo[1]:keep_hi[1], keep_lo[2]:keep_hi[2]], kept,
                            f"chain resid={resid} keep={keep_lo}-{keep_hi} {np.dtype(dtype).name} o{order}")

    def test_other_cases_go_to_scipy_unchanged(self):
        rng = np.random.default_rng(11)
        vol3 = _volume(rng, np.float32, (12, 13, 14))
        vol2 = _volume(rng, np.float32, (30, 40))
        R = _rotation(rng)
        with mock.patch.object(pvo.ndi, "affine_transform", wraps=ndimage.affine_transform) as spy:
            with mock.patch.dict(os.environ, {"AURORA_VOLUME_THREADS": "4"}):
                pvo.affine_transform(vol3, R, order=3)                 # cubic: whole-volume prefilter
                pvo.affine_transform(vol2, np.eye(2), order=1)         # 2-D input
                pvo.affine_transform(vol3, np.ones(3), order=1)        # diagonal matrix form
            with mock.patch.dict(os.environ, {"AURORA_FAST_VOLUME_OPS": "0", "AURORA_VOLUME_THREADS": "4"}):
                pvo.affine_transform(vol3, R, order=1)                 # switched off
        self.assertEqual(spy.call_count, 4)  # one plain SciPy call each, no slabs


if __name__ == "__main__":
    unittest.main()
