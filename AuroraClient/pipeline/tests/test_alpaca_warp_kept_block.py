"""The ALPACA branch's threaded volume warp must not change a single voxel.

``rigidAlignment._alpaca_warp_kept_block`` replaces, in the ALPACA branch of
AlignToReferenceView (subject volume, paired mask, linked scans and their masks), the pair

    ndimage.affine_transform(padded, R.T, offset, output=zeros_like(padded), order=o1,
                             mode='constant', prefilter=False, cval=c)
    ndimage.shift(rotated, translation, output=zeros_like(rotated), order=o2,
                  mode='constant', cval=c)

followed by the crop ``[out_start:out_end]`` that is pasted on the reference canvas. It is
compared here with exactly those calls on small synthetic volumes: uint8, uint16, int16 and
float32; the three order pairs the branch uses (linear + nearest for the subject, nearest +
nearest for masks and nearest interpolation, linear + linear for linked scans); random 3-D
rotations with fractional, negative, zero and out-of-canvas translations; kept blocks inside
the canvas, on its edges, the whole canvas and empty; a non-zero background value; slabs of
a few rows, several threads and one thread. "Same" means same dtype, shape and bytes.
Cubic interpolation and AURORA_FAST_VOLUME_OPS=0 must run the two SciPy calls unchanged.

Run from AuroraClient:  python manage.py test pipeline.tests.test_alpaca_warp_kept_block
"""

import itertools
import os
import unittest
from unittest import mock

import numpy as np
from scipy import ndimage

from pipeline import parallelVolumeOps as pvo
from pipeline.rigidAlignment import _alpaca_warp_kept_block


# Tiny slabs (a few rows, uneven last slab) so the multi-slab path is what gets tested.
SLAB_VOXELS = 2500


def _rotation(rng, small=False):
    q = rng.normal(size=4)
    if small:
        q = np.array([1.0, 0.0, 0.0, 0.0]) + 0.08 * q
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


def _former_code(padded, matrix, offset, translation, keep_lo, keep_hi, rotate_order, shift_order, cval):
    """The calls the ALPACA branch made before, then the crop."""
    rotated = np.zeros_like(padded, dtype=padded.dtype)
    ndimage.affine_transform(
        padded, matrix, offset=offset, output=rotated, output_shape=padded.shape,
        order=rotate_order, mode='constant', prefilter=False, cval=cval,
    )
    translated = np.zeros_like(rotated, dtype=padded.dtype)
    ndimage.shift(rotated, shift=translation, output=translated, order=shift_order,
                  mode='constant', cval=cval)
    return translated[keep_lo[0]:keep_hi[0], keep_lo[1]:keep_hi[1], keep_lo[2]:keep_hi[2]]


class AlpacaWarpKeptBlockTests(unittest.TestCase):
    def assertSameArray(self, expected, actual, msg=""):
        self.assertEqual(expected.dtype, actual.dtype, f"dtype {msg}")
        self.assertEqual(expected.shape, actual.shape, f"shape {msg}")
        self.assertEqual(expected.tobytes(), actual.tobytes(), f"bytes {msg}")

    def _new(self, *args, threads="7", fast="1"):
        with mock.patch.dict(os.environ, {"AURORA_VOLUME_THREADS": threads, "AURORA_FAST_VOLUME_OPS": fast}), \
                mock.patch.object(pvo, "_RESAMPLE_SLAB_VOXELS", SLAB_VOXELS):
            return np.ascontiguousarray(_alpaca_warp_kept_block(*args))

    def test_matches_the_former_calls_voxel_for_voxel(self):
        rng = np.random.default_rng(20261211)
        shape = (37, 29, 41)
        blocks = [
            ((0, 0, 0), shape),                      # the whole padded canvas
            ((5, 3, 7), (30, 25, 33)),               # inside
            ((0, 4, 0), (37, 20, 41)),               # on the canvas's own edges
            ((30, 20, 35), (37, 29, 41)),            # a far corner
            ((11, 9, 13), (12, 10, 14)),             # one voxel
        ]
        translations = [
            np.array([3.3, -2.7, 1.2]),
            np.array([-0.5, 0.5, 0.0]),
            np.array([0.0, 0.0, 0.0]),
            np.array([12.0, -9.0, 4.0]),             # whole voxels
            np.array([45.25, -3.5, 2.75]),           # pushes the data out along one axis
        ]
        orders = [(1, 0), (0, 0), (1, 1)]
        case = 0
        for dtype, (rotate_order, shift_order) in itertools.product(
                (np.uint8, np.uint16, np.int16, np.float32), orders):
            vol = _volume(rng, dtype, shape)
            cval = 17 if dtype == np.uint8 else 2950.5
            for small in (False, True):
                rotation = _rotation(rng, small=small)
                centre = np.array(shape) / 2.0 + rng.normal(size=3)
                offset = centre - rotation.T @ centre
                for translation, (lo, hi) in itertools.product(translations, blocks):
                    case += 1
                    args = (vol, rotation.T, offset, translation, lo, hi, rotate_order, shift_order, cval)
                    expected = np.ascontiguousarray(_former_code(*args))
                    for threads in ("7", "1"):
                        self.assertSameArray(
                            expected, self._new(*args, threads=threads),
                            f"case {case} {np.dtype(dtype)} orders {rotate_order}/{shift_order} "
                            f"t={translation} block={lo}:{hi} threads={threads}")

    def test_empty_block(self):
        rng = np.random.default_rng(3)
        vol = _volume(rng, np.uint16)
        rotation = _rotation(rng)
        offset = np.array([4.0, -3.0, 2.0])
        args = (vol, rotation.T, offset, np.array([1.5, 0.0, -2.25]), (20, 5, 5), (20, 25, 30), 1, 0, 100)
        expected = np.ascontiguousarray(_former_code(*args))
        self.assertSameArray(expected, self._new(*args))

    def test_cubic_and_disabled_run_the_former_calls(self):
        rng = np.random.default_rng(4)
        vol = _volume(rng, np.float32)
        rotation = _rotation(rng)
        centre = np.array(vol.shape) / 2.0
        offset = centre - rotation.T @ centre
        translation = np.array([2.2, -1.1, 0.7])
        lo, hi = (3, 2, 5), (33, 27, 36)
        for orders, fast in (((3, 3), "1"), ((3, 0), "1"), ((1, 0), "0"), ((1, 1), "0")):
            args = (vol, rotation.T, offset, translation, lo, hi, orders[0], orders[1], -12.5)
            expected = np.ascontiguousarray(_former_code(*args))
            self.assertSameArray(expected, self._new(*args, fast=fast), f"orders {orders} fast={fast}")


if __name__ == "__main__":
    unittest.main()
