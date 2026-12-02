"""The threaded local minimum / maximum and binary erosion of Align Thresholds
"Calibrated to Reference" must not change a single value.

``parallelVolumeOps.minimum_filter`` / ``maximum_filter`` are compared with
``scipy.ndimage.minimum_filter`` / ``maximum_filter`` (cubic ``size`` window, mode
'reflect', as referenceCalibratedThreshold._EdgeProfile calls them) and
``parallelVolumeOps.binary_erosion`` with ``scipy.ndimage.binary_erosion`` (default cross
structure, one iteration, border 0, as _EdgeProfile.phi calls it). Inputs: float32,
uint16 and bool; random noise and a smooth object; window sizes 1 to 7; shapes whose
first axis is shorter than a slab's halo, one row, or not a multiple of the slab; C and
Fortran order; several threads and one. The size floor below which one SciPy call is
used is lowered so that small test volumes take the slab path. "Same" means same dtype,
shape and bytes. AURORA_FAST_VOLUME_OPS=0 must reach SciPy directly.

Only numpy and scipy are needed (no Django, ANTs or torch).
Run from AuroraClient:  python manage.py test pipeline.tests.test_parallel_edge_filters
"""

import os
import unittest
from unittest import mock

import numpy as np
from scipy import ndimage as ndi

from pipeline import parallelVolumeOps as pvo


SHAPES = ((37, 21, 18), (3, 15, 11), (1, 9, 8), (64, 5, 7), (19, 1, 25))
SIZES = (1, 2, 3, 5, 7)


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _volume(rng, dtype, shape, smooth):
    if smooth:
        grid = np.indices(shape).astype(np.float64)
        centre = (np.array(shape, dtype=np.float64) - 1) / 2
        r = np.sqrt(((grid - centre[:, None, None, None]) ** 2).sum(axis=0))
        base = np.cos(r / 2.5) * 0.5 + 0.5
    else:
        base = rng.random(shape)
    if dtype == bool:
        return base > 0.5
    if np.issubdtype(dtype, np.integer):
        return (base * 60000).astype(dtype)
    return (base * 1000 - 300).astype(dtype)


@mock.patch.object(pvo, '_EDGE_FILTER_MIN_VOXELS', 1)
class ParallelEdgeFilterTests(unittest.TestCase):

    def _cases(self, dtypes):
        rng = np.random.default_rng(20261129)
        for dtype in dtypes:
            for shape in SHAPES:
                for smooth in (False, True):
                    volume = _volume(rng, dtype, shape, smooth)
                    yield volume
                    yield np.asfortranarray(volume)

    def test_min_max_filters_match_scipy(self):
        for threads in ('4', '3', '1'):
            with mock.patch.dict(os.environ, {'AURORA_VOLUME_THREADS': threads}):
                for volume in self._cases((np.float32, np.uint16)):
                    for size in SIZES:
                        self.assertTrue(_same(pvo.minimum_filter(volume, size),
                                              ndi.minimum_filter(volume, size=size)))
                        self.assertTrue(_same(pvo.maximum_filter(volume, size),
                                              ndi.maximum_filter(volume, size=size)))

    def test_binary_erosion_matches_scipy(self):
        for threads in ('4', '3', '1'):
            with mock.patch.dict(os.environ, {'AURORA_VOLUME_THREADS': threads}):
                for mask in self._cases((bool,)):
                    self.assertTrue(_same(pvo.binary_erosion(mask), ndi.binary_erosion(mask)))

    def test_mask_touching_every_border(self):
        # Foreground on the first and last rows: border_value 0 must erode them at the
        # volume's own edges but never at a slab cut.
        mask = np.ones((30, 6, 6), dtype=bool)
        with mock.patch.dict(os.environ, {'AURORA_VOLUME_THREADS': '4'}):
            self.assertTrue(_same(pvo.binary_erosion(mask), ndi.binary_erosion(mask)))

    def test_slow_path_when_fast_ops_off(self):
        volume = _volume(np.random.default_rng(1), np.float32, (20, 8, 8), False)
        with mock.patch.dict(os.environ, {'AURORA_FAST_VOLUME_OPS': '0'}), \
                mock.patch.object(pvo, '_run', side_effect=AssertionError('threaded path used')):
            self.assertTrue(_same(pvo.minimum_filter(volume, 5), ndi.minimum_filter(volume, size=5)))
            self.assertTrue(_same(pvo.binary_erosion(volume > 0), ndi.binary_erosion(volume > 0)))


if __name__ == '__main__':
    unittest.main()
