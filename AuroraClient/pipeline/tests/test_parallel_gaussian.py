"""The threaded Gaussian blur of the extraction threshold must not change a single value.

``parallelVolumeOps.gaussian_filter`` is compared with ``scipy.ndimage.gaussian_filter``
(mode 'reflect', truncate 4, output in the input dtype, as ExtractScansView calls it),
and ``parallelVolumeOps.gaussian_block_mean`` with that blur followed by edge padding to a
multiple of the factor and ``skimage.measure.block_reduce(..., np.mean)`` (the
extraction's large-volume path). Inputs: uint8, uint16, int16, int32, float32 and
float64 (blur only); random noise at the full value range and a smooth object; shapes
with a first axis shorter than the kernel radius, not a multiple of the factor, and one
row; C and Fortran order; slabs of 1 to 9 rows (halo larger than a slab), one thread
and several. "Same" means same dtype, shape and bytes. AURORA_FAST_VOLUME_OPS=0 must
reach SciPy directly.

Only numpy, scipy and skimage are needed (no Django, ANTs or torch).
Run from AuroraClient:  python manage.py test pipeline.tests.test_parallel_gaussian
"""

import math
import os
import unittest
from unittest import mock

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import block_reduce

from pipeline import parallelVolumeOps as pvo


SHAPES = ((23, 19, 17), (5, 12, 9), (1, 7, 8), (41, 6, 5), (12, 1, 30))
SIGMAS = (2.0, 0.8, 3.3)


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
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return (info.min + base * (float(info.max) - float(info.min))).astype(dtype)
    return (base * 1000 - 300).astype(dtype)


def _reference_block_mean(image, sigma, factor):
    blurred = ndi.gaussian_filter(image, sigma=sigma)
    pad = [(0, (-s) % factor) for s in blurred.shape]
    if any(p for _, p in pad):
        blurred = np.pad(blurred, pad, mode='edge')
    return block_reduce(blurred, block_size=(factor,) * 3, func=np.mean)


class ParallelGaussianTests(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(20261126)

    def _with_slabs(self, rows, threads):
        """Force `rows` rows per slab (rounded up to the factor) and `threads` threads."""
        return (
            mock.patch.object(pvo, '_gaussian_slab_rows',
                              lambda n0, radius, t, multiple=1: -(-rows // multiple) * multiple),
            mock.patch.dict(os.environ, {'AURORA_VOLUME_THREADS': str(threads)}),
        )

    def test_blur_identical(self):
        for dtype in (np.uint8, np.uint16, np.int16, np.int32, np.float32, np.float64):
            for shape in SHAPES:
                for smooth in (False, True):
                    image = _volume(self.rng, dtype, shape, smooth)
                    for sigma in SIGMAS:
                        expected = ndi.gaussian_filter(image, sigma=sigma)
                        for rows, threads in ((1, 3), (2, 4), (5, 2), (9, 3)):
                            p1, p2 = self._with_slabs(rows, threads)
                            with p1, p2:
                                for variant in (image, np.asfortranarray(image)):
                                    got = pvo.gaussian_filter(variant, sigma)
                                    self.assertTrue(_same(expected, got),
                                                    (dtype, shape, smooth, sigma, rows, threads))

    def test_blur_block_mean_identical(self):
        for dtype in (np.uint8, np.uint16, np.int16, np.int32):
            for shape in SHAPES:
                for smooth in (False, True):
                    image = _volume(self.rng, dtype, shape, smooth)
                    for sigma in (2.0, 1.1):
                        for factor in (4, 2, 3, 1):
                            expected = _reference_block_mean(image, sigma, factor)
                            for rows, threads in ((1, 3), (4, 2), (7, 1), (64, 4)):
                                p1, p2 = self._with_slabs(rows, threads)
                                with p1, p2:
                                    got = pvo.gaussian_block_mean(image, sigma, factor)
                                self.assertTrue(_same(expected, got),
                                                (dtype, shape, smooth, sigma, factor, rows, threads))

    def test_default_planning_identical_on_a_larger_volume(self):
        image = _volume(self.rng, np.uint16, (90, 64, 70), smooth=True)
        image = image + (self.rng.random(image.shape) * 500).astype(np.uint16)
        with mock.patch.dict(os.environ, {'AURORA_VOLUME_THREADS': '4'}):
            self.assertTrue(_same(ndi.gaussian_filter(image, sigma=2.0), pvo.gaussian_filter(image, 2.0)))
            self.assertTrue(_same(_reference_block_mean(image, 2.0, 4), pvo.gaussian_block_mean(image, 2.0, 4)))

    def test_switch_off_uses_scipy(self):
        image = _volume(self.rng, np.uint16, (20, 10, 10), smooth=False)
        with mock.patch.dict(os.environ, {'AURORA_FAST_VOLUME_OPS': '0'}), \
                mock.patch.object(pvo.ndi, 'gaussian_filter', wraps=ndi.gaussian_filter) as spy:
            got = pvo.gaussian_filter(image, 2.0)
            self.assertEqual(spy.call_count, 1)
            self.assertIs(spy.call_args.args[0], image)
        self.assertTrue(_same(ndi.gaussian_filter(image, sigma=2.0), got))


if __name__ == '__main__':
    unittest.main()
