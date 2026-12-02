"""The threaded lossy-preview block mean must not change a single value.

``parallelVolumeOps.block_mean_padded`` is compared with the original computation in
``RegistrationTools.save_as_lossy_nifti``: ``np.pad(..., mode='edge')`` to a multiple of
the factor, then ``skimage.measure.block_reduce(..., func=np.mean)``. Inputs: bool,
uint8, uint16, int16, uint32 and int32 at their full value range (largest block sums);
shapes divisible and not divisible by the factor, single voxels, C and Fortran order and
reversed views; factors 1 to 5; tiny slabs (many slabs, uneven last one), one thread
and many threads. "Same" means same dtype, shape and bytes. Float and 64-bit integer
inputs, and AURORA_FAST_VOLUME_OPS=0, must reach the original calls.

Only numpy, scipy and skimage are needed (no Django, ANTs or torch).
Run from AuroraClient:  python manage.py test pipeline.tests.test_block_mean_padded
"""

import os
import unittest
from unittest import mock

import numpy as np

from pipeline import parallelVolumeOps as pvo


INT_DTYPES = (np.uint8, np.uint16, np.int16, np.uint32, np.int32)
SHAPES = ((7, 9, 11), (24, 26, 25), (1, 1, 1), (2, 2, 2), (33, 3, 17))


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _volume(rng, dtype, shape):
    if dtype == np.bool_:
        return rng.random(shape) > 0.5
    info = np.iinfo(dtype)
    return rng.integers(info.min, info.max, size=shape, endpoint=True, dtype=dtype)


class BlockMeanPaddedTests(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(20261126)
        # A few output voxels per slab, so the multi-slab path (and its edge padding of
        # the last slab only) is what gets tested.
        patcher = mock.patch.object(pvo, '_BLOCK_MEAN_SLAB_OUTPUT_VOXELS', 40)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _check(self, image, factor):
        expected = pvo._block_mean_reference(image, factor)
        got = pvo.block_mean_padded(image, factor)
        self.assertTrue(_same(expected, got), (image.dtype, image.shape, factor))

    def test_integer_and_bool_volumes_identical(self):
        for dtype in INT_DTYPES + (np.bool_,):
            for shape in SHAPES:
                image = _volume(self.rng, dtype, shape)
                for factor in (1, 2, 3, 4, 5):
                    for variant in (image, np.asfortranarray(image), image[:, ::-1, :]):
                        self._check(variant, factor)

    def test_extreme_values_do_not_overflow(self):
        for dtype in INT_DTYPES:
            info = np.iinfo(dtype)
            for value in (info.min, info.max):
                image = np.full((9, 10, 11), value, dtype=dtype)
                for factor in (2, 5):
                    self._check(image, factor)

    def test_thread_count_does_not_matter(self):
        image = _volume(self.rng, np.uint16, (41, 23, 19))
        expected = pvo._block_mean_reference(image, 2)
        for threads in ('1', '3', '16'):
            with mock.patch.dict(os.environ, {'AURORA_VOLUME_THREADS': threads}):
                self.assertTrue(_same(expected, pvo.block_mean_padded(image, 2)), threads)

    def test_other_inputs_use_the_original_calls(self):
        cases = (
            self.rng.random((9, 8, 7)).astype(np.float32),
            self.rng.random((9, 8, 7)),
            self.rng.integers(-2 ** 40, 2 ** 40, size=(9, 8, 7), dtype=np.int64),
        )
        for image in cases:
            with mock.patch.object(pvo, '_block_mean_reference', wraps=pvo._block_mean_reference) as ref:
                pvo.block_mean_padded(image, 2)
                ref.assert_called_once()
        with mock.patch.dict(os.environ, {'AURORA_FAST_VOLUME_OPS': '0'}):
            image = _volume(self.rng, np.uint8, (9, 8, 7))
            with mock.patch.object(pvo, '_block_mean_reference', wraps=pvo._block_mean_reference) as ref:
                pvo.block_mean_padded(image, 2)
                ref.assert_called_once()


if __name__ == '__main__':
    unittest.main()
