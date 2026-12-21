"""pipeline/alpacaLowMemory.py: ALPACA on scans too large for the normal path.

* warp_in_blocks writes the voxels of the padded copy + rigidAlignment's two resamplings,
  bit for bit (rotations, translations, uint8 / uint16 / int16 / float32, nearest and
  linear, a background value that is not a whole number, kept blocks on every edge);
* count_surface_triangles is close to what marching cubes makes;
* surface_mesh: the same mesh as before when it fits; a coarser one, in the same place,
  when it does not; never coarser than the smallest useful size;
* the background value is the former code's; a scan that cannot fit is refused.

No Django needed. Run from AuroraClient:
    python manage.py test pipeline.tests.test_alpaca_low_memory
"""

import unittest
from unittest import mock

import numpy as np
from scipy import ndimage
from skimage import measure

from pipeline import alpacaLowMemory as low
from pipeline import alpacaPrepare
from pipeline import resourceGovernor as rg


def _rotation(rng):
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _former_background_value(scan_data, threshold):
    background_values = scan_data[scan_data < threshold]
    min_value = np.min(scan_data)
    min_count = np.sum(background_values == min_value)
    other_background = background_values[background_values > min_value]
    if len(other_background) > 0:
        bins = np.arange(np.min(other_background), threshold, 100)
        if len(bins) < 2:
            bins = np.linspace(np.min(other_background), threshold, 2)
        hist, bin_edges = np.histogram(other_background, bins=bins)
        if min_count > np.max(hist):
            return min_value
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        return bin_centers[np.argmax(hist)]
    return min_value


def _ball(n=64, radius=20.0):
    grid = np.indices((n, n, n)) - (n - 1) / 2.0
    return (np.clip(radius + 2 - np.sqrt((grid ** 2).sum(axis=0)), 0, 4) * 10000).astype(np.uint16)


class WarpInBlocks(unittest.TestCase):
    def test_same_voxels_as_the_padded_copy(self):
        rng = np.random.default_rng(3)
        for case in range(72):
            dtype = (np.uint8, np.uint16, np.int16, np.float32)[case % 4]
            rotate, shift = ((1, 0), (0, 0), (1, 1))[case % 3]
            volume = (rng.random((23, 31, 27)) * 200).astype(dtype)
            pad_low, pad_high = rng.integers(0, 14, 3), rng.integers(0, 14, 3)
            fill = (0, 17, 100.5)[case // 4 % 3]
            padded = np.pad(volume, tuple(zip(pad_low, pad_high)), constant_values=fill)
            shape = np.array(padded.shape)
            matrix = _rotation(rng)
            offset = shape / 2 - matrix @ (shape / 2) + rng.normal(size=3)
            translation = (rng.normal(size=3) * 5, np.zeros(3), rng.normal(size=3) * 60)[case // 8 % 3]
            lo = rng.integers(0, shape // 2)
            hi = shape.copy() if case % 5 == 0 else rng.integers(lo + 1, shape + 1)
            rotated = np.zeros_like(padded)
            ndimage.affine_transform(padded, matrix, offset, output=rotated, order=rotate,
                                     mode='constant', prefilter=False, cval=fill)
            moved = np.zeros_like(padded)
            ndimage.shift(rotated, translation, output=moved, order=shift, mode='constant', cval=fill)
            expected = moved[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            out = np.empty_like(expected)
            low.warp_in_blocks(volume, pad_low, pad_high, fill, matrix, offset, translation,
                               lo, hi, rotate, shift, fill, out, block=9)
            np.testing.assert_array_equal(out, expected, err_msg=f"case {case}")

    def test_only_when_the_padded_copy_does_not_fit(self):
        volume = np.zeros((100, 100, 100), np.uint16)
        args = (volume, (50,) * 3, (50,) * 3, (0,) * 3, (100,) * 3)
        self.assertFalse(low.warp_needs_blocks(*args, 1, 0, None))
        self.assertFalse(low.warp_needs_blocks(*args, 1, 0, 50 * rg.GB))
        self.assertTrue(low.warp_needs_blocks(*args, 1, 0, 0))


class SurfaceMesh(unittest.TestCase):
    def test_count_is_close(self):
        rng = np.random.default_rng(1)
        for volume, level in ((_ball(), 20000),
                              ((ndimage.gaussian_filter(rng.random((60, 50, 70)), 1.5) * 60000).astype(np.uint16), 30000)):
            faces = measure.marching_cubes(volume, level=level)[1]
            self.assertAlmostEqual(low.count_surface_triangles(volume, level) / len(faces), 1.0, delta=0.12)

    def test_same_mesh_when_it_fits(self):
        volume = _ball()
        expected = measure.marching_cubes(ndimage.gaussian_filter(volume, 1.0), level=20000, spacing=(0.5,) * 3)
        for room in (None, 100 * rg.GB):
            vertices, faces, factor = low.surface_mesh(volume, 20000, 0.5, True, lambda: room)
            self.assertEqual(factor, 1)
            np.testing.assert_array_equal(vertices, expected[0])
            np.testing.assert_array_equal(faces, expected[1])

    def test_coarser_in_the_same_place_when_it_does_not(self):
        volume = _ball(67)
        for smooth in (True, False):
            with mock.patch.object(low, '_MIN_LONGEST_AXIS', 22):
                full = low.surface_mesh(volume, 20000, 0.5, True, lambda: None, smooth=smooth)[0]
                vertices, faces, factor = low.surface_mesh(
                    volume, 20000, 0.5, True, lambda: 0, smooth=smooth, log=lambda *_: None)
            self.assertEqual(factor, 3)      # the last one allowed: it still runs
            # Centre of the best sphere (the mean of the vertices depends on how the coarse
            # grid happens to cut the ball).
            centres = [np.linalg.lstsq(np.c_[2 * v, np.ones(len(v))], (v ** 2).sum(axis=1), rcond=None)[0][:3]
                       for v in (vertices.astype(float), full.astype(float))]
            np.testing.assert_allclose(centres[0], centres[1], atol=0.05)
            np.testing.assert_allclose(np.ptp(vertices, axis=0), np.ptp(full, axis=0), rtol=0.04)

    def test_small_scans_are_never_reduced(self):
        self.assertEqual(low.surface_mesh(_ball(), 20000, 1.0, True, lambda: 0)[2], 1)


class BackgroundValue(unittest.TestCase):
    def test_same_as_before(self):
        rng = np.random.default_rng(2)
        for dtype, level in ((np.uint16, 900), (np.uint8, 90), (np.int16, 500), (np.float32, 700.0), (np.uint16, 0)):
            for spread in (30, 300):
                volume = np.clip(rng.normal(400, spread, (40, 50, 60)), 0, 250 if dtype == np.uint8 else 5000).astype(dtype)
                self.assertEqual(alpacaPrepare.alpaca_background_value(volume, level),
                                 _former_background_value(volume, level))
        self.assertEqual(alpacaPrepare.alpaca_background_value(np.zeros((5, 5, 5), np.uint16), 10), 0)


class Refusal(unittest.TestCase):
    facts = {'voxels': 2_000_000_000, 'itemsize': 2, 'zoom': 1.0}

    def test_only_what_cannot_fit(self):
        for free_gb, refused in ((4, True), (20, False)):
            memory = {'total': 32 * rg.GB, 'available': free_gb * rg.GB}
            with mock.patch.object(rg, '_memory_reader', lambda: memory):
                if refused:
                    with self.assertRaises(low.ScanTooLargeError):
                        low.check_scan_fits('scan', self.facts, 1_000_000_000, 2)
                else:
                    low.check_scan_fits('scan', self.facts, 1_000_000_000, 2)


if __name__ == '__main__':
    unittest.main()
