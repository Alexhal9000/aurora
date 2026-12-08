"""Background offset estimator (Surrounding air peak, Surrounding tissue brightest mode) on synthetic phantoms."""

import unittest

import numpy as np
from scipy import ndimage

from pipeline.backgroundOffsetEstimation import (
    METHOD_NAME_SURROUNDING,
    REGION_OUTSIDE,
    REGION_SURROUNDING_TISSUE,
    _fill_voxel_mask,
    choose_sampling_stride,
    estimate_background_peak,
    normalize_region,
)


def _phantom(shape=(96, 96, 96), air=3000.0, cavity=None, tissue=20000.0,
             noise=400.0, pad=False, seed=0):
    """Noisy sphere in air, optionally with an enclosed cavity and zero padding."""
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.indices(shape, dtype=np.float32)
    centre = np.array(shape, dtype=np.float32) / 2.0
    r = np.sqrt((zz - centre[0]) ** 2 + (yy - centre[1]) ** 2 + (xx - centre[2]) ** 2)
    volume = np.full(shape, air, dtype=np.float32)
    volume[r <= 30] = tissue
    if cavity is not None:
        volume[r <= 14] = cavity
    volume += rng.normal(0.0, noise, size=shape).astype(np.float32)
    volume = np.clip(volume, 0, 65535).astype(np.uint16)
    if pad:
        # Reorientation-style constant fill in one corner block.
        volume[:20, :20, :] = 0
    return volume


class BackgroundOffsetEstimationTests(unittest.TestCase):
    def test_outside_recovers_air_peak(self):
        volume = _phantom()
        value, info = estimate_background_peak(volume, 10000, region=REGION_OUTSIDE)
        self.assertIsNotNone(value, info)
        self.assertLess(abs(value - 3000), 60)
        self.assertEqual(info['method'], 'distance_guarded_peak')

    def test_outside_ignores_enclosed_cavity(self):
        volume = _phantom(cavity=7000.0)
        value, _ = estimate_background_peak(volume, 10000, region=REGION_OUTSIDE)
        self.assertLess(abs(value - 3000), 60)

    def test_outside_prefers_far_air_over_soft_tissue(self):
        # Bone threshold inside a soft-tissue body: the tissue right next to
        # the foreground is below threshold but is not air.
        rng = np.random.default_rng(1)
        shape = (96, 96, 96)
        zz, yy, xx = np.indices(shape, dtype=np.float32)
        r = np.sqrt((zz - 48) ** 2 + (yy - 48) ** 2 + (xx - 48) ** 2)
        volume = np.full(shape, 1000.0, dtype=np.float32)
        # Body fills most of the field of view, as in whole-animal CT. (A thin
        # tissue layer is covered by the air-exclusion test below.)
        volume[r <= 40] = 8000.0
        volume[r <= 12] = 20000.0
        volume += rng.normal(0.0, 300.0, size=shape).astype(np.float32)
        volume = np.clip(volume, 0, 65535).astype(np.uint16)
        value, _ = estimate_background_peak(volume, 15000, region=REGION_OUTSIDE)
        self.assertLess(abs(value - 1000), 80)
        # The complementary near band finds the soft tissue instead.
        tissue, info = estimate_background_peak(volume, 15000, region=REGION_SURROUNDING_TISSUE)
        self.assertLess(abs(tissue - 8000), 80)
        self.assertEqual(info['region'], REGION_SURROUNDING_TISSUE)

    def test_tissue_found_when_thin_layer_shares_near_band_with_air(self):
        # Thin soft tissue around bone (skulls, limbs): air is a much
        # narrower peak than tissue, so the fullest histogram bin is air
        # (seen on Scanco skull CT, where tissue ~35,000 lost to air ~32,790).
        # The brightest significant mode is the tissue.
        rng = np.random.default_rng(2)
        shape = (96, 96, 96)
        zz, yy, xx = np.indices(shape, dtype=np.float32)
        r = np.sqrt((zz - 48) ** 2 + (yy - 48) ** 2 + (xx - 48) ** 2)
        volume = np.full(shape, 1000.0, dtype=np.float32)
        noise = np.full(shape, 60.0, dtype=np.float32)
        volume[r <= 30] = 8000.0
        noise[r <= 30] = 900.0
        volume[r <= 10] = 20000.0
        volume += rng.normal(0.0, 1.0, size=shape).astype(np.float32) * noise
        volume = np.clip(volume, 0, 65535).astype(np.uint16)
        tissue, info = estimate_background_peak(volume, 15000, region=REGION_SURROUNDING_TISSUE)
        self.assertLess(abs(tissue - 8000), 250, info)
        self.assertEqual(info['method'], METHOD_NAME_SURROUNDING)
        self.assertGreater(info['threshold_margin'], 0)
        # Surrounding air still takes the most common value, the air.
        air, _ = estimate_background_peak(volume, 15000, region=REGION_OUTSIDE)
        self.assertLess(abs(air - 1000), 40)

    def test_tissue_shell_next_to_specimen_deep_in_large_body(self):
        # Bone deep inside a body that sits in low-density packing (paper,
        # foam) inside a holder, as in SkyScan whole-mouse CT (F20G1F08): a
        # pooled near band is mostly packing (its volume grows with distance)
        # and peaked on packing. Closeness weighting keeps the tissue next to
        # the specimen dominant, and it is also the brightest mode.
        rng = np.random.default_rng(3)
        shape = (128, 128, 128)
        zz, yy, xx = np.indices(shape, dtype=np.float32)
        r = np.sqrt((zz - 64) ** 2 + (yy - 64) ** 2 + (xx - 64) ** 2)
        volume = np.full(shape, 1000.0, dtype=np.float32)
        volume[r <= 50] = 2500.0
        volume[r <= 24] = 8000.0
        volume[r <= 6] = 20000.0
        volume += rng.normal(0.0, 300.0, size=shape).astype(np.float32)
        volume = np.clip(volume, 0, 65535).astype(np.uint16)
        tissue, info = estimate_background_peak(volume, 15000, region=REGION_SURROUNDING_TISSUE)
        self.assertLess(abs(tissue - 8000), 150, info)

    def test_tissue_found_when_bone_threshold_is_close_to_tissue(self):
        # Weakly mineralised bone (P15 mouse skulls, Bmp6 cohort): the bone
        # threshold sits only ~2 noise standard deviations above the soft
        # tissue, so on raw voxels tissue crosses it in scattered specks.
        # With the specimen mask taken on raw voxels the specks hid all
        # tissue behind the edge guard and the estimate landed on the air
        # shoulder (~31,880 instead of ~32,850). The mask on blurred voxels
        # has no specks.
        rng = np.random.default_rng(5)
        shape = (96, 96, 96)
        zz, yy, xx = np.indices(shape, dtype=np.float32)
        r = np.sqrt((zz - 48) ** 2 + (yy - 48) ** 2 + (xx - 48) ** 2)
        volume = np.full(shape, 1000.0, dtype=np.float32)
        volume[r <= 36] = 2000.0
        volume[r <= 12] = 5000.0
        volume += rng.normal(0.0, 160.0, size=shape).astype(np.float32)
        volume = np.clip(volume, 0, 65535).astype(np.uint16)
        tissue, info = estimate_background_peak(volume, 2300, region=REGION_SURROUNDING_TISSUE)
        self.assertLess(abs(tissue - 2000), 60, info)
        air, _ = estimate_background_peak(volume, 2300, region=REGION_OUTSIDE)
        self.assertLess(abs(air - 1000), 40)

    def test_surrounding_never_below_air_without_tissue(self):
        # Whole-specimen threshold with no tissue around it (MusMorph E17.5
        # embryo heads): next to the specimen there is only air, a thin
        # bright halo, and air that fades darker towards zero resampling
        # padding near the specimen. The old air-exclusion rule took the
        # fullest bin left after cutting +-3 sigma of air, which was the dark
        # fade (4,000-5,700 below air on 3 of 20 embryos). The brightest mode
        # is at or above air.
        rng = np.random.default_rng(6)
        shape = (112, 112, 112)
        zz, yy, xx = np.indices(shape, dtype=np.float32)
        r = np.sqrt((zz - 56) ** 2 + (yy - 50) ** 2 + (xx - 56) ** 2)
        volume = np.full(shape, 20000.0, dtype=np.float32)
        volume[r <= 26] = 40000.0
        # Smooth PSF halo of the specimen into the air.
        volume = ndimage.gaussian_filter(volume, 2.5)
        # Air fades by up to 4,000 over the 14 voxels before the padding,
        # which starts 10 voxels beyond the specimen along y.
        fade = np.clip((yy - 72.0) / 14.0, 0.0, 1.0)
        volume -= 4000.0 * fade
        volume += rng.normal(0.0, 700.0, size=shape).astype(np.float32)
        volume[yy >= 86] = 0.0
        volume = np.clip(volume, 0, 65535).astype(np.uint16)
        value, info = estimate_background_peak(volume, 30000, region=REGION_SURROUNDING_TISSUE)
        self.assertIsNotNone(value, info)
        self.assertGreaterEqual(value, 20000 - 150, info)
        self.assertLess(value, 30000, info)

    def test_padding_boundary_layer_is_fill(self):
        # The zero layer touching the data has a mixed neighbourhood, so the
        # constant-neighbourhood test alone misses it.
        volume = np.full((24, 24, 24), 500, dtype=np.uint16)
        rng = np.random.default_rng(7)
        volume += rng.integers(0, 50, size=volume.shape, dtype=np.uint16)
        volume[:, :, 12:] = 0
        fill = _fill_voxel_mask(volume, volume < 1000)
        self.assertTrue(np.all(fill[:, :, 12:]))
        self.assertFalse(np.any(fill[:, :, :12]))

    def test_constant_padding_is_ignored(self):
        volume = _phantom(pad=True)
        value, _ = estimate_background_peak(volume, 10000, region=REGION_OUTSIDE)
        self.assertLess(abs(value - 3000), 60)

    def test_specimen_filling_view_falls_back(self):
        volume = np.full((32, 32, 32), 20000, dtype=np.uint16)
        value, info = estimate_background_peak(volume, 10000)
        self.assertIsNone(value)
        self.assertIn('fallback_reason', info)

    def test_uint8_volume(self):
        volume = _phantom(air=40.0, tissue=200.0, noise=6.0).astype(np.float32)
        volume = np.clip(volume, 0, 255).astype(np.uint8)
        value, _ = estimate_background_peak(volume, 120)
        self.assertLess(abs(value - 40), 2)

    def test_stride_and_region_helpers(self):
        self.assertEqual(choose_sampling_stride((100, 100, 100)), 2)
        self.assertGreaterEqual(choose_sampling_stride((2000, 2000, 2000)), 8)
        self.assertEqual(normalize_region('bogus'), REGION_OUTSIDE)
        self.assertEqual(normalize_region('surrounding_tissue'), REGION_SURROUNDING_TISSUE)


if __name__ == '__main__':
    unittest.main()
