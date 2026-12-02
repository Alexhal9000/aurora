"""Reference-calibrated threshold (edge position) and the per-scan Li / Otsu rule on synthetic phantoms."""

import unittest

import numpy as np
from scipy import ndimage

from pipeline.referenceCalibratedThreshold import (
    calibrated_threshold,
    li_above_background_peaks,
    offset_shift_from_metadata,
    otsu_above_background_peaks,
    reference_calibration,
    scan_profile,
)


# Point-spread blur of the phantoms, in voxels.
PSF_SIGMA = 1.5


def _offset(volume, shift):
    """Background Offset Correction as stored: max(I, b) - b."""
    t = volume.dtype.type(shift)
    return np.maximum(volume, t) - t


def _skull(offset=0.0, gain=1.0, bone=5000.0, seed=0):
    """Bone ball inside a soft-tissue ball in air: air 1000, tissue 2000.

    ``offset`` and ``gain`` model a different scanner or export,
    ``I' = offset + gain * I``; ``bone`` models a different phenotype. The
    point-spread blur gives the partial-volume voxels every real scan has
    between its materials (a hard step leaves the histogram empty there).
    """
    rng = np.random.default_rng(seed)
    shape = (96, 96, 96)
    zz, yy, xx = np.indices(shape, dtype=np.float32)
    r = np.sqrt((zz - 48) ** 2 + (yy - 48) ** 2 + (xx - 48) ** 2)
    volume = np.full(shape, 1000.0, dtype=np.float32)
    volume[r <= 36] = 2000.0
    volume[r <= 12] = bone
    volume = ndimage.gaussian_filter(volume, PSF_SIGMA)
    volume += rng.normal(0.0, 60.0, size=shape).astype(np.float32)
    volume = offset + gain * volume
    return np.clip(volume, 0, 65535).astype(np.uint16)


class ReferenceCalibratedThresholdTests(unittest.TestCase):
    def setUp(self):
        # Reference threshold 3000: one third of the tissue (2000) to bone (5000) step.
        self.reference = _skull()
        self.calibration = reference_calibration(self.reference, 3000.0)

    def test_reference_edge_position(self):
        self.assertLess(abs(self.calibration['phi'] - 1.0 / 3.0), 0.08, self.calibration)

    def test_offset_and_gain_change_is_followed(self):
        value, info = calibrated_threshold(_skull(offset=4000.0, gain=1.5, seed=1), self.calibration)
        self.assertEqual(info['rule'], 'edge_position')
        self.assertLess(abs(value - (4000.0 + 1.5 * 3000.0)), 60, info)

    def test_denser_bone_keeps_the_boundary(self):
        # Denser bone in the target: the threshold follows the bone's own edge,
        # so the segmented ball keeps the reference's size (a copied grey value
        # would not move, but the same fraction of a taller step does).
        target = _skull(bone=9000.0, seed=2)
        value, info = calibrated_threshold(target, self.calibration)
        ref_volume = np.count_nonzero(self.reference > 3000.0)
        self.assertLess(abs(np.count_nonzero(target > value) / ref_volume - 1.0), 0.05, info)

    def test_padding_is_ignored(self):
        # Resampling padding (a pile at 0) must not move the threshold.
        target = _skull(offset=4000.0, gain=1.5, seed=1)
        padded = target.copy()
        padded[:, :, :20] = 0
        plain, _ = calibrated_threshold(target, self.calibration)
        value, info = calibrated_threshold(padded, self.calibration)
        self.assertLess(abs(value - plain), 40, info)

    def test_no_soft_tissue(self):
        # Dry bone in air: the edge is air to bone, the same fraction applies.
        rng = np.random.default_rng(3)
        shape = (96, 96, 96)
        zz, yy, xx = np.indices(shape, dtype=np.float32)
        r = np.sqrt((zz - 48) ** 2 + (yy - 48) ** 2 + (xx - 48) ** 2)
        volume = np.full(shape, 1500.0, dtype=np.float32)
        volume[r <= 20] = 5000.0
        volume = ndimage.gaussian_filter(volume, PSF_SIGMA)
        volume += rng.normal(0.0, 60.0, size=shape).astype(np.float32)
        value, info = calibrated_threshold(volume.astype(np.uint16), self.calibration)
        self.assertEqual(info['rule'], 'edge_position')
        self.assertLess(abs(value - (1500.0 + 3500.0 / 3.0)), 150, info)

    def test_scan_profile_scenarios(self):
        volume = _skull()
        bone_only = np.where(volume >= 3000, volume, 0).astype(volume.dtype)
        cases = {
            'air_tissue': volume,
            'air_clipped': _offset(volume, 1000),
            'floor_clipped': _offset(volume, 2000),
            'floor_clipped ': bone_only,
        }
        for scenario, data in cases.items():
            with self.subTest(scenario=scenario):
                self.assertEqual(scan_profile(data).scenario, scenario.strip())
        # Dry bone: one background class, no clipping.
        rng = np.random.default_rng(3)
        zz, yy, xx = np.indices((96, 96, 96), dtype=np.float32)
        r = np.sqrt((zz - 48) ** 2 + (yy - 48) ** 2 + (xx - 48) ** 2)
        dry = np.where(r <= 20, 5000.0, 1500.0) + rng.normal(0.0, 60.0, r.shape)
        self.assertEqual(scan_profile(dry.astype(np.uint16)).scenario, 'single_background')

    def test_offset_scans_and_reference_in_any_combination(self):
        # Reference and target corrected for air, for tissue, or not at all:
        # a Background Offset shift is an offset of the grey values, which the
        # edge position does not see (clipped values become the local background).
        ref = _skull()
        target = _skull(offset=4000.0, gain=1.5, seed=1)
        expected = 4000.0 + 1.5 * 3000.0
        ref_shifts = {'none': 0.0, 'air': 1000.0, 'tissue': 2000.0}
        tgt_shifts = {'none': 0.0, 'air': 5500.0, 'tissue': 7000.0}
        for ref_mode, ref_b in ref_shifts.items():
            ref_data = _offset(ref, ref_b)
            calibration = reference_calibration(ref_data, 3000.0 - ref_b, scan_profile(ref_data, ref_b))
            for tgt_mode, b in tgt_shifts.items():
                data = _offset(target, b)
                value, info = calibrated_threshold(data, calibration, scan_profile(data, b))
                with self.subTest(reference=ref_mode, target=tgt_mode):
                    self.assertLess(abs(value + b - expected), 80, info)

    def test_li_and_otsu_skip_clipped_background(self):
        # After an air offset the pile at 0 is the air peak; after a tissue
        # offset it holds air and tissue. Either way the threshold must stay
        # between tissue (2000) and bone (5000), as on the raw scan.
        volume = _skull()
        for shift in (0.0, 1000.0, 2000.0):
            stored = _offset(volume, shift)
            state = scan_profile(stored, shift)
            data = stored.astype(np.float32)
            for fn in (li_above_background_peaks, otsu_above_background_peaks):
                value = fn(data, state)
                with self.subTest(shift=shift, method=fn.__name__):
                    self.assertIsNotNone(value)
                    self.assertTrue(2000.0 < value + shift < 5000.0, value + shift)

    def test_offset_shift_from_metadata(self):
        meta = {
            'background_offset_history': [
                {'edit': 's_edit_0_backfixed', 'mode': 'auto_per_scan', 'shift': 300},
                {'edit': 's_edit_2_backfixed', 'mode': 'auto_per_scan', 'shift': 50},
            ],
        }
        # Edit 2 was deleted.
        self.assertEqual(offset_shift_from_metadata(meta, ['s', 's_edit_0_backfixed', 's_edit_1_x']), 300.0)
        self.assertEqual(offset_shift_from_metadata({}, ['s']), 0.0)

if __name__ == '__main__':
    unittest.main()
