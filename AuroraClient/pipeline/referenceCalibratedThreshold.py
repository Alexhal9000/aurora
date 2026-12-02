"""Reference-calibrated threshold (local edge position).

Carries the threshold the user confirmed on the reference scan over to every
other scan by matching WHERE the threshold sits on the specimen's edges,
instead of matching a grey value, a histogram peak or a voxel count.

Why the edge position. A threshold places the specimen surface somewhere on
the intensity ramp between the material outside (air, medium, soft tissue or
a zeroed background) and the specimen. Locally, every boundary voxel has a
background level ``Lmin`` and a specimen level ``Lmax`` (minimum and maximum
of the blurred volume in a small neighbourhood), and the threshold sits at the
fraction ``phi = (T - Lmin) / (Lmax - Lmin)`` of that local step. The median
of ``phi`` over the mask surface is the threshold's edge position: 0 at the
background, 1 at the specimen plateau. It is

* invariant to any gain and offset of the grey values (scanner, export or
  reconstruction settings; a Background Offset shift), because ``T``,
  ``Lmin`` and ``Lmax`` change together;
* local: padding written by resampling, air, holders and the amount of
  anatomy in the field of view enter only through the edges they share with
  the specimen, not through global histogram peaks or voxel counts;
* the classic iso-fraction rule of edge detection: on a blurred step edge the
  contour at a fixed fraction of the step stays at the same physical place
  whatever the step height, so a denser or thinner specimen keeps the same
  boundary location (a fixed grey value would move it outwards or inwards).

Validation (this code, leave-reference-out over 191 volumes from finished
projects: C57 adult skulls, E10.5 and E17.5 embryos, human MRI, MusMorph
adult skulls with hand-placed thresholds; each scan in turn the reference and
the others propagated, at the final, before intensity normalisation and before
background offset stages; scripts and results in BHTools/diagnostics).
Median error over the 10 cohort/stage groups in units of 1/200 of the scan's
1-99.9% intensity range: 7.0, unchanged (7.0) when every target is given a
random gain of 0.8-1.25 and offset of +-5%, while copying the reference
threshold goes from 4.3 (finished cohorts are already offset-corrected or
histogram-matched) to 27.2. Per group: C57 1.4-1.8 (copying 1.5-1.7), MusMorph
skulls 1.8 (2.6), E17.5 14.8-24.8 (15.8-29.9), E10.5 6.9-7.1 (4.2-4.4), MRI
24.4 (19.7). Its error is the spread of the true thresholds' edge positions
across scans divided by how fast ``phi`` changes with the threshold
(``phi_slope`` in the provenance), so cohorts whose correct thresholds do not
sit at a consistent edge position (soft-tissue embryos, MRI) are the weak
case. Histogram rules (peak + offset, tail decay points, mirrored background
noise), the air/soft-tissue anchors of the previous version, a percentile
seed (it lands on another edge when cropping or cleaning changes how much of
the volume the specimen fills) and other mask fingerprints (specks, Euler
number, roughness, power spectrum, surface/volume) did worse.

Method, with ``T_R`` the reference threshold:

1. Sampling. Each volume is subsampled with the smallest integer stride that
   leaves at most ``MAX_SAMPLED_VOXELS`` voxels and blurred with a Gaussian of
   ``BLUR_SIGMA`` sampled voxels (noise specks of the raw voxels would make
   their own edges). A pile on the minimum (at least ``FLOOR_PILE_FRACTION``
   of the voxels exactly on the minimum: padding, clipping, a zeroed
   background) is excluded from masks and from the intensity range; it still
   counts as a local background level, which it physically is next to the
   specimen.
2. Local levels. ``Lmin`` / ``Lmax``: minimum / maximum filter of size
   ``LEVEL_WINDOW`` of the blurred samples, computed once per scan.
3. Edge position at ``t``: mask ``M = blurred > t`` (pile excluded), boundary
   ``M`` minus its erosion, ``phi(t)`` = median over the boundary voxels with
   ``Lmax > Lmin`` of ``(t - Lmin) / (Lmax - Lmin)`` clipped to [0, 1].
4. Reference: ``phi_R = phi(T_R)`` and the range position
   ``r_R = (T_R - a_R) / (b_R - a_R)``, with ``a`` and ``b`` the 1st and 99.9th
   percentiles of the non-pile samples.
5. Target: the seed is ``a + r_R (b - a)`` in the target's own range
   (invariant to gain and offset like ``phi``, and unlike a percentile not
   moved by how much of the volume the specimen fills: on cropped or cleaned
   scans the reference threshold's percentile can land on another edge).
   ``phi`` is evaluated on a grid around the seed,
   ``seed + k * u`` with ``u`` 1/200 of the 1-99.9% range and ``k`` in
   ``GRID_STEPS``; the crossing of ``phi_R`` nearest the seed is refined by
   ``BISECTION_STEPS`` bisections. When the local grid has no crossing (the
   seed fell in a sparse part of the histogram, e.g. a sharp specimen with
   few partial-volume voxels), a ``WIDE_GRID_POINTS`` grid over the 0.5-99.95%
   range is searched instead (``wide_search`` in the provenance). Without any
   crossing the seed is used and the rule is ``percentile``.

Provenance (``threshold_calibration`` in the scan metadata): reference
``phi`` and range position, seed, number of crossings, rule, and ``phi_slope``
(change of ``phi`` per unit ``u`` at the result; a flat edge position means a
poorly determined threshold).

Caution: the edge position follows the specimen's own contrast. When the
specimen's density itself is the phenotype (e.g. a hypomineralised mutant),
the threshold follows its lower contrast and segments the same boundary,
rather than excluding the weaker material as a fixed grey value would; use
Reference Threshold for All on scans with a common intensity scale when the
grey value itself must be kept.

Scan profile (clipped or offset scans). Scans do not always arrive with
both air and tissue: Background Offset Correction stores ``max(I, b) - b``
(everything below the background ``b`` clipped to 0), exports can be
windowed (air stored as the lowest value), and some scans are bone only
(everything else blanked) or have no soft tissue (dry bone). Which of these
a scan is, is read from its own voxels, not from metadata, by
``scan_profile`` (one histogram of a stride-2 sample, about a second):

* Clipped floor: at least ``FLOOR_PILE_FRACTION`` of the stored voxels sit
  exactly on the minimum (noisy measurements never repeat their extreme).
* Background peaks: histogram peaks whose mass (count within the
  half-maximum width) is at least ``BACKGROUND_PEAK_FRACTION`` of the
  largest, no wider than ``MAX_WIDTH_RATIO`` times the narrowest one, two at
  most. Air and soft tissue are large homogeneous classes (Bmp6 P15: 100%
  and 55%; after an air offset pile 100% and tissue 69%); the dense
  specimen and noise bumps stay at or below 3.3% (bone-only export). The
  histogram is padded by one empty bin so that a pile on the first bin
  counts as a peak (``find_peaks`` cannot see it otherwise).

Scenarios (``ScanState.scenario``):

* ``air_tissue``: not clipped, two background peaks (the usual raw scan).
* ``single_background``: not clipped, one (no soft tissue around the
  specimen, or thin tissue that makes no peak). Tissue is still measured
  spatially by the background estimator.
* ``air_clipped``: clipped, tissue peak above the pile (air offset, or a
  window starting inside air): the pile is air.
* ``floor_clipped``: clipped, no peak above the pile (tissue offset, bone
  only): the pile holds everything below the specimen and is taken as the
  tissue level; air is gone.

Uses: the per-scan Li / Otsu rule (``li_above_background_peaks``,
``otsu_above_background_peaks``) skips the scan's own background peaks (two,
or one when the pile holds both). The calibration does not need the profile:
it reads local edges only and excludes the clipped pile itself.

All constants are fixed; there are no settings.

Speed (2026-11-29). The blur, the local minimum / maximum and the erosion of every
``phi`` evaluation run in threaded slabs (``parallelVolumeOps``), which give the same
arrays as the SciPy calls, so thresholds and provenance are unchanged.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage, signal
from skimage.filters import threshold_li, threshold_otsu

# Same arrays as scipy.ndimage's gaussian_filter / minimum_filter / maximum_filter /
# binary_erosion, in threaded slabs (exact; tests: test_parallel_gaussian,
# test_parallel_edge_filters). AURORA_FAST_VOLUME_OPS=0 calls SciPy directly.
from . import parallelVolumeOps

METHOD_NAME = 'reference_calibrated_edge_position'

# Edge-position calibration (module docstring, Method).
# Largest subsample analysed per scan (integer stride).
MAX_SAMPLED_VOXELS = 12_000_000
# Gaussian blur of the samples before masking, in sampled voxels.
BLUR_SIGMA = 1.0
# Size of the local minimum / maximum filters giving the local levels.
LEVEL_WINDOW = 5
# Grid unit: this fraction of the 1-99.9% intensity range, and the grid steps.
GRID_UNIT_FRACTION = 1.0 / 200.0
GRID_STEPS = (0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36)
# Points of the whole-range grid used when the local grid has no crossing.
WIDE_GRID_POINTS = 64
# Bisections refining the crossing between two grid points.
BISECTION_STEPS = 8
# Histogram peaks of the per-scan Li / Otsu rule: bins and minimum peak
# distance in bins (the same rule as the automatic threshold after extraction).
PROVISIONAL_BINS = 256
PROVISIONAL_PEAK_DISTANCE = 10
# The provisional histogram only needs a coarse sample of the volume.
PROVISIONAL_STRIDE = 2
# Scan profile: share of stored voxels on the minimum that marks a clipped
# floor, and minimum height of a background peak relative to the tallest.
FLOOR_PILE_FRACTION = 0.01
BACKGROUND_PEAK_FRACTION = 0.10
MAX_WIDTH_RATIO = 3.0
PILE_MAX_WIDTH_BINS = 1.5
MAX_BACKGROUND_PEAKS = 2

SCENARIO_AIR_TISSUE = 'air_tissue'
SCENARIO_SINGLE_BACKGROUND = 'single_background'
SCENARIO_AIR_CLIPPED = 'air_clipped'
SCENARIO_FLOOR_CLIPPED = 'floor_clipped'


@dataclass(frozen=True)
class ScanState:
    """What a scan's stored voxels hold below the specimen (see module docstring).

    ``shift``: grey value already subtracted by Background Offset (from
    metadata; converts stored to original grey values, 0 when unknown).
    ``scenario``: one of the ``SCENARIO_*`` values.
    ``floor``: the clipped class, ``'air'``, ``'background'`` (everything
    below the specimen) or None; ``floor_value`` its stored value.
    ``background_peaks``: background classes to skip in the histogram.
    """
    shift: float = 0.0
    scenario: str = SCENARIO_AIR_TISSUE
    floor: str = None
    floor_value: float = 0.0
    floor_fraction: float = 0.0
    background_peaks: int = 2

    def as_info(self):
        return {
            'scenario': self.scenario,
            'offset_shift': self.shift,
            'floor': self.floor,
            'floor_value': self.floor_value,
            'floor_fraction': round(self.floor_fraction, 4),
            'background_peaks': self.background_peaks,
        }


NO_OFFSET = ScanState()


def offset_shift_from_metadata(metadata, existing_edit_stems):
    """Total Background Offset shift in a scan's newest edit, from its metadata.

    ``background_offset_history`` lists every backfixed edit and its shift;
    entries whose edit no longer exists (deleted) are ignored. The shifts
    add up, since each correction is applied to the previous edit. Only
    used to convert stored to original grey values; what was clipped is
    read from the voxels (``scan_profile``).
    """
    history = metadata.get('background_offset_history') or []
    existing = set(existing_edit_stems)
    return float(sum(
        int(entry.get('shift') or 0) for entry in history
        if isinstance(entry, dict) and entry.get('edit') in existing
    ))


def _histogram_peaks(values):
    """Histogram peaks ranked by mass: ``(edges, peak_bins, masses, widths)``.

    The histogram is padded with an empty bin at both ends so that a pile on
    the first or last bin (clipped background) is a peak. A peak's mass is
    the count between its half-maximum crossings and its width that
    distance in bins: a clipped pile is one tall bin, a soft-tissue peak a
    lower but wider one, so mass compares them fairly where height does not.
    """
    hist, edges = np.histogram(values, bins=PROVISIONAL_BINS)
    padded = np.concatenate([[0], hist, [0]]).astype(np.float64)
    peaks, _ = signal.find_peaks(padded, distance=PROVISIONAL_PEAK_DISTANCE)
    if not peaks.size:
        return edges, peaks, np.zeros(0), np.zeros(0)
    widths, _, left, right = signal.peak_widths(padded, peaks, rel_height=0.5)
    masses = np.array([
        padded[int(np.floor(lo)):int(np.ceil(hi)) + 1].sum() for lo, hi in zip(left, right)
    ])
    order = np.argsort(masses)[::-1]
    return edges, peaks[order] - 1, masses[order], widths[order]


def _background_peak_bins(values):
    """Bins of the background peaks, largest mass first (at most two).

    Background classes (air, soft tissue) are large and homogeneous: a peak
    counts when its mass is at least ``BACKGROUND_PEAK_FRACTION`` of the
    largest and it is no wider than ``MAX_WIDTH_RATIO`` times the narrowest
    unclipped background peak (a dense specimen is spread over a wide range
    of grey values; a clipped pile is one bin and is not used as the width
    reference).
    """
    edges, peaks, masses, widths = _histogram_peaks(values)
    if not peaks.size:
        return edges, []
    big = [i for i in range(peaks.size) if masses[i] >= BACKGROUND_PEAK_FRACTION * masses[0]]
    unclipped = [widths[i] for i in big if widths[i] > PILE_MAX_WIDTH_BINS]
    if unclipped:
        limit = MAX_WIDTH_RATIO * min(unclipped)
        big = [i for i in big if widths[i] <= limit]
    return edges, [int(peaks[i]) for i in big[:MAX_BACKGROUND_PEAKS]]


def scan_profile(data, shift=0.0):
    """``ScanState`` of a scan read from its stored (unblurred) voxels."""
    values = _sample(data)
    lo = float(values.min())
    floor_fraction = float(np.count_nonzero(values == lo)) / float(values.size)
    clipped = floor_fraction >= FLOOR_PILE_FRACTION
    _, background = _background_peak_bins(values)
    n_peaks = len(background)
    if clipped:
        if n_peaks >= 2:
            scenario, floor = SCENARIO_AIR_CLIPPED, 'air'
        else:
            scenario, floor = SCENARIO_FLOOR_CLIPPED, 'background'
    else:
        floor = None
        scenario = SCENARIO_AIR_TISSUE if n_peaks >= 2 else SCENARIO_SINGLE_BACKGROUND
    return ScanState(
        shift=float(shift), scenario=scenario, floor=floor,
        floor_value=lo if clipped else 0.0, floor_fraction=floor_fraction,
        background_peaks=max(1, n_peaks),
    )


def _li(values):
    """Li's threshold with the 95th-percentile initial guess kept inside the range."""
    lo = float(np.min(values))
    hi = float(np.max(values))
    if hi <= lo:
        return lo
    margin = max((hi - lo) * 0.01, 1.0)
    guess = float(np.clip(np.percentile(values, 95), lo + margin, hi - margin))
    return float(threshold_li(values, initial_guess=guess))


def _sample(data):
    values = np.asarray(data)[::PROVISIONAL_STRIDE, ::PROVISIONAL_STRIDE, ::PROVISIONAL_STRIDE]
    return values.astype(np.float32).ravel()


def _above_background_peaks(data, background_peaks=2):
    """``(last_background_peak, values_above_it)`` of a subsampled volume, or None.

    The ``background_peaks`` largest background peaks of the histogram
    (``_background_peak_bins``; the count comes from the scan profile) and
    the values above the highest of them. The histogram is computed on the
    data passed in (blurred for the menu methods), the count on stored voxels.
    """
    values = _sample(data)
    edges, bins = _background_peak_bins(values)
    if len(bins) < background_peaks:
        return None
    level = float(edges[max(bins[:background_peaks])])
    above = values[values > level]
    if not above.size or float(above.max()) <= float(above.min()):
        return None
    return level, above


def li_above_background_peaks(data, offset=NO_OFFSET):
    """Li's method on the values above the background peaks, or None.

    The rule of the automatic threshold after extraction, also used by the
    Align Thresholds "Li's Method" button. In a specimen scan the two highest
    histogram peaks are background (air) and soft tissue; Li's method on the
    whole volume then separates air from tissue (Bmp6 P15 skulls: ~32,270,
    between air 31,780 and tissue 32,870), while Li's method on what lies
    above the second peak separates the dense specimen (~33,300). The
    number of background peaks comes from the scan's profile (``ScanState``:
    one when a clipped pile holds both). Returns None when there are too
    few peaks or nothing lies above them.
    """
    split = _above_background_peaks(data, offset.background_peaks)
    if split is None:
        return None
    level, above = split
    return max(_li(above), level)


def otsu_above_background_peaks(data, offset=NO_OFFSET):
    """Otsu's method with the background-peak rule of ``li_above_background_peaks``.

    Otsu on the whole volume splits the two largest classes, air and soft
    tissue (Bmp6 P15 skulls: ~32,370), so it is run on the values above the
    background peaks. Returns None like ``li_above_background_peaks``.
    """
    split = _above_background_peaks(data, offset.background_peaks)
    if split is None:
        return None
    level, above = split
    return max(float(threshold_otsu(above)), level)


def li_on_all(data):
    """Li's method on all values (subsampled like ``li_above_background_peaks``)."""
    return _li(_sample(data))


def otsu_on_all(data):
    """Otsu's method on all values (subsampled like ``otsu_above_background_peaks``)."""
    return float(threshold_otsu(_sample(data)))


# --- Edge-position calibration (module docstring, Method) -------------------

class _EdgeProfile:
    """Blurred subsample of one scan with its local levels; ``phi(t)`` on demand.

    Thresholds are in the scan's stored units. Built once per scan; each
    ``phi`` evaluation is one comparison, one erosion and one median.
    """

    def __init__(self, data):
        data = np.asarray(data)
        stride = 1
        while np.prod([-(-n // stride) for n in data.shape]) > MAX_SAMPLED_VOXELS:
            stride += 1
        sampled = np.ascontiguousarray(data[::stride, ::stride, ::stride]).astype(np.float32)
        self.stride = stride
        # Pile on the minimum: padding, clipped or zeroed background (step 1).
        lo = float(sampled.min())
        pile = sampled == lo
        self.pile_fraction = float(np.count_nonzero(pile)) / float(pile.size)
        self.pile = pile if self.pile_fraction >= FLOOR_PILE_FRACTION else None
        values = sampled[~self.pile] if self.pile is not None else sampled.ravel()
        values = values[:: max(1, values.size // 2_000_000)]
        self.sorted_values = np.sort(values.astype(np.float64))
        p1, p999 = np.percentile(self.sorted_values, [1.0, 99.9])
        self.range_lo, self.range_hi = float(p1), float(p999)
        self.unit = max(float(p999 - p1) * GRID_UNIT_FRACTION, 1e-6)
        self.blurred = parallelVolumeOps.gaussian_filter(sampled, BLUR_SIGMA)
        del sampled
        self.level_min = parallelVolumeOps.minimum_filter(self.blurred, LEVEL_WINDOW)
        self.level_max = parallelVolumeOps.maximum_filter(self.blurred, LEVEL_WINDOW)
        self._cache = {}

    def phi(self, t):
        """Median edge position of threshold ``t`` over the mask surface, or None."""
        t = float(t)
        if t in self._cache:
            return self._cache[t]
        mask = self.blurred > t
        if self.pile is not None:
            mask &= ~self.pile
        result = None
        if mask.any() and not mask.all():
            boundary = mask & ~parallelVolumeOps.binary_erosion(mask)
            lo = self.level_min[boundary]
            step = self.level_max[boundary] - lo
            ok = step > 0
            if ok.any():
                result = float(np.median(np.clip((t - lo[ok]) / step[ok], 0.0, 1.0)))
        self._cache[t] = result
        return result


def _brackets(profile, thresholds, target):
    """Grid intervals ``(t0, phi0, t1, phi1)`` in which ``phi`` crosses ``target``."""
    grid = [(float(t), profile.phi(t)) for t in thresholds]
    grid = [(t, p) for t, p in grid if p is not None]
    return [
        (t0, p0, t1, p1) for (t0, p0), (t1, p1) in zip(grid[:-1], grid[1:])
        if (p0 - target) * (p1 - target) <= 0 and p0 != p1
    ]


def reference_calibration(reference_data, reference_threshold, offset=NO_OFFSET):
    """Edge position and range position of the reference threshold (module docstring, step 4).

    ``reference_threshold`` is in the reference's stored units. ``offset``
    (its ``ScanState``) is only recorded; the edge position needs no anchors.
    Returns a dict with ``threshold``, ``phi`` and ``range_position`` (``phi``
    None when the threshold selects nothing or everything).
    """
    profile = _EdgeProfile(reference_data)
    thr = float(reference_threshold)
    return {
        'threshold': thr,
        'phi': profile.phi(thr),
        'range_position': (thr - profile.range_lo) / max(profile.range_hi - profile.range_lo, 1e-6),
        'sampling_stride': profile.stride,
        'reference_state': offset.as_info(),
    }


def calibrated_threshold(data, calibration, offset=NO_OFFSET):
    """Threshold of one scan (stored units) from the reference ``calibration``: ``(value, info)``.

    The threshold whose edge position equals the reference's, searched around
    the scan's own range-position seed (module docstring, step 5). ``info`` is the
    provenance stored in the scan metadata.
    """
    profile = _EdgeProfile(data)
    # Seed: the reference threshold's position in this scan's own intensity range.
    seed = profile.range_lo + calibration['range_position'] * (profile.range_hi - profile.range_lo)
    target = calibration.get('phi')
    info = {
        'method': METHOD_NAME,
        'reference_threshold': calibration['threshold'],
        'reference_phi': target,
        'reference_range_position': calibration['range_position'],
        'reference_state': calibration.get('reference_state'),
        'state': offset.as_info(),
        'sampling_stride': profile.stride,
        'grid_unit': profile.unit,
        'seed': seed,
    }
    value, rule, crossings = seed, 'percentile', 0
    if target is not None:
        steps = sorted({-k for k in GRID_STEPS} | set(GRID_STEPS))
        brackets = _brackets(profile, [seed + k * profile.unit for k in steps], target)
        if not any(b[3] > b[1] for b in brackets):
            # The seed can land away from the edge (e.g. a scan whose range is
            # stretched by a holder or a bright inclusion): search the whole range.
            lo, hi = np.percentile(profile.sorted_values, [0.5, 99.95])
            brackets = _brackets(profile, np.linspace(lo, hi, WIDE_GRID_POINTS), target)
            info['wide_search'] = True
        crossings = len(brackets)
        # Prefer crossings where phi rises with the threshold, as it does on
        # the specimen edge; a falling crossing is the mask jumping to another
        # edge (e.g. air to soft tissue when the seed lands below the specimen).
        rising = [b for b in brackets if b[3] > b[1]]
        brackets = rising or brackets
        if brackets:
            # The crossing nearest the seed; bisection inside its bracket.
            t0, p0, t1, p1 = min(brackets, key=lambda b: min(abs(b[0] - seed), abs(b[2] - seed)))
            for _ in range(BISECTION_STEPS):
                tm = 0.5 * (t0 + t1)
                pm = profile.phi(tm)
                if pm is None:
                    break
                if (p0 - target) * (pm - target) <= 0:
                    t1, p1 = tm, pm
                else:
                    t0, p0 = tm, pm
            value = t0 + (target - p0) * (t1 - t0) / (p1 - p0) if p1 != p0 else 0.5 * (t0 + t1)
            rule = 'edge_position'
    lo_phi, hi_phi = profile.phi(value - profile.unit), profile.phi(value + profile.unit)
    slope = (hi_phi - lo_phi) / 2.0 if lo_phi is not None and hi_phi is not None else None
    info.update({'rule': rule, 'crossings': crossings, 'phi': profile.phi(value),
                 'phi_slope': slope, 'value': float(value)})
    return float(value), info
