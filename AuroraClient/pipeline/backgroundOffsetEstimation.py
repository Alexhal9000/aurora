"""Automatic background offset estimation (distance-guarded background peak / mode).

Background Offset Correction subtracts one intensity per scan so that the
background sits at 0 in every specimen. The value subtracted acts as a
baseline landmark: when it is the same physical quantity in every scan
(the peak of the medium that surrounds the specimen), the intensity
distributions of a cohort are aligned at least at their baseline, which
helps later normalisation, registration and AI pipelines. Values between
the background and the segmentation threshold are deliberately kept (shifted,
not zeroed), because the threshold itself carries an unknown error margin.

Method, for one scan with a confirmed segmentation threshold ``T``:

1. Sampling grid. The volume is sampled with an integer stride ``s``
   (at least 2, larger for big volumes so that at most
   ``MAX_SAMPLED_VOXELS`` voxels are analysed). Background statistics
   do not need full resolution and this bounds memory and time.
2. Specimen mask. ``F = blurred >= T``, the confirmed threshold applied to
   the noise-suppressed samples of step 5 (the blur is computed first).
   On the raw samples, soft tissue whose level sits only a few noise
   standard deviations below a bone threshold (young or weakly mineralised
   bone, e.g. P15 mouse skulls: tissue ~32,850, bone threshold ~33,220, a
   third of the raw foreground voxels were isolated 1-10 voxel specks)
   crosses the threshold in scattered single voxels. Those specks then
   count as specimen, the edge guard of step 6 removes every tissue voxel
   around them, and only air is left next to the specimen. The blur removes
   the specks (99.6% of the blurred mask is one component) while keeping the
   bone, so the mask is the specimen the threshold was chosen for.
3. Non-data voxels. Constant fill written by resampling or reorientation
   (corners padded with one value) is not a measurement. A voxel is treated
   as fill when its whole 3x3x3 neighbourhood holds one identical value and
   it is below ``T``; real detector noise practically never does that.
4. Exterior. Below-threshold voxels connected to the outside of the
   volume, i.e. not inside the hole-filled specimen. Only used to define
   the distance split in step 7 and the air region.
5. Noise suppression. A Gaussian blur (sigma = 1 sampled voxel) is applied
   (before step 2, which thresholds it). For stationary noise this narrows
   the background distribution around its centre, so the histogram peak
   becomes a stable estimate instead of a noise-driven pick.
6. Edge guard. The blur (and the imaging point-spread function) mixes
   specimen intensity into nearby voxels. Euclidean distance transforms give
   each voxel its distance ``d`` to the specimen and to fill voxels; only
   voxels with both distances >= ``g = 3 * sigma`` are used. Beyond three
   standard deviations a Gaussian puts < 0.2% of its weight across a plane.
7. Region. ``D*`` is the median distance to the specimen of the eligible
   exterior voxels; it is recorded for both regions.
   ``outside`` (Surrounding air): exterior voxels with ``d >= D*``, i.e. an
   outer margin defined by distance rather than by the volume border, so it
   still works on tight crops.
   ``surrounding_tissue`` (Surrounding tissue): every eligible below-threshold
   voxel around the specimen, inside or outside it (a bone threshold often
   leaves the body open, so inside/outside is not used), each weighted by
   its closeness to the specimen, ``w = exp(-(d - g) / L)`` with
   ``L = g``. "Tissue" is a figure of speech: the region is whatever
   surrounds the foreground, real soft tissue under a bone threshold or only
   the halo of air and medium next to a whole-specimen threshold. Weighting
   by closeness, rather than cutting a fixed shell, keeps the voxels next to
   the specimen dominant although the volume of a shell grows with its
   distance (SkyScan whole mouse F20G1F08: the pooled near band peaked on the
   packing around the body, the voxels next to the bone are soft tissue).
8. Peak.
   ``outside``: a histogram of the blurred values is built with the
   Freedman-Diaconis bin width; the fullest bin (the most common value, the
   air or medium) is refined to sub-bin precision with a three-point
   parabolic fit and rounded to the nearest integer intensity.
   ``surrounding_tissue``: the weighted histogram (same bins, smoothed with
   Silverman's kernel bandwidth so counting noise does not split a broad
   mode) usually holds several modes: the air or medium, which dominates any
   band of a thin layer, and the tissue or halo next to the specimen. Every
   mode whose prominence is at least ``MODE_PROMINENCE_FRACTION`` of the
   tallest is a candidate and the BRIGHTEST candidate is taken (refined as
   above). Soft tissue and the specimen halo are denser than the air around
   them, so the brightest surrounding distribution is the one wanted, and
   the air no longer needs to be measured and cut out. History: an earlier
   version cut ``A +- 3 s_A`` (air peak and spread from the far band) out of a
   fixed near shell and took the fullest remaining bin. With no tissue
   around the specimen (MusMorph E17.5 embryo heads, whole-specimen
   threshold) only two thin tails of the air remained: the halo above air
   and a darker band where the air fades towards the resampling padding.
   The fullest bin then sat on the edge of the cut, ``A + 3 s_A`` or, when the
   dark tail held more voxels, ``A - 3 s_A`` (3 of 20 embryos landed 4,000 to
   5,700 below air). Taking the brightest mode does not depend on the air
   spread and is at least the air level whenever air is one of the modes.
   Tested on 54 scans of 6 projects (2026-12-02): the 3 failing embryos
   moved from 4,000-5,700 below air to 900-1,400 above it; no scan fell
   more than ~300 below the Surrounding air estimate (two scans where the
   single surrounding mode sat within noise of it, or where the far region
   is itself body tissue); and it stays within 170 of the previous estimate
   where real soft tissue surrounds a bone threshold (C57 adult skulls,
   E10.5 embryos). All candidate modes and the
   distance from the chosen one to the threshold are recorded in the
   provenance, because a real sub-threshold distribution just below the
   threshold (e.g. cartilage under a bone threshold) is also brighter than
   the tissue around it and is then the one taken.

All constants are fixed (sigma, 3-sigma guard, median distance split, closeness
length, mode prominence), so there are no manual settings. If too few eligible voxels exist (e.g. specimen fills the field of
view), the caller's legacy estimator is used and the fallback is recorded.
"""

import math

import numpy as np
from scipy import ndimage, signal


# Region choices exposed to the user (the only option of this method).
REGION_OUTSIDE = 'outside'
REGION_SURROUNDING_TISSUE = 'surrounding_tissue'
VALID_REGIONS = (REGION_OUTSIDE, REGION_SURROUNDING_TISSUE)
DEFAULT_REGION = REGION_OUTSIDE

# Provenance method names. Surrounding air keeps the original name (its result
# is unchanged apart from the padding layer); Surrounding tissue changed rule
# on 2026-12-02 and gets its own name, so reports can tell the two apart from
# estimates stored by older versions.
METHOD_NAME = 'distance_guarded_peak'
METHOD_NAME_SURROUNDING = 'distance_weighted_brightest_mode'

# Upper bound on analysed voxels (about 252^3); sets the sampling stride.
MAX_SAMPLED_VOXELS = 16_000_000
# Minimum stride; matches the legacy estimator's every-other-voxel sampling.
MIN_STRIDE = 2
# Gaussian sigma in sampled voxels and the derived edge guard (3 sigma).
BLUR_SIGMA = 1.0
GUARD_SIGMAS = 3.0
# Percentile of exterior distances that bounds Surrounding air (d >= D*).
SPLIT_DISTANCE_PERCENTILE = 50.0
# Closeness length of the Surrounding tissue weights, in edge-guard widths:
# w = exp(-(d - g) / L), L = CLOSENESS_GUARDS * g. A voxel one guard further
# out counts e^-1 as much, so the specimen's immediate surroundings dominate.
CLOSENESS_GUARDS = 1.0
# Minimum prominence of a Surrounding tissue candidate mode, as a fraction of
# the tallest mode of the smoothed weighted histogram. Low enough to keep a
# thin halo or tissue layer next to a dominant air peak, high enough to ignore
# noise wiggles of the histogram.
MODE_PROMINENCE_FRACTION = 0.05
# Minimum smoothing of the weighted histogram before modes are searched, in
# bins. The actual smoothing is the larger of this and Silverman's kernel
# bandwidth of the weighted sample (see ``brightest_mode``).
MODE_SMOOTHING_BINS = 1.0
# Minimum number of selected voxels (effective number for weighted samples)
# needed for a trustworthy histogram peak.
MIN_SAMPLES = 2000
# A value is treated as a fill value when at least this fraction of the
# constant-neighbourhood fill voxels holds it (constant padding is one or a
# few values; flat noise-free patches of real data are many scattered values).
FILL_VALUE_FRACTION = 0.01
# Bin-count safety limits for the Freedman-Diaconis histogram.
MIN_BINS = 16
MAX_BINS = 4096


def normalize_region(region):
    """Return a valid region key; unknown or missing values use the default."""
    value = str(region or '').strip().lower()
    return value if value in VALID_REGIONS else DEFAULT_REGION


def choose_sampling_stride(shape, max_voxels=MAX_SAMPLED_VOXELS, min_stride=MIN_STRIDE):
    """Smallest integer stride (>= ``min_stride``) keeping the sample under ``max_voxels``."""
    total = float(np.prod([max(1, int(n)) for n in shape]))
    stride = int(math.ceil((total / float(max_voxels)) ** (1.0 / 3.0))) if total > max_voxels else 1
    return max(int(min_stride), stride)


def _fill_voxel_mask(sampled, below_threshold):
    """Constant fill: below-threshold voxels whose 3x3x3 neighbourhood is one value.

    Plus the boundary layer of that fill: below-threshold voxels that touch
    it and hold one of its values (``FILL_VALUE_FRACTION`` or more of the fill),
    whose neighbourhood mixes fill and data (module docstring, step 3).
    """
    local_max = ndimage.maximum_filter(sampled, size=3, mode='nearest')
    local_min = ndimage.minimum_filter(sampled, size=3, mode='nearest')
    fill = below_threshold & (local_max == local_min)
    del local_max, local_min
    if not np.any(fill):
        return fill
    values, counts = np.unique(sampled[fill], return_counts=True)
    fill_values = values[counts >= FILL_VALUE_FRACTION * float(counts.sum())]
    touching = ndimage.binary_dilation(fill, structure=np.ones((3, 3, 3), dtype=bool))
    fill |= below_threshold & touching & np.isin(sampled, fill_values)
    return fill


def _freedman_diaconis_edges(values):
    """Histogram edges with the Freedman-Diaconis width, clamped to a sane bin count."""
    lo = float(np.min(values))
    hi = float(np.max(values))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.array([lo - 0.5, hi + 0.5], dtype=np.float64)
    q75, q25 = np.percentile(values, [75.0, 25.0])
    iqr = float(q75 - q25)
    width = 2.0 * iqr / (float(values.size) ** (1.0 / 3.0)) if iqr > 0 else 0.0
    span = hi - lo
    n_bins = int(math.ceil(span / width)) if width > 0 else MIN_BINS
    n_bins = int(np.clip(n_bins, MIN_BINS, MAX_BINS))
    return np.linspace(lo, hi, n_bins + 1, dtype=np.float64)


def _parabolic_vertex(hist, k, edges):
    """Bin ``k`` centre refined by a three-point parabola, bounded to half a bin.

    The fit uses counts c-, c0, c+ of bins k-1, k, k+1; the vertex offset
    ``0.5 * (c- - c+) / (c- - 2 c0 + c+)`` is clipped to half a bin so the
    refinement never leaves bin ``k``.
    """
    width = float(edges[1] - edges[0])
    centre = float(edges[k]) + 0.5 * width
    if 0 < k < hist.size - 1:
        c_minus, c0, c_plus = float(hist[k - 1]), float(hist[k]), float(hist[k + 1])
        denom = c_minus - 2.0 * c0 + c_plus
        if denom < 0:
            centre += float(np.clip(0.5 * (c_minus - c_plus) / denom, -0.5, 0.5)) * width
    return centre


def histogram_peak(values):
    """Location of the histogram peak (fullest bin), refined by a parabolic fit."""
    edges = _freedman_diaconis_edges(values)
    hist, edges = np.histogram(values, bins=edges)
    k = int(np.argmax(hist))
    return _parabolic_vertex(hist, k, edges), float(edges[1] - edges[0]), int(hist.size)


def _weighted_quantiles(values, weights, quantiles):
    """Quantiles of a weighted sample (inverse of the weighted empirical CDF)."""
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    positions = np.asarray(quantiles, dtype=np.float64) * cumulative[-1]
    index = np.clip(np.searchsorted(cumulative, positions), 0, values.size - 1)
    return values[order][index]


def silverman_bandwidth(values, weights, n_effective):
    """Silverman's rule-of-thumb kernel bandwidth of a weighted sample.

    ``h = 0.9 * min(sd, IQR / 1.34) * n_eff ** (-1/5)``. The smaller of the
    standard deviation and the scaled interquartile range follows the
    dominant mode when the sample is a mixture, so the bandwidth matches the
    width of the modes rather than the distance between them.
    """
    mean = float(np.average(values, weights=weights))
    sd = float(np.sqrt(np.average((values - mean) ** 2, weights=weights)))
    q25, q75 = _weighted_quantiles(values, weights, (0.25, 0.75))
    spread = min(sd, float(q75 - q25) / 1.34) if q75 > q25 else sd
    return 0.9 * spread * float(n_effective) ** (-0.2)


def brightest_mode(values, weights, n_effective):
    """Brightest significant mode of a weighted histogram (Surrounding tissue).

    Bins follow Freedman-Diaconis on the unweighted values. The weighted
    counts are smoothed with a Gaussian of Silverman's bandwidth (at least
    ``MODE_SMOOTHING_BINS`` bins), i.e. the histogram becomes a kernel
    density estimate. A fixed one-bin smoothing is not enough: when a narrow
    air peak sets the Freedman-Diaconis width the bins are far finer than a
    broad tissue mode, and counting noise splits that mode into many local
    maxima whose brightest sits on its upper flank. Local maxima whose
    prominence is at least ``MODE_PROMINENCE_FRACTION`` of the tallest are
    candidate modes; the one at the highest intensity is returned, refined by
    a parabolic fit on the smoothed counts.

    Returns ``(peak, bin_width, n_bins, smoothing, modes)``; ``smoothing`` is
    the kernel sigma in intensity units and ``modes`` lists every candidate
    as ``(intensity, height relative to the tallest)``, darkest first.
    """
    edges = _freedman_diaconis_edges(values)
    hist, edges = np.histogram(values, bins=edges, weights=weights)
    bin_width = float(edges[1] - edges[0])
    bandwidth = silverman_bandwidth(values, weights, n_effective)
    smoothing_bins = max(float(MODE_SMOOTHING_BINS), bandwidth / bin_width if bin_width > 0 else 0.0)
    smooth = ndimage.gaussian_filter1d(hist.astype(np.float64), smoothing_bins, mode='constant')
    tallest = float(smooth.max())
    # Zero padding on both ends lets a mode in the first or last bin count.
    padded = np.concatenate(([0.0], smooth, [0.0]))
    peaks, _ = signal.find_peaks(padded, prominence=MODE_PROMINENCE_FRACTION * tallest)
    peaks = peaks - 1
    if peaks.size == 0:
        peaks = np.array([int(np.argmax(smooth))])
    centres = 0.5 * (edges[:-1] + edges[1:])
    modes = [(float(centres[k]), float(smooth[k] / tallest)) for k in peaks]
    k = int(peaks[-1])
    peak = _parabolic_vertex(smooth, k, edges)
    return peak, bin_width, int(hist.size), smoothing_bins * bin_width, modes


def estimate_background_peak(data, threshold, region=DEFAULT_REGION):
    """Estimate the background peak of one volume.

    Parameters
    ----------
    data : ndarray (3D)
        Scan intensities in their stored dtype.
    threshold : float
        Confirmed segmentation threshold in the same stored units.
    region : str
        ``'outside'`` or ``'surrounding_tissue'`` (see module docstring).

    Returns
    -------
    (value, info) : (int or None, dict)
        ``value`` is the rounded peak intensity, or ``None`` when too few
        eligible voxels exist (the caller then falls back). ``info`` holds
        the provenance stored in the scan metadata.
    """
    region = normalize_region(region)
    thr = float(threshold)
    stride = choose_sampling_stride(data.shape)
    sampled = np.ascontiguousarray(data[::stride, ::stride, ::stride])

    sigma = float(BLUR_SIGMA)
    guard = float(GUARD_SIGMAS * sigma)
    info = {
        'method': METHOD_NAME if region == REGION_OUTSIDE else METHOD_NAME_SURROUNDING,
        'region': region,
        'sampling_stride': int(stride),
        'blur_sigma_sampled_voxels': sigma,
        'edge_guard_sampled_voxels': guard,
        'threshold': thr,
    }

    # 5. Blur first: both the specimen mask and the peak use it.
    blurred = ndimage.gaussian_filter(sampled.astype(np.float32), sigma=sigma, mode='nearest')

    # 2. Specimen mask: the confirmed threshold on the blurred samples, so
    # noise specks of tissue just above a bone threshold do not count as
    # specimen and hide the tissue behind the edge guard (module docstring).
    foreground = blurred >= thr
    below = ~foreground
    if not np.any(foreground) or not np.any(below):
        info['fallback_reason'] = 'no foreground or no background voxels at the threshold'
        return None, info

    # 3. Constant fill from resampling / reorientation (and its boundary
    # layer) is not a measurement.
    fill = _fill_voxel_mask(sampled, below)
    del sampled

    # 4. Exterior: below-threshold space not enclosed by the specimen.
    exterior = ~ndimage.binary_fill_holes(foreground)

    # 6. Distances (in sampled voxels) to the specimen and to fill voxels.
    dist_fg = ndimage.distance_transform_edt(~foreground).astype(np.float32)
    eligible = below & ~fill & (dist_fg >= guard)
    del below, foreground
    if np.any(fill):
        dist_fill = ndimage.distance_transform_edt(~fill).astype(np.float32)
        eligible &= dist_fill >= guard
        del dist_fill
    del fill

    n_eligible = int(np.count_nonzero(eligible))
    info['eligible_voxels'] = n_eligible
    if n_eligible < MIN_SAMPLES:
        info['fallback_reason'] = (
            f'only {n_eligible} background voxels beyond the edge guard '
            f'(need {MIN_SAMPLES})'
        )
        return None, info

    # 7. Median exterior distance D* (with no eligible exterior, i.e. the
    # specimen encloses everything, all eligible voxels define it).
    distances = dist_fg[eligible]
    on_exterior = exterior[eligible]
    values = blurred[eligible].astype(np.float64)
    del dist_fg, exterior, blurred, eligible
    reference = distances[on_exterior] if np.any(on_exterior) else distances
    cutoff = float(np.percentile(reference, SPLIT_DISTANCE_PERCENTILE))
    info['split_distance_sampled_voxels'] = cutoff

    if region == REGION_OUTSIDE:
        # 7-8. Surrounding air: far exterior, most common value.
        values = values[on_exterior & (distances >= cutoff)]
        if values.size < MIN_SAMPLES:
            info['fallback_reason'] = f'only {values.size} voxels in the {region} region (need {MIN_SAMPLES})'
            return None, info
        peak, bin_width, n_bins = histogram_peak(values)
        info['samples'] = int(values.size)
    else:
        # 7-8. Surrounding tissue: every eligible voxel, weighted by closeness
        # to the specimen; brightest significant mode (module docstring).
        length = float(CLOSENESS_GUARDS * guard)
        weights = np.exp(-(distances.astype(np.float64) - guard) / length)
        # Kish effective sample size of the weighted sample.
        n_effective = float(weights.sum() ** 2 / np.sum(weights ** 2))
        info.update({
            'closeness_length_sampled_voxels': length,
            'samples': int(values.size),
            'effective_samples': round(n_effective, 1),
        })
        if n_effective < MIN_SAMPLES:
            info['fallback_reason'] = (
                f'only {n_effective:.0f} effective voxels around the specimen (need {MIN_SAMPLES})'
            )
            return None, info
        peak, bin_width, n_bins, smoothing, modes = brightest_mode(values, weights, n_effective)
        info.update({
            'mode_smoothing_sigma': round(smoothing, 2),
            'mode_prominence_fraction': MODE_PROMINENCE_FRACTION,
            'candidate_modes': [[round(m, 1), round(h, 3)] for m, h in modes],
            'threshold_margin': round(thr - peak, 1),
        })

    value = int(round(peak))
    info.update({
        'histogram_bin_width': float(bin_width),
        'histogram_bins': int(n_bins),
        'peak': float(peak),
        'value': value,
    })
    return value, info
