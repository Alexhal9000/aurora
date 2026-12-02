"""Average-pool an extracted volume by a discrete scaling factor.

Factor 1 leaves the array and voxel size unchanged. Factors 2, 3, and 4
mean-pool with the same edge-pad used by the lossy writer, then multiply
voxel size by that factor. Integer volumes are rounded back to their dtype.

The mean pool itself is parallelVolumeOps.block_mean_padded: the same float64 array as
np.pad(mode='edge') + skimage block_reduce(np.mean) (bit-identical for the integer
volumes extraction produces, in threaded slabs without the padded copy; other dtypes
run exactly those two calls).
"""


import numpy as np
from .parallelVolumeOps import block_mean_padded


VALID_SCALING_FACTORS = (1, 2, 3, 4)


def normalize_scaling_factor(value):
    """Return 1, 2, 3, or 4. Anything else becomes 1."""
    try:
        factor = int(value)
    except (TypeError, ValueError):
        return 1
    if factor not in VALID_SCALING_FACTORS:
        return 1
    return factor


def average_pool_volume(image_data, factor):
    """Mean-pool a 3D volume. Factor 1 returns the same array."""
    factor = normalize_scaling_factor(factor)
    image_data = np.asarray(image_data)
    if factor <= 1 or image_data.ndim != 3 or any(size == 0 for size in image_data.shape):
        return image_data

    # Was: np.pad(image_data, to ceil(size/factor)*factor, mode='edge') followed by
    # block_reduce(padded, (factor,)*3, np.mean); block_mean_padded returns the same array.
    pooled = block_mean_padded(image_data, factor)

    if np.issubdtype(image_data.dtype, np.integer):
        info = np.iinfo(image_data.dtype)
        pooled = np.clip(np.rint(pooled), info.min, info.max).astype(image_data.dtype)
    return pooled


def apply_extract_scaling(image_data, voxel_size, factor):
    """Pool the volume and scale its voxel size.

    Returns (pooled_volume, scaled_voxel_size, applied_factor).
    """
    factor = normalize_scaling_factor(factor)
    pooled = average_pool_volume(image_data, factor)
    try:
        spacing = float(voxel_size)
    except (TypeError, ValueError):
        spacing = 1.0
    return pooled, spacing * factor, factor
