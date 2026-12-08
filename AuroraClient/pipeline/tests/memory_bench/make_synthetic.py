"""Synthetic scans for the memory bench (resource_bench_20261208).

A bright irregular object (a union of random Gaussian blobs, level-set thresholded, with a
brighter shell like bone over soft tissue) on a noisy background. One template per size,
mapped to uint8 / int16 / uint16 / float32 value ranges, and written as:
  inputs/nifti/<name>.nii.gz          (NIfTI (.nii.gz), 0.02 mm isotropic)
  inputs/tiff_folder/<name>/zNNNN.tif (TIFF Folder, one uncompressed slice per file)
  inputs/multipage/<name>.tif         (Multi-page TIFF, BigTIFF, uncompressed)
Usage: python make_synthetic.py SIZE_LABEL [SIZE_LABEL ...]   (30M, 120M, 300M)
"""
import os
import sys
import time

import numpy as np
import nibabel as nib
import tifffile

# Folder for inputs, runs and results (tens of GB at full size); never inside the code.
BENCH = os.path.expanduser(os.environ.get("AURORA_MEMORY_BENCH_DIR", "~/Documents/aurora_memory_bench"))
SHAPES = {
    "30M": (300, 320, 312),    # 29.95 M voxels
    "120M": (480, 500, 500),   # 120.0 M
    "300M": (650, 680, 680),   # 300.56 M
}
# (background mean, object mean, shell mean, noise sigma) per dtype
RANGES = {
    "uint8": (30, 150, 220, 8),
    "int16": (-900, 900, 2400, 60),
    "uint16": (8000, 24000, 42000, 600),
    "float32": (0.05, 0.45, 0.95, 0.02),
}


def template(shape, seed=7):
    """float32 in [0, ~1]: 0 background, ~0.5 soft object, ~1 shell; plus unit noise array."""
    rng = np.random.default_rng(seed)
    n_blobs = 14
    centers = rng.uniform(0.3, 0.7, size=(n_blobs, 3)).astype(np.float32)
    radii = rng.uniform(0.06, 0.16, size=n_blobs).astype(np.float32)
    weights = rng.uniform(0.7, 1.3, size=n_blobs).astype(np.float32)
    out = np.empty(shape, dtype=np.float32)
    ys = (np.arange(shape[1], dtype=np.float32) / shape[1])[:, None]
    xs = (np.arange(shape[2], dtype=np.float32) / shape[2])[None, :]
    for z in range(shape[0]):
        zf = np.float32(z / shape[0])
        f = np.zeros((shape[1], shape[2]), dtype=np.float32)
        for c, r, w in zip(centers, radii, weights):
            d2 = (zf - c[0]) ** 2 + (ys - c[1]) ** 2 + (xs - c[2]) ** 2
            f += w * np.exp(-d2 / (2 * r * r))
        # low-frequency wobble makes the surface irregular
        f += 0.08 * np.sin(23 * ys + 5 * zf) * np.cos(17 * xs - 3 * zf)
        inside = f > 0.5
        shell = inside & (f < 0.62)
        sl = np.zeros_like(f)
        sl[inside] = 0.5
        sl[shell] = 1.0
        out[z] = sl
    noise = rng.standard_normal(shape, dtype=np.float32)
    return out, noise


def to_dtype(tpl, noise, dtype):
    bg, obj, shell, sigma = RANGES[dtype]
    # tpl 0 -> bg, 0.5 -> obj, 1 -> shell (piecewise linear)
    v = np.where(tpl <= 0.5, bg + (obj - bg) * (tpl / 0.5), obj + (shell - obj) * ((tpl - 0.5) / 0.5))
    v = v.astype(np.float32) + np.float32(sigma) * noise
    if dtype == "float32":
        return v.astype(np.float32)
    info = np.iinfo(dtype)
    return np.clip(np.rint(v), info.min, info.max).astype(dtype)


def main():
    import sys as _s
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
    from pipeline.parallelGzip import write_nifti_gz   # read-only use of Aurora's writer
    for label in sys.argv[1:]:
        shape = SHAPES[label]
        t0 = time.time()
        tpl, noise = template(shape)
        print(f"{label}: template {shape} in {time.time() - t0:.0f}s", flush=True)
        for dtype in RANGES:
            name = f"syn_{label}_{dtype}"
            arr = to_dtype(tpl, noise, dtype)
            nii_dir = os.path.join(BENCH, "inputs", "nifti")
            os.makedirs(nii_dir, exist_ok=True)
            img = nib.Nifti1Image(arr, np.diag([0.02, 0.02, 0.02, 1.0]))
            img.header.set_xyzt_units("mm")
            write_nifti_gz(img, os.path.join(nii_dir, f"{name}.nii.gz"))
            folder = os.path.join(BENCH, "inputs", "tiff_folder", name)
            os.makedirs(folder, exist_ok=True)
            for z in range(shape[0]):
                tifffile.imwrite(os.path.join(folder, f"z{z:04d}.tif"), arr[z])
            mp_dir = os.path.join(BENCH, "inputs", "multipage")
            os.makedirs(mp_dir, exist_ok=True)
            tifffile.imwrite(os.path.join(mp_dir, f"{name}.tif"), arr, bigtiff=True)
            print(f"  {name} written ({time.time() - t0:.0f}s)", flush=True)
            if label == "30M" and dtype == "uint16":
                # Anisotropic voxels: one thick axis (registration path) and three
                # different spacings (physical-space resampling).
                for tag, zooms in (("aniso_reg", (0.02, 0.02, 0.04)), ("aniso_res", (0.02, 0.025, 0.03))):
                    aniso = nib.Nifti1Image(arr, np.diag(list(zooms) + [1.0]))
                    aniso.header.set_xyzt_units("mm")
                    write_nifti_gz(aniso, os.path.join(nii_dir, f"syn_30M_uint16_{tag}.nii.gz"))
            del arr, img
        del tpl, noise


if __name__ == "__main__":
    main()
