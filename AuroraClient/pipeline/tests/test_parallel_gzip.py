"""The parallel .nii.gz writer must store exactly what nibabel.save stores.

``parallelGzip.write_nifti_gz`` / ``atomic_nib_save_parallel`` are compared with
``nibabel.save`` on the same image: the decompressed files (header, extensions, offset
padding and voxel bytes) must be byte-identical, and nibabel must read back the same
voxels, dtype and affine. Inputs: uint8, uint16, int16, int32, float32, float64 and a
4-D volume; C order, Fortran order and strided/reversed views (the Fortran copy);
sizes below one block, exactly one and two blocks, and a few blocks plus a remainder
(blocks shrunk to 64 KiB so the multi-block stream is what gets tested); one thread
and several. The file must also be a single valid gzip member (Python's gzip module and
zlib with a gzip header both decompress it fully). AURORA_FAST_VOLUME_OPS=0 and
AURORA_VOLUME_THREADS=1 must write with nibabel.save itself.

Only numpy and nibabel are needed (no Django).
Run from AuroraClient:  python manage.py test pipeline.tests.test_parallel_gzip
"""

import gzip
import os
import shutil
import tempfile
import unittest
import zlib
from unittest import mock

import nibabel as nib
import numpy as np

from pipeline import parallelGzip as pgz


def _image(array):
    return nib.Nifti1Image(array, np.diag([0.035, 0.04, 0.05, 1.0]))


class ParallelGzipTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='aurora_pgz_')
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.rng = np.random.default_rng(20261126)
        patcher = mock.patch.object(pgz, '_BLOCK_BYTES', 64 * 1024)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _paths(self, name):
        return os.path.join(self.tmp, name + '_ref.nii.gz'), os.path.join(self.tmp, name + '_new.nii.gz')

    def _check(self, array, name, threads):
        ref, new = self._paths(name)
        nib.save(_image(array), ref)
        pgz.atomic_nib_save_parallel(_image(array), new, threads=threads)
        with open(ref, 'rb') as fh:
            ref_bytes = gzip.decompress(fh.read())
        with open(new, 'rb') as fh:
            raw = fh.read()
        self.assertEqual(ref_bytes, gzip.decompress(raw), (name, threads))
        # One gzip member, read to its end by zlib itself.
        d = zlib.decompressobj(16 + zlib.MAX_WBITS)
        self.assertEqual(d.decompress(raw), ref_bytes)
        self.assertTrue(d.eof)
        self.assertEqual(d.unused_data, b'')
        back = nib.load(new)
        self.assertEqual(back.get_data_dtype(), nib.load(ref).get_data_dtype())
        self.assertTrue(np.array_equal(np.asanyarray(back.dataobj), np.asanyarray(nib.load(ref).dataobj)))
        self.assertTrue(np.array_equal(back.affine, nib.load(ref).affine))

    def test_dtypes_orders_and_sizes_identical(self):
        block = 64 * 1024
        for dtype in (np.uint8, np.uint16, np.int16, np.int32, np.float32, np.float64):
            itemsize = np.dtype(dtype).itemsize
            for n_bytes in (1000, block - 352, 2 * block - 352, 5 * block + 777):
                n = max(8, n_bytes // itemsize)
                shape = (n // 64 + 1, 8, 8)
                if np.issubdtype(dtype, np.integer):
                    info = np.iinfo(dtype)
                    array = self.rng.integers(info.min, info.max, size=shape, endpoint=True, dtype=dtype)
                else:
                    array = (self.rng.random(shape) * 1000 - 300).astype(dtype)
                for variant_name, variant in (('C', array), ('F', np.asfortranarray(array)),
                                              ('view', array[::2, :, ::-1])):
                    for threads in (1, 3):
                        self._check(variant, f"{np.dtype(dtype).name}_{n_bytes}_{variant_name}", threads)

    def test_four_d_and_smooth_volume_identical(self):
        grid = np.indices((40, 37, 33)).sum(axis=0).astype(np.uint16) * 300
        self._check(grid, 'smooth', 4)
        self._check(np.stack([grid, grid // 2], axis=-1), 'four_d', 4)

    def test_switches_use_nibabel_save(self):
        array = self.rng.integers(0, 65535, size=(60, 40, 40), dtype=np.uint16)
        for env in ({'AURORA_FAST_VOLUME_OPS': '0'}, {'AURORA_VOLUME_THREADS': '1'}):
            with mock.patch.dict(os.environ, env), \
                    mock.patch.object(nib, 'save', wraps=nib.save) as spy:
                pgz.atomic_nib_save_parallel(_image(array), os.path.join(self.tmp, 'switch.nii.gz'), threads=4)
                self.assertEqual(spy.call_count, 1, env)


if __name__ == '__main__':
    unittest.main()
