"""Multi-threaded .nii.gz writer with the same voxels and header as ``nibabel.save``.

Why: writing the full-resolution ``<scan>.nii.gz`` is the slowest step of extraction.
nibabel compresses through Python's ``gzip`` module on one core (level 1, its default);
on a 0.35 GB C57 skull (925 x 437 x 428 uint16) that took 8-13 s of a ~22 s
extraction. Here the same uncompressed NIfTI byte stream is deflated in blocks on
several cores, the way ``pigz`` does it:

  * nibabel itself serialises the image (``Nifti1Image.to_file_map``) into a writer
    object, so header, extensions, offset padding and voxel bytes are exactly what
    ``nibabel.save`` would have written. Only the compression differs.
  * The stream is cut into 4 MiB blocks. Each block is raw-deflated on a thread
    (``zlib`` releases the GIL), primed with the last 32 KiB of the block before it as
    a preset dictionary, and ended with a sync flush; the last block ends the deflate
    stream. The blocks are concatenated in order behind one gzip header and closed
    with the CRC-32 and length of the whole uncompressed stream. The result is one
    ordinary gzip member that every reader (nibabel, ITK/ANTs, FSL, MINC tools, the
    ``gzip`` command) decompresses to the same bytes as nibabel's file.
  * The compressed bytes are not identical to nibabel's (different block boundaries),
    and the file is typically within ~0.1 % of nibabel's size at the same level.

Byte order of the voxels: NIfTI stores them in Fortran order. nibabel serialises a C-ordered
array (what the loaders and the extraction steps produce) in many small strided copies
while holding the GIL (1.8 s on the C57 skull, which also starves the compression
threads); a Fortran-ordered array goes out in one piece. So a C-ordered volume is first
copied to Fortran order in threaded slabs along the last axis (0.15 s). The values, and
so the bytes nibabel writes, are the same.

Memory: that Fortran copy (one more copy of the volume while it is written), plus at most
about 2 x threads blocks in flight (~8 MiB each with output).

Threads: one per logical core (capped at 16, and by the number of blocks), or the
``threads`` argument (extraction gives each of the scans it runs side by side its share
of the cores). AURORA_VOLUME_THREADS=N forces N; 1, or AURORA_FAST_VOLUME_OPS=0, writes
with ``nibabel.save`` exactly as before. Small images (under two blocks) also do.
"""

from __future__ import annotations

import collections
import io
import os
import struct
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# Uncompressed bytes per deflate block, and the preset dictionary carried between them.
_BLOCK_BYTES = 4 * 1024 * 1024
_DICT_BYTES = 32 * 1024
_MAX_THREADS = 16


def _fast_ops_enabled():
    return os.environ.get("AURORA_FAST_VOLUME_OPS", "1").strip() != "0"


def plan_gzip_threads(n_bytes, threads=None):
    """Threads for compressing n_bytes: AURORA_VOLUME_THREADS, else `threads`, else one per core."""
    forced = os.environ.get("AURORA_VOLUME_THREADS", "").strip()
    if forced:
        try:
            threads = max(1, int(forced))
        except ValueError:
            threads = 1
    elif threads is None:
        threads = min(_MAX_THREADS, os.cpu_count() or 1)
    n_blocks = max(1, -(-int(n_bytes) // _BLOCK_BYTES))
    return max(1, min(int(threads), n_blocks))


def _deflate_block(block, zdict, level, last):
    """Raw deflate of one block; sync-flushed (byte aligned, stream open) unless last."""
    if zdict:
        comp = zlib.compressobj(level, zlib.DEFLATED, -zlib.MAX_WBITS, 8, zlib.Z_DEFAULT_STRATEGY, zdict)
    else:
        comp = zlib.compressobj(level, zlib.DEFLATED, -zlib.MAX_WBITS, 8, zlib.Z_DEFAULT_STRATEGY)
    return comp.compress(block) + comp.flush(zlib.Z_FINISH if last else zlib.Z_SYNC_FLUSH)


class ParallelGzipWriter(io.RawIOBase):
    """Write-only file object: bytes written to it land in `fileobj` as one gzip member.

    Implements what nibabel's writers use (write, tell, seek to the current position,
    flush, close). Call close() to finish the stream; it does not close `fileobj`.
    """

    def __init__(self, fileobj, compresslevel=1, threads=None):
        super().__init__()
        self._out = fileobj
        self._level = int(compresslevel)
        self._threads = max(1, int(threads or 1))
        self._pool = ThreadPoolExecutor(max_workers=self._threads)
        self._pending = collections.deque()  # futures, in stream order
        self._buffer = bytearray()
        self._dict = b''
        self._crc = 0
        self._size = 0
        self._finished = False
        # gzip header: magic, deflate, no flags, mtime, XFL 4 (fastest) / 0, OS unknown.
        xfl = 4 if self._level == 1 else (2 if self._level == 9 else 0)
        self._out.write(b'\x1f\x8b\x08\x00' + struct.pack('<I', int(time.time()) & 0xFFFFFFFF)
                        + bytes([xfl, 255]))

    # -- file-object API used by nibabel ---------------------------------------------
    def writable(self):
        return True

    def seekable(self):
        return False

    def readable(self):
        return False

    def tell(self):
        return self._size

    def seek(self, offset, whence=0):
        # nibabel's seek_tell falls back to tell() (and padding with zeros) on OSError.
        if whence == 0 and offset == self._size:
            return self._size
        raise OSError("ParallelGzipWriter cannot seek")

    def flush(self):
        pass

    def write(self, data):
        if self._finished:
            raise ValueError("write to closed ParallelGzipWriter")
        view = memoryview(data).cast('B')
        n = view.nbytes
        if n == 0:
            return 0
        self._crc = zlib.crc32(view, self._crc)
        self._size += n
        self._buffer += view
        while len(self._buffer) >= _BLOCK_BYTES:
            block = bytes(self._buffer[:_BLOCK_BYTES])
            del self._buffer[:_BLOCK_BYTES]
            self._submit(block, last=False)
        return n

    def close(self):
        if self._finished:
            super().close()
            return
        try:
            # The remainder (possibly empty) ends the deflate stream.
            self._submit(bytes(self._buffer), last=True)
            self._buffer = bytearray()
            while self._pending:
                self._out.write(self._pending.popleft().result())
            self._out.write(struct.pack('<II', self._crc & 0xFFFFFFFF, self._size & 0xFFFFFFFF))
        finally:
            self._finished = True
            self._pool.shutdown(wait=True)
            super().close()

    def abort(self):
        """Stop without finishing the stream (the caller discards the file)."""
        self._finished = True
        for fut in self._pending:
            fut.cancel()
        self._pending.clear()
        self._pool.shutdown(wait=True)
        super().close()

    # -- internals ---------------------------------------------------------------------
    def _submit(self, block, last):
        zdict = self._dict
        self._dict = block[-_DICT_BYTES:] if len(block) >= _DICT_BYTES else (self._dict + block)[-_DICT_BYTES:]
        self._pending.append(self._pool.submit(_deflate_block, block, zdict, self._level, last))
        # Keep at most ~2 blocks per thread in flight (bounded memory), writing in order.
        while len(self._pending) > 2 * self._threads:
            self._out.write(self._pending.popleft().result())


def nifti_gz_bytes_estimate(img):
    """Uncompressed size of the image's voxel data (enough to choose a thread count)."""
    try:
        shape = img.shape
        itemsize = img.get_data_dtype().itemsize
        n = 1
        for s in shape:
            n *= int(s)
        return n * int(itemsize)
    except Exception:
        return 0


def fortran_order_copy(array, threads):
    """Same values as np.asfortranarray(array), copied in threaded slabs along the last axis."""
    out = np.empty(array.shape, dtype=array.dtype, order='F')
    n_last = array.shape[-1]
    n_slabs = max(1, min(n_last, 4 * int(threads)))
    edges = [round(i * n_last / n_slabs) for i in range(n_slabs + 1)]

    def _copy(i):
        out[..., edges[i]:edges[i + 1]] = array[..., edges[i]:edges[i + 1]]

    if threads <= 1 or n_slabs <= 1:
        out[...] = array
    else:
        with ThreadPoolExecutor(max_workers=int(threads)) as pool:
            list(pool.map(_copy, range(n_slabs)))
    return out


def _with_fortran_voxels(img, threads):
    """img itself, or the same image over a Fortran-ordered copy of its in-memory array."""
    data = img.dataobj
    if not isinstance(data, np.ndarray) or data.ndim < 2 or data.flags['F_CONTIGUOUS']:
        return img
    return img.__class__(fortran_order_copy(data, threads), img.affine, header=img.header,
                         extra=img.extra)


def write_nifti_gz(img, path, threads=None):
    """Write NIfTI image `img` to `path` (.nii.gz) with parallel compression.

    Not atomic by itself; use atomic_nib_save_parallel for subject files.
    Falls back to ``nibabel.save`` when the fast path is off or would use one thread.
    """
    import nibabel as nib
    from nibabel.fileholders import FileHolder
    from nibabel.openers import Opener

    n_threads = plan_gzip_threads(nifti_gz_bytes_estimate(img), threads)
    if (not _fast_ops_enabled() or n_threads <= 1
            or not str(path).endswith('.gz')
            or not isinstance(img, (nib.Nifti1Image, nib.Nifti2Image))):
        nib.save(img, path)
        return
    level = int(getattr(Opener, 'default_compresslevel', 1))
    img = _with_fortran_voxels(img, n_threads)
    with open(path, 'wb') as handle:
        writer = ParallelGzipWriter(handle, compresslevel=level, threads=n_threads)
        try:
            # Same serialisation as nib.save -> img.to_filename -> img.to_file_map, but
            # into our writer instead of a gzip.GzipFile.
            img.to_file_map({'image': FileHolder(filename=str(path), fileobj=writer)})
        except BaseException:
            writer.abort()
            raise
        writer.close()
        handle.flush()


def atomic_nib_save_parallel(img, path, threads=None):
    """crashSafety.atomic_nib_save with the parallel gzip writer (same voxels and header)."""
    from .crashSafety import atomic_output
    with atomic_output(path) as tmp:
        write_nifti_gz(img, tmp, threads=threads)
    return path
