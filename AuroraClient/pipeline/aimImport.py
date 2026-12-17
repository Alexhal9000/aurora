"""
SCANCO ``.aim`` volumes of every voxel type ("SCANCO vivaCT" scans).

Why this module exists
----------------------
Aurora reads AIM files with ``aim2numpy`` (pinned 0.3.1). That package always decodes
the voxels as signed 16-bit and, for the voxel type, reads the first field of the image
struct, which is the struct *version*, not the type. Grey-value AIMs (D1Tshort) are the
common case and come out right, but any other type (segmented ``_seg`` AIMs written by
IPL as signed char, compressed binary AIMs, float AIMs...) fails with numpy's
"buffer size must be a multiple of element size", or would be misread if the byte count
happened to be even. Found 2026-12-09 from a lab report (segmented tibia AIMs).

What is done here
-----------------
* The voxel type is read from the right field of the image struct, laid out as in ITK's
  ``itkAIMHeaderIO.cxx`` (ITK Modules/IO/IOScanco, the reference reader):
    - AIM v020 (32-bit, 140-byte struct): version, proc_log, data, id, reference, *type*,
      then position, dimension, offset... -> type at bytes 20-24.
    - AIM v030 (``AIMDATA_V030`` / ``Version030``, 64-bit, 224-byte struct): version, id,
      reference, *type* -> type at bytes 12-16.
  All ints are little-endian.
* D1Tshort (0x00020002) is handed to ``aim2numpy.extract`` unchanged, so grey-value scans
  are read byte for byte as before this module existed.
* Every other type is decoded here, following ``ScancoImageIO::Read`` in
  ``itkScancoImageIO.cxx`` (same type codes, same three compressions), vectorised with
  numpy so a 1e9-voxel segmentation decodes in seconds. The data block holds
  x fastest, then y, then z; the array is returned as (z, y, x), the same layout
  ``aim2numpy.extract`` returns.
* Nothing is guessed: an unknown or vector type, or a data block shorter than the
  dimensions need, raises ``AimImportError`` with the reason.
* Values are returned as stored (no rescale to HU/density), as for D1Tshort.

Voxel sizes, dimensions and the processing log still come from
``aim2numpy.get_header_info`` (unchanged), so spacing provenance is the same for every
type.
"""

from __future__ import annotations

import struct

import numpy as np

import aim2numpy
from aim2numpy.extract import AimFile


class AimImportError(ValueError):
    """An AIM file Aurora cannot read faithfully (reason in the message)."""


# Type code -> (name, numpy dtype of the decoded voxels, compression or None).
# Codes and compressions as in ITK ScancoImageIO::ParseAIMComponentType. "CHAR" types
# are signed in ITK (IPL writes segmentations as signed char, e.g. 0 and 127), so they
# come back as int8; extraction then standardises int8 like any other signed 8-bit scan.
AIM_TYPES = {
    0x00010001: ('D1Tchar', np.int8, None),
    0x00160001: ('D1TcharCmp (unsigned char)', np.uint8, None),
    0x000d0001: ('D1Tbit8 (unsigned char)', np.uint8, None),
    0x00020002: ('D1Tshort', np.int16, None),
    0x00170002: ('D1Tushort', np.uint16, None),
    0x00030004: ('D1Tint', np.int32, None),
    0x001a0004: ('D1Tfloat', np.float32, None),
    0x00150001: ('D1TbinCmp (run-length bits)', np.int8, 0x00b2),
    0x00080002: ('D1TcharCmp (run-length char)', np.int8, 0x00c2),
    0x00060001: ('D3Tbit8 (packed bits)', np.int8, 0x00b1),
}
# Vector (3-component) types ITK knows; not a single-channel volume, refused here.
AIM_VECTOR_TYPES = {0x00120003: 'D3Tchar3 (unsigned char x3)', 0x00060003: 'D3Tchar3 (char x3)'}

D1T_SHORT = 0x00020002


def _open_aim(path):
    """AimFile with the block list read (pre-header sizes: block 0 = image struct,
    block 1 = processing log, block 2 = voxel data)."""
    aim = AimFile(path)
    with open(path, 'rb') as f:
        aim.read_block_list(f)
    if len(aim.block_list) < 3:
        raise AimImportError(f"{path}: AIM pre-header lists {len(aim.block_list)} blocks, needs 3")
    return aim


def _is_v030(aim):
    # v030 files start with a version string and use 8-byte ints; their pre-header
    # offset is 16 + pre-header length (see AimFile.read_block_list).
    with open(aim.filename, 'rb') as f:
        head = f.read(16)
    return head.startswith(b'AIMDATA_V030') or head.startswith(b'Version030')


def read_aim_type_code(path):
    """The voxel type code stored in the AIM image struct (e.g. 0x00020002 = short)."""
    aim = _open_aim(path)
    block = aim.block_list[0]
    with open(path, 'rb') as f:
        f.seek(block['offset'])
        header = f.read(block['size'])
    at = 12 if _is_v030(aim) else 20
    if len(header) < at + 4:
        raise AimImportError(f"{path}: AIM image struct is {len(header)} bytes, too short for the type field")
    return struct.unpack('<i', header[at:at + 4])[0]


def aim_type_name(code):
    if code in AIM_TYPES:
        return AIM_TYPES[code][0]
    if code in AIM_VECTOR_TYPES:
        return AIM_VECTOR_TYPES[code]
    return f'unknown (0x{code & 0xffffffff:08x})'


def aim_voxel_itemsize(path):
    """Bytes per decoded voxel (1, 2 or 4), for memory planning; 2 when unreadable."""
    try:
        entry = AIM_TYPES.get(read_aim_type_code(path))
    except Exception:
        return 2
    return np.dtype(entry[1]).itemsize if entry else 2


def _decode_run_length_bits(data, n_out):
    """0x00b2: two voxel values, then one run length per byte, alternating value;
    a length of 255 means 254 voxels and the value does not alternate."""
    if data.size < 2:
        raise AimImportError("run-length bit data shorter than its two voxel values")
    values = data[:2]
    runs = data[2:].astype(np.int64)
    toggles = runs != 255
    lengths = np.where(toggles, runs, 254)
    which = np.zeros(runs.size, dtype=np.int64)
    if runs.size > 1:
        which[1:] = np.cumsum(toggles[:-1]) % 2
    return np.repeat(values[which], lengths), n_out


def _decode_run_length_char(data, n_out):
    """0x00c2: (length, value) byte pairs."""
    pairs = data[: (data.size // 2) * 2].reshape(-1, 2)
    return np.repeat(pairs[:, 1], pairs[:, 0].astype(np.int64)), n_out


def _decode_packed_bits(data, dims_xyz):
    """0x00b1: each byte is a 2x2x2 block of voxels, bit (x&1) | (y&1)<<1 | (z&1)<<2;
    a set bit takes the value in the last byte (0 there means 127)."""
    x, y, z = dims_xyz
    xi, yi, zi = (x + 1) // 2, (y + 1) // 2, (z + 1) // 2
    need = xi * yi * zi + 1
    if data.size < need:
        raise AimImportError(f"packed bit data is {data.size} bytes, the dimensions need {need}")
    value = int(data[need - 1]) or 0x7f
    packed = data[: need - 1].reshape(zi, yi, xi)
    out = np.empty((2 * zi, 2 * yi, 2 * xi), dtype=np.uint8)
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                bit = dx | (dy << 1) | (dz << 2)
                out[dz::2, dy::2, dx::2] = ((packed >> bit) & 1) * np.uint8(value)
    return out[:z, :y, :x]


def read_aim_volume(path):
    """Voxels of an AIM file as a (z, y, x) array of the stored type (see AIM_TYPES)."""
    code = read_aim_type_code(path)
    if code == D1T_SHORT:
        # Grey-value AIMs: unchanged reader, identical to Aurora before 2026-12-09.
        return aim2numpy.extract(path)
    if code in AIM_VECTOR_TYPES:
        raise AimImportError(
            f"AIM voxel type {aim_type_name(code)} has three values per voxel; Aurora reads "
            f"single-value AIMs only")
    if code not in AIM_TYPES:
        raise AimImportError(
            f"AIM voxel type {aim_type_name(code)} is not one Aurora knows how to read; "
            f"nothing was guessed")
    name, dtype, compression = AIM_TYPES[code]

    info = aim2numpy.get_header_info(path)
    dims_xyz = [int(d) for d in info['dimensions']]
    if any(d <= 0 for d in dims_xyz):
        raise AimImportError(f"AIM dimensions {dims_xyz} are not a volume")
    n_out = int(np.prod(dims_xyz))
    shape_zyx = tuple(dims_xyz[::-1])

    aim = _open_aim(path)
    block = aim.block_list[2]
    with open(path, 'rb') as f:
        f.seek(block['offset'])
        raw = f.read(block['size'])
    data = np.frombuffer(raw, dtype=np.uint8)

    if compression is None:
        itemsize = np.dtype(dtype).itemsize
        need = n_out * itemsize
        if data.size < need:
            raise AimImportError(
                f"AIM data block ({name}) is {data.size} bytes, the dimensions {dims_xyz} need {need}")
        # Little-endian, as ITK decodes AIM data.
        voxels = np.frombuffer(raw[:need], dtype=np.dtype(dtype).newbyteorder('<'))
        return voxels.astype(dtype, copy=True).reshape(shape_zyx)

    if compression == 0x00b1:
        return _decode_packed_bits(data, dims_xyz).view(dtype)

    # Run-length data start with their own byte count (an int of the file's int size),
    # which includes that int itself.
    int_size = 8 if _is_v030(aim) else 4
    if data.size < int_size:
        raise AimImportError(f"AIM data block ({name}) is empty")
    stated = int.from_bytes(raw[:int_size], 'little')
    if stated < int_size or stated > data.size:
        raise AimImportError(
            f"AIM data block ({name}) states {stated} bytes of compressed data, holds {data.size}")
    payload = data[int_size:stated]
    if compression == 0x00b2:
        voxels, _ = _decode_run_length_bits(payload, n_out)
    else:
        voxels, _ = _decode_run_length_char(payload, n_out)
    if voxels.size < n_out:
        raise AimImportError(
            f"AIM data ({name}) decode to {voxels.size} voxels, the dimensions {dims_xyz} need {n_out}")
    return voxels[:n_out].view(dtype).reshape(shape_zyx)
