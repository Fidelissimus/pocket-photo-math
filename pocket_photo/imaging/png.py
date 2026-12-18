"""Read and write 8-bit RGB PNG files using only the standard library and NumPy."""

import struct
import zlib
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from pocket_photo.arrays import ByteArray
from pocket_photo.errors import ImageFormatError

_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_BIT_DEPTH = 8
_CHANNELS_BY_COLOUR_TYPE = {2: 3, 6: 4}
_FILTER_UP = 2


def read_png(path: Path) -> ByteArray:
    """Return the image at ``path`` as a (height, width, 3) array.

    An alpha channel, if present, is discarded.

    Raises:
        ImageFormatError: If the file is not a supported, intact PNG.
        OSError: If the file cannot be read.
    """
    content = path.read_bytes()
    if not content.startswith(_SIGNATURE):
        raise ImageFormatError(f"{path} is not a PNG file")

    header: bytes | None = None
    compressed = bytearray()
    for kind, body in _iterate_chunks(content, path):
        if kind == b"IHDR":
            header = body
        elif kind == b"IDAT":
            compressed += body
    if header is None or len(header) != 13:
        raise ImageFormatError(f"{path} has no valid header")

    width, height, depth, colour_type, _, _, interlace = struct.unpack(">IIBBBBB", header)
    if depth != _BIT_DEPTH or colour_type not in _CHANNELS_BY_COLOUR_TYPE or interlace:
        raise ImageFormatError(f"{path} must be a non-interlaced 8-bit RGB or RGBA PNG")
    channels = _CHANNELS_BY_COLOUR_TYPE[colour_type]

    try:
        raw = zlib.decompress(bytes(compressed))
    except zlib.error as error:
        raise ImageFormatError(f"{path} contains damaged pixel data: {error}") from error
    stride = width * channels
    if len(raw) != height * (stride + 1):
        raise ImageFormatError(f"{path} holds {len(raw)} bytes of pixel data, which is unexpected")
    return _undo_filters(raw, height, stride, channels).reshape(height, width, channels)[..., :3]


def write_png(path: Path, pixels: ByteArray) -> None:
    """Write a (height, width, 3) array to ``path``, creating parent folders.

    Raises:
        ValueError: If ``pixels`` is not an 8-bit RGB array.
        OSError: If the file cannot be written.
    """
    if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.dtype != np.uint8:
        raise ValueError(f"expected an 8-bit RGB array, got {pixels.dtype} {pixels.shape}")
    height, width, _ = pixels.shape
    rows = pixels.reshape(height, width * 3)
    previous = np.vstack([np.zeros((1, width * 3), np.uint8), rows[:-1]])
    filtered = np.empty((height, width * 3 + 1), np.uint8)
    filtered[:, 0] = _FILTER_UP
    filtered[:, 1:] = rows - previous  # uint8 arithmetic wraps, as PNG requires

    header = struct.pack(">IIBBBBB", width, height, _BIT_DEPTH, 2, 0, 0, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        _SIGNATURE
        + _encode_chunk(b"IHDR", header)
        + _encode_chunk(b"IDAT", zlib.compress(filtered.tobytes(), 6))
        + _encode_chunk(b"IEND", b"")
    )


def _iterate_chunks(content: bytes, path: Path) -> Iterator[tuple[bytes, bytes]]:
    """Yield (kind, body) for each chunk after verifying its checksum."""
    position = len(_SIGNATURE)
    while position < len(content):
        if position + 12 > len(content):
            raise ImageFormatError(f"{path} is truncated")
        (length,) = struct.unpack_from(">I", content, position)
        kind = content[position + 4 : position + 8]
        body_end = position + 8 + length
        if body_end + 4 > len(content):
            raise ImageFormatError(f"{path} is truncated")
        body = content[position + 8 : body_end]
        (checksum,) = struct.unpack_from(">I", content, body_end)
        if zlib.crc32(kind + body) != checksum:
            raise ImageFormatError(f"{path} has a damaged {kind!r} chunk")
        yield kind, body
        if kind == b"IEND":
            return
        position = body_end + 4
    raise ImageFormatError(f"{path} ends without an end marker")


def _encode_chunk(kind: bytes, body: bytes) -> bytes:
    """Return one PNG chunk with its length and checksum."""
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def _undo_filters(raw: bytes, height: int, stride: int, channels: int) -> ByteArray:
    """Reverse PNG's per-row prediction filters."""
    rows = np.empty((height, stride), np.uint8)
    previous = np.zeros(stride, np.uint8)
    for index in range(height):
        start = index * (stride + 1)
        kind = raw[start]
        row = np.frombuffer(raw, np.uint8, stride, start + 1)
        if kind == 0:
            decoded = row
        elif kind == 1:
            decoded = np.cumsum(row.reshape(-1, channels), axis=0, dtype=np.uint8).reshape(-1)
        elif kind == _FILTER_UP:
            decoded = row + previous
        elif kind == 3:
            decoded = _undo_average(row, previous, channels)
        elif kind == 4:
            decoded = _undo_paeth(row, previous, channels)
        else:
            raise ImageFormatError(f"unknown PNG filter type {kind} in row {index}")
        rows[index] = decoded
        previous = rows[index]
    return rows


def _undo_average(row: ByteArray, previous: ByteArray, channels: int) -> ByteArray:
    """Reverse the 'average' filter for one row."""
    above = previous.tobytes()
    decoded = bytearray(row.tobytes())
    for i, value in enumerate(decoded):
        left = decoded[i - channels] if i >= channels else 0
        decoded[i] = (value + ((left + above[i]) >> 1)) & 0xFF
    return np.frombuffer(bytes(decoded), np.uint8)


def _undo_paeth(row: ByteArray, previous: ByteArray, channels: int) -> ByteArray:
    """Reverse the 'Paeth' filter for one row."""
    above = previous.tobytes()
    decoded = bytearray(row.tobytes())
    for i, value in enumerate(decoded):
        if i >= channels:
            left, corner = decoded[i - channels], above[i - channels]
        else:
            left = corner = 0
        up = above[i]
        to_left, to_up, to_corner = abs(up - corner), abs(left - corner), abs(left + up - 2 * corner)
        if to_left <= to_up and to_left <= to_corner:
            predictor = left
        elif to_up <= to_corner:
            predictor = up
        else:
            predictor = corner
        decoded[i] = (value + predictor) & 0xFF
    return np.frombuffer(bytes(decoded), np.uint8)
