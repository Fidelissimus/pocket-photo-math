"""Tests for the PNG reader and writer."""

import struct
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

from pocket_photo.errors import ImageFormatError
from pocket_photo.imaging.png import read_png, write_png


def _predict(kind: int, left: int, up: int, corner: int) -> int:
    """Return a PNG filter's prediction, following the specification's wording."""
    if kind == 4:
        estimate = left + up - corner
        return min((left, up, corner), key=lambda value: abs(estimate - value))
    return (0, left, up, (left + up) // 2)[kind]


def _encode_with_all_filters(pixels: np.ndarray) -> bytes:
    """Encode an RGB image, cycling through the five row filters."""
    height, width, _ = pixels.shape
    rows = pixels.reshape(height, -1).astype(int).tolist()
    raw = bytearray()
    for y, row in enumerate(rows):
        above = rows[y - 1] if y else [0] * len(row)
        raw.append(y % 5)
        for x, value in enumerate(row):
            left, corner = (row[x - 3], above[x - 3]) if x >= 3 else (0, 0)
            raw.append((value - _predict(y % 5, left, above[x], corner)) % 256)

    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(bytes(raw)))
        + chunk(b"IEND", b"")
    )


class PngTest(unittest.TestCase):
    """Check round trips, every row filter and damaged files."""

    def setUp(self) -> None:
        """Create a scratch folder and a noisy image."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "image.png"
        self.pixels = np.random.default_rng(1).integers(0, 256, (11, 7, 3), np.uint8)

    def test_round_trip(self) -> None:
        """A written image reads back unchanged."""
        write_png(self.path, self.pixels)
        np.testing.assert_array_equal(read_png(self.path), self.pixels)

    def test_reads_every_filter(self) -> None:
        """All five row filters decode correctly."""
        self.path.write_bytes(_encode_with_all_filters(self.pixels))
        np.testing.assert_array_equal(read_png(self.path), self.pixels)

    def test_rejects_damage(self) -> None:
        """Corrupt, truncated and foreign files are reported."""
        write_png(self.path, self.pixels)
        content = bytearray(self.path.read_bytes())
        corrupt = content.copy()
        corrupt[45] ^= 0xFF
        for damaged in (corrupt, content[:-20], b"not a png"):
            self.path.write_bytes(bytes(damaged))
            with self.assertRaises(ImageFormatError):
                read_png(self.path)


if __name__ == "__main__":
    unittest.main()
