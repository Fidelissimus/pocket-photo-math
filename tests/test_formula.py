"""Tests for the formulas and the numbers in them."""

import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from pocket_photo import formula as formulas
from pocket_photo.evaluation.metrics import compare_images
from pocket_photo.fitting.writer import format_numbers, write_numbers
from pocket_photo.formula import PHOTO, draw, flash_times, glow_light, tip_positions, trace_strands
from pocket_photo.imaging.png import read_png

_PROJECT = Path(__file__).resolve().parent.parent
_PHOTO_FILE = _PROJECT / "photo.png"
_SOURCE = Path(formulas.__file__)


class FormulaTest(unittest.TestCase):
    """Check the mathematics."""

    def test_matches_the_photo_with_few_numbers(self) -> None:
        """The formulas stay close to the photo without growing."""
        report = compare_images(read_png(_PHOTO_FILE), draw(PHOTO))
        self.assertGreater(report.structural_similarity, 0.92)
        self.assertLess(PHOTO.count(), 400)

    def test_tip_position_is_the_integral_of_velocity(self) -> None:
        """The exact integral agrees with adding up many small steps."""
        times = np.linspace(0.0, 62.0, 62001)
        path = PHOTO.path
        velocity = np.tile(path.velocities[0], (len(times), 1))
        steps = np.diff(path.velocities, axis=0)
        for (moment, softness), step in zip(path.changes, steps, strict=True):
            velocity += np.outer(formulas.rise((times - moment) / softness), step)
        middle = (velocity[1:] + velocity[:-1]) / 2.0
        summed = path.start + np.cumsum(middle, axis=0) * (times[1] - times[0])
        np.testing.assert_allclose(tip_positions(path, times)[1:], summed, atol=1e-2)

    def test_lamp_keeps_its_length(self) -> None:
        """Integrating a direction gives a curve of unit speed."""
        strands = trace_strands(PHOTO, np.array([0.0, 31.0, 62.0]))
        lengths = np.hypot(np.diff(strands.x), np.diff(strands.y)).sum(axis=1)
        np.testing.assert_allclose(lengths, 1850.0, rtol=2e-3)

    def test_glow_follows_the_movement(self) -> None:
        """A changed movement or gap changes the glow, not only the lines."""

        def glow(changed: formulas.Formula) -> formulas.FloatArray:
            return glow_light(changed, trace_strands(changed, flash_times()), 0.05)

        photo, path = glow(PHOTO), PHOTO.path
        self.assertTrue(np.all(glow(replace(PHOTO, gap=None)) >= photo - 1e-12))
        slower = replace(PHOTO, path=replace(path, velocities=0.8 * path.velocities))
        self.assertGreater(float(np.abs(glow(slower) - photo).max()), 0.1)

    def test_rejects_impossible_settings(self) -> None:
        """The scale must be positive."""
        for scale in (0.0, -1.0, float("nan")):
            with self.assertRaises(ValueError):
                draw(PHOTO, scale)


class SourceFileTest(unittest.TestCase):
    """Check the file as a program and as the store of its numbers."""

    def test_runs_alone(self) -> None:
        """A copy in an empty folder draws the same picture."""
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / "formula.py"
            script.write_bytes(_SOURCE.read_bytes())
            subprocess.run(
                [sys.executable, "-I", str(script), str(Path(folder) / "a.png"), "--scale", "0.25"],
                check=True,
                capture_output=True,
            )
            np.testing.assert_array_equal(read_png(Path(folder) / "a.png"), draw(PHOTO, 0.25))

    def test_writing_the_present_numbers_changes_nothing(self) -> None:
        """The writer and the file agree on format and rounding."""
        self.assertIn(format_numbers(PHOTO), _SOURCE.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / "formula.py"
            copy.write_bytes(_SOURCE.read_bytes())
            write_numbers(PHOTO, copy)
            self.assertEqual(
                copy.read_text(encoding="utf-8"), _SOURCE.read_text(encoding="utf-8")
            )


if __name__ == "__main__":
    unittest.main()
