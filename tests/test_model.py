"""Tests for splines and the measurements file."""

import dataclasses
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pocket_photo.errors import ModelFormatError
from pocket_photo.model.parameters import LineLight, PhotoModel, StrandPart, Stroke
from pocket_photo.model.splines import cubic_basis, interpolate_natural_cubic
from pocket_photo.model.storage import load_model, save_model
from pocket_photo.rendering.renderer import render_photo


def _small_model() -> PhotoModel:
    """Return two straight vertical strands on an even background."""
    straight = np.stack([np.full(6, 20.0), np.linspace(-10.0, 60.0, 6)], axis=1)
    return PhotoModel(
        width=64,
        height=48,
        strand_length=42.0,
        motion=np.array([[0.0, 0.0], [20.0, 0.0]]),
        bending=np.zeros((2, 1)),
        shape_controls=np.stack([straight, np.zeros((6, 2))]),
        strokes=tuple(
            Stroke(StrandPart(k, 0.0, 42.0), (0.5,), (), (0.0, 0.0)) for k in range(2)
        ),
        line_light=LineLight(
            np.tile([[0.0], [0.0], [0.9], [0.9], [0.0], [0.0]], (1, 3)),
            np.zeros((1, 6, 3)),
            np.zeros((4, 4, 1)),
            (240.0, 250.0, 254.0),
        ),
        background_controls=np.full((4, 4, 3), 40.0),
    )


class SplineTest(unittest.TestCase):
    """Check basic spline identities."""

    def test_basis_reproduces_constants_and_lines(self) -> None:
        """Uniform cubic B-splines reproduce linear functions exactly."""
        where = np.linspace(0, 1, 50)
        basis = cubic_basis(where, 9)
        np.testing.assert_allclose(basis.sum(axis=1), 1.0)
        np.testing.assert_allclose(basis @ np.arange(9.0), 1 + 6 * where)

    def test_interpolation_passes_through_points(self) -> None:
        """Evenly spaced knots are hit exactly."""
        points = np.array([[0.0, 0.0], [3.0, 4.0], [6.0, 0.0], [9.0, 4.0]])
        np.testing.assert_allclose(interpolate_natural_cubic(points, 4), points, atol=1e-9)


class MeasurementsTest(unittest.TestCase):
    """Check the file that passes measurements on to the fit."""

    def test_saving_and_loading_keeps_the_picture(self) -> None:
        """Saved measurements draw the same lines after loading."""
        model = _small_model()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "measurements.json"
            save_model(model, path)
            copy = load_model(path)
        picture = render_photo(model)
        self.assertGreater(int(picture.max()), 200)
        np.testing.assert_array_equal(picture, render_photo(copy))

    def test_rejects_invalid_measurements(self) -> None:
        """Broken files and inconsistent values are reported."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "measurements.json"
            path.write_text('{"width": 3}', encoding="utf-8")
            with self.assertRaises(ModelFormatError):
                load_model(path)
        model = _small_model()
        with self.assertRaises(ModelFormatError):
            dataclasses.replace(model, bending=model.bending[:-1])


if __name__ == "__main__":
    unittest.main()
