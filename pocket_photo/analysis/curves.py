"""Operations on curves stored as evenly spaced points."""

import numpy as np

from pocket_photo.arrays import FloatArray
from pocket_photo.imaging.filters import gaussian_blur

#: Distance in pixels between neighbouring points of a traced strand.
SPACING = 4.0

#: Number of points in every traced strand.
POINT_COUNT = 440


def arc_lengths() -> FloatArray:
    """Return the distance from the tip of every point in a traced strand."""
    return np.arange(POINT_COUNT) * SPACING


def respace(curve: FloatArray) -> FloatArray:
    """Resample a curve to even spacing, extending its end in a straight line."""
    distance = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(curve, axis=0).T))])
    wanted = arc_lengths()
    result = np.stack([np.interp(wanted, distance, curve[:, axis]) for axis in (0, 1)], axis=1)
    beyond = wanted > distance[-1]
    if np.any(beyond):
        direction = curve[-1] - curve[-min(12, len(curve))]
        direction /= np.hypot(*direction)
        result[beyond] = curve[-1] + np.outer(wanted[beyond] - distance[-1], direction)
    return result


def tangents_and_normals(curve: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return unit tangents and the normals perpendicular to them at every point."""
    tangent = np.gradient(gaussian_blur(curve, 1.5, (0,)), axis=0)
    tangent /= np.maximum(np.hypot(tangent[:, 0], tangent[:, 1]), 1e-9)[:, None]
    return tangent, np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
