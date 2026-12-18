"""Uniform cubic B-splines and interpolation of sparse curves."""

import numpy as np

from pocket_photo.arrays import FloatArray


def cubic_basis(positions: FloatArray, control_count: int) -> FloatArray:
    """Return the matrix mapping control values to values at ``positions``.

    Args:
        positions: Locations in [0, 1], the normalised spline domain.
        control_count: Number of control values, at least four.

    Returns:
        A (len(positions), control_count) matrix whose rows sum to one.

    Raises:
        ValueError: If there are too few control values.
    """
    if control_count < 4:
        raise ValueError("a cubic spline needs at least four control values")
    spans = control_count - 3
    scaled = np.clip(positions, 0.0, 1.0) * spans
    span = np.minimum(scaled.astype(np.int64), spans - 1)
    t = scaled - span
    weights = np.stack(
        [
            (1 - t) ** 3,
            3 * t**3 - 6 * t**2 + 4,
            -3 * t**3 + 3 * t**2 + 3 * t + 1,
            t**3,
        ],
        axis=1,
    ) / 6.0
    matrix = np.zeros((len(scaled), control_count))
    rows = np.arange(len(scaled))
    for offset in range(4):
        matrix[rows, span + offset] = weights[:, offset]
    return matrix


def interpolate_natural_cubic(points: FloatArray, count: int) -> FloatArray:
    """Pass a natural cubic spline through 2-D ``points`` and sample it ``count`` times."""
    steps = np.hypot(*np.diff(points, axis=0).T)
    knots = np.concatenate([[0.0], np.cumsum(steps)])
    system = np.eye(len(points))
    target = np.zeros_like(points)
    for i in range(1, len(points) - 1):
        before, after = steps[i - 1], steps[i]
        system[i, i - 1 : i + 2] = before, 2 * (before + after), after
        target[i] = 6 * (
            (points[i + 1] - points[i]) / after - (points[i] - points[i - 1]) / before
        )
    curvature = np.linalg.solve(system, target)

    where = np.linspace(0.0, knots[-1], count)
    segment = np.clip(np.searchsorted(knots, where, side="right") - 1, 0, len(steps) - 1)
    width = steps[segment][:, None]
    a = ((knots[segment + 1] - where)[:, None]) / width
    b = 1.0 - a
    bend = (a**3 - a) * curvature[segment] + (b**3 - b) * curvature[segment + 1]
    return a * points[segment] + b * points[segment + 1] + bend * width**2 / 6.0
