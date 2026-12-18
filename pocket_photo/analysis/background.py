"""Fit the smooth colour field behind the strands."""

import numpy as np

from pocket_photo.arrays import FloatArray
from pocket_photo.errors import AnalysisError
from pocket_photo.model.splines import cubic_basis
from pocket_photo.rendering.strands import CEILING

_SMOOTHNESS = 0.003
_ITERATIONS = 150
_MIN_TRANSMISSION = 0.35
_SATURATED = 253.5
_UNCOVERED = 0.9


def fit_colour_field(
    levels: FloatArray, weights: FloatArray, rows: int, columns: int
) -> FloatArray:
    """Fit (rows, columns, 3) B-spline controls to weighted pixel levels.

    Solves regularised least squares by conjugate gradients. A small penalty
    on curvature fills areas without weight smoothly.

    Args:
        levels: (height, width, 3) wanted levels.
        weights: Non-negative importance of each level, same shape.
        rows: Number of control rows.
        columns: Number of control columns.

    Raises:
        AnalysisError: If a channel has no usable pixels.
    """
    height, width, channels = levels.shape
    vertical = cubic_basis((np.arange(height) + 0.5) / height, rows)
    horizontal = cubic_basis((np.arange(width) + 0.5) / width, columns)
    rough_down, rough_across = _roughness(rows), _roughness(columns)
    penalty = _SMOOTHNESS * height * width / (rows * columns)
    controls = np.empty((rows, columns, channels))
    for channel in range(channels):
        weight, wanted = weights[..., channel], levels[..., channel]
        total = float(weight.sum())
        if total <= 0:
            raise AnalysisError("no background pixels are visible between the strands")

        def apply(field: FloatArray, weight: FloatArray = weight) -> FloatArray:
            """Multiply a control grid by the normal equations' matrix."""
            drawn = vertical @ field @ horizontal.T
            return vertical.T @ (weight * drawn) @ horizontal + penalty * (
                rough_down @ field + field @ rough_across
            )

        field = np.full((rows, columns), float((weight * wanted).sum()) / total)
        residual = vertical.T @ (weight * wanted) @ horizontal - apply(field)
        direction, size = residual.copy(), float(np.sum(residual**2))
        for _ in range(_ITERATIONS):
            if size < 1e-12:
                break
            product = apply(direction)
            step = size / float(np.sum(direction * product))
            field += step * direction
            residual -= step * product
            previous, size = size, float(np.sum(residual**2))
            direction = residual + size / previous * direction
        controls[..., channel] = field
    return controls


def reveal_background(photo: FloatArray, transmission: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Undo the strands' light to recover the background beneath their edges.

    Returns:
        The background levels, and how far each can be trusted. Pixels that a
        strand covers or overexposes get no weight.
    """
    covered = transmission < _UNCOVERED
    trusted = (transmission > _MIN_TRANSMISSION) & ~(covered & (photo > _SATURATED))
    levels = CEILING - (CEILING - photo) / np.maximum(transmission, _MIN_TRANSMISSION)
    return levels, np.where(trusted, np.minimum(transmission, 1.2) ** 2, 0.0)


def _roughness(count: int) -> FloatArray:
    """Return the penalty matrix for curvature along one grid direction."""
    bend = np.diff(np.eye(count), 2, axis=0)
    return bend.T @ bend
