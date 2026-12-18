"""Draw the smooth blue and violet glow behind the strands."""

import numpy as np

from pocket_photo.arrays import FloatArray
from pocket_photo.model.splines import cubic_basis


def render_background(controls: FloatArray, height: int, width: int) -> FloatArray:
    """Evaluate the bicubic B-spline colour field on a (height, width) grid."""
    rows, columns, _ = controls.shape
    vertical = cubic_basis((np.arange(height) + 0.5) / height, rows)
    horizontal = cubic_basis((np.arange(width) + 0.5) / width, columns)
    channels = [vertical @ controls[..., c] @ horizontal.T for c in range(controls.shape[2])]
    return np.stack(channels, axis=-1)
