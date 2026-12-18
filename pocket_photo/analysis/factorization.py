"""Reduce all traced strands to one moving curve with a few deformation modes."""

from dataclasses import dataclass

import numpy as np

from pocket_photo.analysis.curves import arc_lengths
from pocket_photo.arrays import BoolArray, FloatArray
from pocket_photo.model.splines import cubic_basis

_PASSES = 150
_UNSEEN_WEIGHT = 0.003


@dataclass(frozen=True, eq=False)
class StrandFamily:
    """One curve family: motion plus a mean shape plus weighted modes."""

    motion: FloatArray
    bending: FloatArray
    shape_controls: FloatArray

    def curves(self, positions: FloatArray | None = None) -> FloatArray:
        """Return all strands at ``positions``, by default the traced spacing.

        Args:
            positions: Arc lengths in pixels, or None for ``arc_lengths()``.

        Returns:
            A (strobes, positions, 2) array.
        """
        wanted = arc_lengths() if positions is None else positions
        basis = cubic_basis(wanted / arc_lengths()[-1], self.shape_controls.shape[1])
        amounts = np.hstack([np.ones((len(self.motion), 1)), self.bending])
        return self.motion[:, None] + np.tensordot(amounts, basis @ self.shape_controls, axes=1)


def factorize(strands: FloatArray, seen: BoolArray, modes: int, controls: int) -> StrandFamily:
    """Fit a strand family by low-rank approximation.

    Points the camera did not record barely count: each pass replaces them
    with the current approximation before computing the next one.

    Args:
        strands: (strobes, points, 2) traced strands.
        seen: (strobes, points) whether each point was recorded.
        modes: Number of deformation modes.
        controls: Spline control points per shape.
    """
    strobes = len(strands)
    lengths = arc_lengths()
    basis = cubic_basis(lengths / lengths[-1], controls)
    project = np.linalg.pinv(basis)
    motion = strands[:, 0]
    target = strands - motion[:, None]
    weight = np.where(seen, 1.0, _UNSEEN_WEIGHT)[..., None]

    filled = target
    shapes = np.zeros((modes + 1, controls, 2))
    bending = np.zeros((strobes, modes))
    for _ in range(_PASSES):
        coefficients = (project @ filled).reshape(strobes, -1)
        mean = coefficients.mean(axis=0)
        left, strength, right = np.linalg.svd(coefficients - mean, full_matrices=False)
        bending = left[:, :modes]
        mode_shapes = strength[:modes, None] * right[:modes]
        shapes = np.vstack([mean[None], mode_shapes]).reshape(modes + 1, controls, 2)
        approximation = basis @ (mean + bending @ mode_shapes).reshape(strobes, controls, 2)
        filled = weight * target + (1 - weight) * approximation
    return StrandFamily(motion, bending, shapes)
