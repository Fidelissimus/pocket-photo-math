"""Follow every strand through the line layer, even where strands cross.

Starting from two known neighbours, each further strand is predicted from the
previous one and then pulled onto the nearest ridge. Responses are averaged
along the predicted direction, so lines crossing at an angle are ignored.
"""

from collections.abc import Iterable

import numpy as np

from pocket_photo.analysis.curves import (
    POINT_COUNT,
    arc_lengths,
    respace,
    tangents_and_normals,
)
from pocket_photo.analysis.observations import (
    CORNER_STROBE,
    JOINT_STROBE,
    LEFT_GUIDES,
    RIGHT_GUIDES,
    strand_tips,
)
from pocket_photo.arrays import BoolArray, FloatArray
from pocket_photo.errors import AnalysisError
from pocket_photo.imaging.filters import gaussian_blur, sample_bilinear
from pocket_photo.model.splines import interpolate_natural_cubic

#: (search distance in pixels, stiffness) for successively finer pulls.
_COARSE_TO_FINE = ((9.0, 30000.0), (6.0, 3000.0), (4.0, 300.0), (3.0, 60.0))
_TIP_INFLUENCE = 250.0
_DISPLACEMENT_SMOOTHING = 12.0
_LEVEL_PENALTY = 8.0
_MIN_PROMINENCE = 0.1
_OUTLIER_DISTANCE = 1.5
_TIP_FIT_POINTS = 10
_TIP_EXTENSION_POINTS = 2
_JOINT_BLEND = (240.0, 400.0)
_ALONG = np.arange(-9.0, 9.1, 3.0)

_LEVEL = np.diff(np.eye(POINT_COUNT), axis=0)
_BEND = np.diff(np.eye(POINT_COUNT), 3, axis=0)
_LEVEL_GRAM = _LEVEL.T @ _LEVEL
_BEND_GRAM = _BEND.T @ _BEND


def trace_strands(opacity: FloatArray) -> FloatArray:
    """Return a (strobes, points, 2) array with every strand traced.

    Every strand starts slightly before its visible tip, so that the exact
    position of the tip can be measured afterwards.

    Raises:
        AnalysisError: If the recorded observations do not cover every strand.
    """
    tips = strand_tips()
    tracer = _Tracer(gaussian_blur(opacity, 0.7, (0, 1)), tips)
    left = _load_guides(LEFT_GUIDES, tracer)
    right = _load_guides(RIGHT_GUIDES, tracer)
    l0, l1 = min(left), max(left)
    r0, r1 = min(right), max(right)

    strands = left | right
    strands |= tracer.sweep(left[l0], range(l0 - 1, -1, -1), left[l0] - left[l1])
    strands |= tracer.sweep(left[l1], range(l1 + 1, CORNER_STROBE + 1), left[l1] - left[l0])
    # Motion reverses at the corner, so past displacements predict nothing there.
    around_corner = range(CORNER_STROBE + 1, JOINT_STROBE + 1)
    strands |= tracer.sweep(strands[CORNER_STROBE], around_corner, None)
    near_tip = strands[JOINT_STROBE]
    strands |= tracer.sweep(right[r1], range(r1 + 1, len(tips)), right[r1] - right[r0])
    strands |= tracer.sweep(right[r0], range(r0 - 1, JOINT_STROBE - 1, -1), right[r0] - right[r1])
    above = np.interp(arc_lengths(), _JOINT_BLEND, (0.0, 1.0))[:, None]
    strands[JOINT_STROBE] = respace(near_tip * (1 - above) + strands[JOINT_STROBE] * above)

    if sorted(strands) != list(range(len(tips))):
        raise AnalysisError("the recorded observations do not cover every strand")
    return np.stack([tracer.lengthen(strands[strobe]) for strobe in range(len(tips))])


def measure_ridge(
    opacity: FloatArray, curve: FloatArray, search: float
) -> tuple[FloatArray, FloatArray, BoolArray]:
    """Measure the ridge beside each point of ``curve``.

    Args:
        opacity: Line opacity map.
        curve: Evenly spaced points.
        search: How far to look to either side, in pixels.

    Returns:
        The signed offset of the ridge along the normal, the ridge's peak
        opacity, and whether a distinct ridge was found.
    """
    tangent, normal = tangents_and_normals(curve)
    offsets = np.arange(-search, search + 0.01, 0.5)
    points = (
        curve[:, None, None]
        + offsets[None, :, None, None] * normal[:, None, None]
        + _ALONG[None, None, :, None] * tangent[:, None, None]
    )
    response = sample_bilinear(opacity, points[..., 0], points[..., 1]).mean(axis=2)
    preference = np.exp(-(offsets**2) / (2 * (0.6 * search) ** 2))
    best = np.argmax(response * preference, axis=1)
    peak = response[np.arange(len(curve)), best]
    nearby = response * (np.abs(offsets[None] - offsets[best][:, None]) <= 2.0)
    offset = (nearby @ offsets) / (nearby.sum(axis=1) + 1e-9)
    return offset, peak, peak - response.min(axis=1) > _MIN_PROMINENCE


class _Tracer:
    """Pulls predicted strands onto the ridges of one opacity map."""

    def __init__(self, opacity: FloatArray, tips: FloatArray) -> None:
        """Remember the opacity map and the observed strand tips."""
        self._opacity = opacity
        self._tips = tips

    def sweep(
        self, start: FloatArray, strobes: Iterable[int], displacement: FloatArray | None
    ) -> dict[int, FloatArray]:
        """Trace consecutive strands, each predicted from the one before.

        Args:
            start: The already traced neighbour of the first strand.
            strobes: Strands to trace, in order.
            displacement: Expected movement per strand, updated as tracing
                proceeds. When None, every strand is predicted by translation.
        """
        traced: dict[int, FloatArray] = {}
        fade = np.exp(-arc_lengths() / _TIP_INFLUENCE)[:, None]
        expected = displacement
        for strobe in strobes:
            tip_shift = self._tips[strobe] - start[0]
            if expected is None:
                predicted = start + tip_shift
            else:
                predicted = start + expected + (tip_shift - expected[0]) * fade
            current = self.pull(predicted)
            if expected is not None:
                moved = gaussian_blur(current - start, _DISPLACEMENT_SMOOTHING, (0,))
                expected = 0.5 * (expected + moved)
            traced[strobe] = start = current
        return traced

    def pull(self, curve: FloatArray) -> FloatArray:
        """Move a curve sideways onto the nearest ridge, then respace it."""
        for search, stiffness in _COARSE_TO_FINE:
            offset, _, found = measure_ridge(self._opacity, curve, search)
            shift = _smooth_offsets(offset, found.astype(np.float64), stiffness)
            _, normal = tangents_and_normals(curve)
            curve = curve + shift[:, None] * normal
        return respace(gaussian_blur(curve, 1.0, (0,)))

    def lengthen(self, curve: FloatArray) -> FloatArray:
        """Extend a strand beyond its tip, continuing its curvature."""
        steps = np.arange(_TIP_FIT_POINTS, dtype=np.float64)
        before = np.arange(-_TIP_EXTENSION_POINTS, 0, dtype=np.float64)
        bend = np.polyfit(steps, curve[:_TIP_FIT_POINTS], 2)
        extension = before[:, None] ** 2 * bend[0] + before[:, None] * bend[1] + bend[2]
        extension += curve[0] - bend[2]
        return respace(np.vstack([extension, curve]))


def _smooth_offsets(offset: FloatArray, weight: FloatArray, stiffness: float) -> FloatArray:
    """Fit a smooth sideways shift to measured offsets, rejecting outliers."""
    regularity = (
        stiffness * _BEND_GRAM + _LEVEL_PENALTY * _LEVEL_GRAM + 1e-3 * np.eye(POINT_COUNT)
    )
    shift = offset
    trust = weight
    for _ in range(3):
        shift = np.linalg.solve(np.diag(trust) + regularity, trust * offset)
        trust = weight / (1.0 + ((offset - shift) / _OUTLIER_DISTANCE) ** 2)
    return shift


def _load_guides(
    guides: dict[int, tuple[tuple[int, int], ...]], tracer: _Tracer
) -> dict[int, FloatArray]:
    """Turn hand-read guide points into traced strands."""
    return {
        strobe: tracer.pull(
            respace(interpolate_natural_cubic(np.array(points, np.float64), 4 * POINT_COUNT))
        )
        for strobe, points in guides.items()
    }
