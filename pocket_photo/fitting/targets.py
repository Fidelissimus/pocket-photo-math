"""Turn the measured strands into the curves and line ends to be explained."""

from dataclasses import dataclass

import numpy as np

from pocket_photo.arrays import BoolArray, FloatArray
from pocket_photo.model.geometry import full_part, strand_points, strength_at
from pocket_photo.model.parameters import PhotoModel

_SAMPLES = 3513
_END_SPACING = 6.0
_PARTLY_SEEN = 0.3
_FRAME_MARGIN = 10.0
_TIP_LENGTH = 40.0  # pixels near the tip, where fading is the line's rounded end
_SHORT_FADE = 10  # fade values; longer fades mean that the strand was cut off
_TURN = 2.0 * np.pi


@dataclass(frozen=True, eq=False)
class CurveTargets:
    """Measured strands sampled at equal distances from their tips.

    Attributes:
        arc: (points,) distances from the tip in pixels.
        positions: (strands, points, 2) measured places.
        angles: (strands, points) measured directions in radians.
        visibility: (strands, points) 1 where the strand is clearly seen, 0
            where it is hidden or outside the frame.
    """

    arc: FloatArray
    positions: FloatArray
    angles: FloatArray
    visibility: FloatArray


@dataclass(frozen=True, eq=False)
class EndTargets:
    """Places on strands inside the frame, and how brightly each was recorded."""

    flashes: FloatArray
    positions: FloatArray
    strength: FloatArray


def curve_targets(model: PhotoModel, arc: FloatArray) -> CurveTargets:
    """Sample every measured strand at the distances ``arc``."""
    strands = len(model.motion)
    positions = np.zeros((strands, len(arc), 2))
    angles, visibility = np.zeros((strands, len(arc))), np.zeros((strands, len(arc)))
    along = np.linspace(0.0, model.strand_length, _SAMPLES)
    for strobe in range(strands):
        curve = strand_points(model, strobe, along)
        travelled = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(curve, axis=0).T))])
        slope = np.gradient(curve, axis=0)
        seen = np.zeros(_SAMPLES)
        for stroke in model.strokes:
            if stroke.part.strobe == strobe:
                full = full_part(stroke)
                seen[(along >= stroke.part.start) & (along <= stroke.part.end)] = _PARTLY_SEEN
                seen[(along >= full.start) & (along <= full.end)] = 1.0
        seen[~_inside(model, curve, -_FRAME_MARGIN)] = 0.0
        direction = np.unwrap(np.arctan2(slope[:, 1], slope[:, 0]))
        for axis in (0, 1):
            positions[strobe, :, axis] = np.interp(arc, travelled, curve[:, axis])
        angles[strobe] = np.interp(arc, travelled, direction)
        visibility[strobe] = np.interp(arc, travelled, seen) * (arc <= travelled[-1])
    reference = angles[:, len(arc) // 4]
    angles -= np.round((reference - np.median(reference)) / _TURN)[:, None] * _TURN
    return CurveTargets(arc, positions, angles, visibility)


def end_targets(model: PhotoModel) -> EndTargets:
    """Collect where strands inside the frame were recorded and where not."""
    flashes, positions, strength = [], [], []
    arc = np.arange(0.0, model.strand_length, _END_SPACING)
    for stroke in model.strokes:
        curve = strand_points(model, stroke.part.strobe, arc)
        on_stroke = (arc >= stroke.part.start) & (arc <= stroke.part.end)
        recorded = np.where(on_stroke, strength_at(stroke, arc), 0.0)
        used = _inside(model, curve, _FRAME_MARGIN)
        if len(stroke.fade_in) < _SHORT_FADE:
            used &= arc >= _TIP_LENGTH
        flashes.append(np.full(int(used.sum()), float(stroke.part.strobe)))
        positions.append(curve[used])
        strength.append(np.clip(recorded[used], 0.0, 1.0))
    return EndTargets(
        np.concatenate(flashes), np.concatenate(positions), np.concatenate(strength)
    )


def _inside(model: PhotoModel, points: FloatArray, margin: float) -> BoolArray:
    """Return which points lie at least ``margin`` pixels inside the frame."""
    limits = np.array([model.width, model.height]) - margin
    return np.asarray(np.all((points > margin) & (points < limits), axis=1), np.bool_)
