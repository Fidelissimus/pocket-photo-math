"""Evaluate strand positions, sideways offsets and fading from a photo model."""

import numpy as np

from pocket_photo.arrays import FloatArray
from pocket_photo.model.parameters import PhotoModel, StrandPart, Stroke
from pocket_photo.model.splines import cubic_basis

#: Arc length in pixels between neighbouring fade values of a stroke.
FADE_SPACING = 4.0

#: Arc length in pixels between neighbouring sideways offsets of a stroke.
OFFSET_SPACING = 30.0


def strand_points(model: PhotoModel, strobe: int, arc_lengths: FloatArray) -> FloatArray:
    """Return the (n, 2) pixel positions of one strand at ``arc_lengths``."""
    basis = cubic_basis(arc_lengths / model.strand_length, model.shape_controls.shape[1])
    amounts = np.concatenate([[1.0], model.bending[strobe]])
    controls = np.tensordot(amounts, model.shape_controls, axes=1)
    return model.motion[strobe] + basis @ controls


def fade_positions(stroke: Stroke) -> tuple[FloatArray, FloatArray]:
    """Return the arc lengths of the stroke's fade-in and fade-out values."""
    rising = stroke.part.start + FADE_SPACING * np.arange(len(stroke.fade_in))
    falling = stroke.part.end - FADE_SPACING * np.arange(len(stroke.fade_out))[::-1]
    return rising, falling


def full_part(stroke: Stroke) -> StrandPart:
    """Return the part between the fades, where the stroke has full strength."""
    return StrandPart(
        stroke.part.strobe,
        stroke.part.start + FADE_SPACING * len(stroke.fade_in),
        stroke.part.end - FADE_SPACING * len(stroke.fade_out),
    )


def strength_at(stroke: Stroke, arc_lengths: FloatArray) -> FloatArray:
    """Return the stroke's brightness relative to full strength."""
    rising, falling = fade_positions(stroke)
    full = full_part(stroke)
    knots = np.concatenate([rising, [full.start, full.end], falling])
    values = np.concatenate([stroke.fade_in, [1.0, 1.0], stroke.fade_out])
    return np.interp(arc_lengths, knots, values)


def offset_at(stroke: Stroke, arc_lengths: FloatArray) -> FloatArray:
    """Return the stroke's sideways correction in pixels."""
    knots = stroke.part.start + OFFSET_SPACING * np.arange(len(stroke.offsets))
    return np.interp(arc_lengths, knots, stroke.offsets)
