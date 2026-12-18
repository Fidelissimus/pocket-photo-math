"""Draw the faint echoes that travel beside the strands."""

import numpy as np

from pocket_photo.arrays import FloatArray
from pocket_photo.model.geometry import full_part
from pocket_photo.model.parameters import EchoSegment, PhotoModel, StrandPart
from pocket_photo.rendering.strands import strand_distance_field

_REACH = 12.0


def echo_light(model: PhotoModel, scale: float) -> FloatArray:
    """Return the (height, width, 3) brightness added by all echoes."""
    height, width = round(model.height * scale), round(model.width * scale)
    light = np.zeros((height, width, 3))
    for segment in model.echoes:
        light += echo_pattern(model, segment, scale)[..., None] * np.array(segment.levels)
    return light


def echo_pattern(model: PhotoModel, segment: EchoSegment, scale: float) -> FloatArray:
    """Return one echo's 0-to-1 brightness pattern."""
    distance = strand_distance_field(
        model, scale, echoed_parts(model, segment), _REACH, segment.offset
    )
    return np.where(distance < _REACH, np.exp(-((distance / segment.width) ** 2)), 0.0)


def echoed_parts(model: PhotoModel, segment: EchoSegment) -> tuple[StrandPart, ...]:
    """Return the fully bright parts of strokes that a segment repeats."""
    parts: list[StrandPart] = []
    for stroke in model.strokes:
        full = full_part(stroke)
        start, end = max(full.start, segment.arc_start), min(full.end, segment.arc_end)
        if segment.first_strobe <= full.strobe <= segment.last_strobe and start < end:
            parts.append(StrandPart(full.strobe, start, end))
    return tuple(parts)
