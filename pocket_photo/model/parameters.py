"""Everything measured in the photo, before formulas are fitted to it."""

from dataclasses import dataclass

import numpy as np

from pocket_photo.arrays import FloatArray
from pocket_photo.errors import ModelFormatError


@dataclass(frozen=True)
class StrandPart:
    """A stretch of one strand, from arc length ``start`` to ``end`` in pixels."""

    strobe: int
    start: float
    end: float


@dataclass(frozen=True)
class Stroke:
    """A recorded stretch of one strand, with its fading and fine position.

    Attributes:
        part: Where the stroke lies on its strand.
        fade_in: Strengths at evenly spaced points from the start, before the
            stroke reaches full strength. Empty if it starts at full strength.
        fade_out: Strengths after full strength; the last one is at the end.
        offsets: Sideways corrections in pixels at evenly spaced points.
    """

    part: StrandPart
    fade_in: tuple[float, ...]
    fade_out: tuple[float, ...]
    offsets: tuple[float, ...]


@dataclass(frozen=True, eq=False)
class LineLight:
    """The line's cross-section, which varies with flash and arc length.

    The opacity across the line is ``average + sum_r amount_r * pattern_r``.
    Every cross-section is a cubic B-spline over the line's width.

    Attributes:
        average: (across, 3) control values of the mean cross-section.
        patterns: (patterns, across, 3) control values of its variations.
        amounts: (flash controls, arc controls, patterns) B-spline surface
            giving the amount of each variation.
        saturation: Highest red, green and blue level the camera recorded.
            Overlapping strands reach it, so crossings are not pure white.
    """

    average: FloatArray
    patterns: FloatArray
    amounts: FloatArray
    saturation: tuple[float, float, float]


@dataclass(frozen=True)
class EchoSegment:
    """A faint, shifted repetition of part of a group of strands.

    Attributes:
        first_strobe: First repeated strand.
        last_strobe: Last repeated strand, included.
        arc_start: Where the repeated part starts, in pixels from the tip.
        arc_end: Where the repeated part ends.
        offset: Shift to the right and down, in pixels.
        width: Distance at which the echo has faded to 1/e.
        levels: Brightness added at its centre for red, green and blue.
    """

    first_strobe: int
    last_strobe: int
    arc_start: float
    arc_end: float
    offset: tuple[float, float]
    width: float
    levels: tuple[float, float, float]


@dataclass(frozen=True, eq=False)
class PhotoModel:
    """The measured strands, line light and glow.

    Strand k, the light as seen during strobe flash k, is the curve

        P(k, s) = motion[k] + shape_0(s) + sum_r bending[k, r] * shape_r(s)

    where every ``shape`` is a cubic B-spline along the arc length s.

    Attributes:
        width: Frame width in pixels.
        height: Frame height in pixels.
        strand_length: Arc length in pixels covered by the shape splines.
        motion: (strobes, 2) position of the light's tip at each flash.
        bending: (strobes, modes) amount of each deformation at each flash.
        shape_controls: (modes + 1, controls, 2) spline control points.
        strokes: Parts of each strand that were recorded.
        line_light: Cross-section of the glowing line.
        background_controls: (rows, columns, 3) colour field control values.
        echoes: Faint repetitions of the strands.
    """

    width: int
    height: int
    strand_length: float
    motion: FloatArray
    bending: FloatArray
    shape_controls: FloatArray
    strokes: tuple[Stroke, ...]
    line_light: LineLight
    background_controls: FloatArray
    echoes: tuple[EchoSegment, ...] = ()

    def __post_init__(self) -> None:
        """Reject inconsistent array shapes and values."""
        strobes = self.motion.shape[0]
        if self.motion.shape != (strobes, 2) or strobes == 0:
            raise ModelFormatError(f"motion has invalid shape {self.motion.shape}")
        if self.bending.ndim != 2 or self.bending.shape[0] != strobes:
            raise ModelFormatError(f"bending has invalid shape {self.bending.shape}")
        shapes = self.shape_controls
        if shapes.ndim != 3 or shapes.shape[0] != self.bending.shape[1] + 1 or shapes.shape[2] != 2:
            raise ModelFormatError(f"shape controls have invalid shape {shapes.shape}")
        if self.background_controls.ndim != 3 or self.background_controls.shape[2] != 3:
            raise ModelFormatError("background controls must be (rows, columns, 3)")
        light = self.line_light
        if light.average.ndim != 2 or light.average.shape[1] != 3:
            raise ModelFormatError("the average line cross-section must be (across, 3)")
        if light.patterns.shape[1:] != light.average.shape or light.amounts.ndim != 3:
            raise ModelFormatError("the line patterns do not fit the average cross-section")
        if not all(0 < level <= 255 for level in light.saturation):
            raise ModelFormatError("saturation levels must lie between 0 and 255")
        if light.amounts.shape[2] != len(light.patterns):
            raise ModelFormatError("every line pattern needs its own amounts")
        if min(self.width, self.height) < 1 or self.strand_length <= 0:
            raise ModelFormatError("frame size and strand length must be positive")
        if any(not 0 <= stroke.part.strobe < strobes for stroke in self.strokes):
            raise ModelFormatError("a stroke refers to a strobe that does not exist")
        if any(s.part.start >= s.part.end or not s.offsets for s in self.strokes):
            raise ModelFormatError("strokes need a positive length and at least one offset")
        if any(echo.width <= 0 for echo in self.echoes):
            raise ModelFormatError("echo widths must be positive")
        arrays = [self.motion, self.bending, shapes, self.background_controls]
        arrays += [light.average, light.patterns, light.amounts]
        for values in arrays:
            if not np.all(np.isfinite(values)):
                raise ModelFormatError("the model contains non-finite numbers")
