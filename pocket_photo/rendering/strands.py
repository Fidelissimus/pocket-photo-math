"""Work out where strands lie in the picture and how strongly they light it."""

from dataclasses import dataclass

import numpy as np

from pocket_photo.arrays import FloatArray, IndexArray
from pocket_photo.model.geometry import offset_at, strand_points, strength_at
from pocket_photo.model.parameters import LineLight, PhotoModel, StrandPart, Stroke
from pocket_photo.model.splines import cubic_basis

#: Distance in model pixels from a strand's centre at which its light ends.
HALF_WIDTH = 8.0

#: Level that full line light tends to. It lies above white because the lamp
#: overexposed the photo; the finished picture is clipped to white.
CEILING = 300.0

_SAMPLE_SPACING = 0.5


@dataclass(frozen=True, eq=False)
class StrandPixels:
    """The output pixels near one part of a strand.

    Attributes:
        pixels: Flat indices into the output image, each at most once.
        sideways: Signed distance from the strand in model pixels. Beyond an
            end of the part, it is the distance to that end.
        arc: Arc length of the nearest strand point.
    """

    pixels: IndexArray
    sideways: FloatArray
    arc: FloatArray


def find_strand_pixels(
    model: PhotoModel,
    part: StrandPart,
    scale: float = 1.0,
    reach: float = HALF_WIDTH,
    shift: tuple[float, float] = (0.0, 0.0),
) -> StrandPixels:
    """Find every output pixel within ``reach`` model pixels of a strand part.

    Args:
        model: Supplies the strand geometry and frame size.
        part: The part of a strand to look at.
        scale: Output size relative to the model's frame.
        reach: Largest distance to include, in model pixels.
        shift: Displacement of the strand to the right and down, in model pixels.
    """
    height, width = round(model.height * scale), round(model.width * scale)
    count = max(2, int(np.ceil((part.end - part.start) * scale / _SAMPLE_SPACING)) + 1)
    arc = np.linspace(part.start, part.end, count)
    spacing = (part.end - part.start) / (count - 1)
    placed = strand_points(model, part.strobe, arc) + np.array(shift)
    tangent = np.gradient(placed, axis=0)
    tangent /= np.maximum(np.hypot(tangent[:, 0], tangent[:, 1]), 1e-9)[:, None]
    # Pixel centres keep their position under scaling: (p + 0.5) * scale - 0.5.
    centres = (placed + 0.5) * scale - 0.5

    radius = int(np.ceil(reach * scale))
    window = np.arange(-radius, radius + 1)
    near = np.all((centres > -radius) & (centres < np.array([width, height]) + radius), axis=1)
    centres, tangent, arc = centres[near], tangent[near], arc[near]
    columns = np.rint(centres[:, 0]).astype(np.int64)[:, None] + window
    rows = np.rint(centres[:, 1]).astype(np.int64)[:, None] + window
    dx = ((columns - centres[:, :1]) / scale)[:, None, :]
    dy = ((rows - centres[:, 1:]) / scale)[:, :, None]
    squared = dx**2 + dy**2
    inside = (
        ((columns >= 0) & (columns < width))[:, None, :]
        & ((rows >= 0) & (rows < height))[:, :, None]
        & (squared < (reach + spacing) ** 2)
    )
    samples = np.broadcast_to(np.arange(len(centres))[:, None, None], inside.shape)[inside]
    pixels = (rows[:, :, None] * width + columns[:, None, :])[inside]

    # Keep only the nearest strand sample for each pixel.
    order = np.lexsort((squared[inside], pixels))
    first = np.concatenate([[True], np.diff(pixels[order]) > 0])[: len(order)]
    chosen = order[first]
    pixels, samples = pixels[chosen], samples[chosen]

    right = (pixels % width - centres[samples, 0]) / scale
    down = (pixels // width - centres[samples, 1]) / scale
    along = right * tangent[samples, 0] + down * tangent[samples, 1]
    across = down * tangent[samples, 0] - right * tangent[samples, 1]
    beyond = np.maximum(np.abs(along) - spacing, 0.0)
    sideways = np.where(across < 0, -1.0, 1.0) * np.hypot(across, beyond)
    kept = np.abs(sideways) < reach
    nearest = np.clip(arc[samples] + along, part.start, part.end)
    return StrandPixels(pixels[kept], sideways[kept], nearest[kept])


def strand_distance_field(
    model: PhotoModel,
    scale: float,
    parts: tuple[StrandPart, ...],
    reach: float,
    shift: tuple[float, float] = (0.0, 0.0),
) -> FloatArray:
    """Return each output pixel's distance to the nearest part, at most ``reach``."""
    height, width = round(model.height * scale), round(model.width * scale)
    field = np.full(height * width, reach)
    for part in parts:
        found = find_strand_pixels(model, part, scale, reach, shift)
        field[found.pixels] = np.minimum(field[found.pixels], np.abs(found.sideways))
    return field.reshape(height, width)


def line_opacity(
    light: LineLight, flash_position: float, arc_position: FloatArray, sideways: FloatArray
) -> FloatArray:
    """Return how far each channel moves towards ``CEILING`` across a line.

    Args:
        light: The line's cross-section.
        flash_position: Place in the sequence of flashes, from 0 to 1.
        arc_position: Place along the strand for each pixel, from 0 to 1.
        sideways: Signed distance from the line's centre for each pixel.

    Returns:
        (pixels, 3) opacities. Negative values darken, as beside a line.
    """
    flash_count, arc_count, _ = light.amounts.shape
    flash = cubic_basis(np.array([flash_position]), flash_count)[0]
    amounts = cubic_basis(arc_position, arc_count) @ np.tensordot(flash, light.amounts, axes=1)
    across = across_basis(sideways, len(light.average))
    opacity = across @ light.average
    for pattern, amount in zip(light.patterns, amounts.T, strict=True):
        opacity += amount[:, None] * (across @ pattern)
    return np.where((np.abs(sideways) < HALF_WIDTH)[:, None], opacity, 0.0)


def across_basis(sideways: FloatArray, count: int) -> FloatArray:
    """Return the spline matrix over the line's width."""
    return cubic_basis((sideways + HALF_WIDTH) / (2.0 * HALF_WIDTH), count)


def stroke_opacity(model: PhotoModel, stroke: Stroke, found: StrandPixels) -> FloatArray:
    """Return a stroke's (pixels, 3) opacity, including its offset and fading."""
    opacity = line_opacity(
        model.line_light,
        flash_position(model, stroke.part.strobe),
        found.arc / model.strand_length,
        found.sideways - offset_at(stroke, found.arc),
    )
    return opacity * strength_at(stroke, found.arc)[:, None]


def flash_position(model: PhotoModel, strobe: int) -> float:
    """Return a flash's place in the sequence, from 0 to 1."""
    return (strobe + 0.5) / len(model.motion)


def render_transmission(model: PhotoModel, scale: float) -> FloatArray:
    """Return the (height, width, 3) share of the background left by the strands.

    Each strand covers part of what the earlier ones left uncovered, so
    crossings brighten without adding up twice.
    """
    height, width = round(model.height * scale), round(model.width * scale)
    transmission = np.ones((height * width, 3))
    for stroke in model.strokes:
        found = find_strand_pixels(model, stroke.part, scale)
        transmission[found.pixels] *= 1.0 - stroke_opacity(model, stroke, found)
    return transmission.reshape(height, width, 3)
