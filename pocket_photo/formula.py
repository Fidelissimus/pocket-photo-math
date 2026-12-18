"""Draw the pocket photo from formulas alone.

Run it as a script; it needs only NumPy and never reads the photo:

    python pocket_photo/formula.py picture.png
    python pocket_photo/formula.py picture.png --scale 2

Time t is counted in flashes (0 to 62), s is the distance along the J-shaped
lamp in pixels, and x is a place in the picture.

1. Path of the lamp's tip: the integral of its velocity.

       v(t) = v_0 + sum_i (v_i - v_i-1) S((t - t_i) / w_i)      i = 1, 2, 3
       tip(t) = start + integral of v from 0 to t        S(u) = 1 / (1 + e^-u)

2. Shape of the lamp: the integral of its direction A, a short polynomial
   in time and distance (T_n is the Chebyshev polynomial of degree n).

       A(t, s) = sum_mn a_mn T_m(t) T_n(s)              both scaled to -1 ... 1
       P(t, s) = tip(t) + integral from 0 to s of (cos A(t, u), sin A(t, u)) du

3. Light that reaches x: a sum over all flashes t_k. Each flash adds the thin
   line itself and wide, soft spots that ride on the J.

       E(x) = haze + sum_k open(t_k, x) [ line(distance from x to P(t_k, .))
                                          + sum_j colour_j spot_j(t_k, x) ]

4. The gap in the recording: ``open`` is 0 between two curved fronts, else 1.

5. Film: more light brightens ever less, up to the highest level F.

       pixel(x) = F (1 - e^-E(x))

Lines and glow share the same path, flashes and gap.
"""

import argparse
import struct
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
ByteArray = NDArray[np.uint8]

#: Last flash of the photo; the first is flash 0.
LAST_FLASH = 62.0

#: Softness of the gap's fronts in the glow, in flashes.
GLOW_FRONT = 0.5

#: Distance along the lamp, in pixels, spanned by the polynomials.
SERIES_LENGTH = 1850.0

_ARC_STEP = 5.0  # pixels between the points at which the integrals are summed
_GLOW_GRID = 8.0  # pixels; the glow has no detail finer than this
_LINE_REACH = 8.0  # pixels from its centre at which a line has no more effect
_THOUSAND = 1000.0  # the fronts are written in thousands of pixels


@dataclass(frozen=True, eq=False)
class Path2D:
    """Velocity of the lamp's tip, which changes a few times.

    Attributes:
        start: Tip position at flash 0.
        velocities: (n + 1, 2) velocities in pixels per flash.
        changes: (n, 2) time and softness, in flashes, of each change.
    """

    start: FloatArray
    velocities: FloatArray
    changes: FloatArray


@dataclass(frozen=True, eq=False)
class AngleSeries:
    """Direction of the lamp as a polynomial in time and distance.

    Attributes:
        terms: (n, 2) degrees of each term in time and along the lamp.
        amounts: (n,) size of each term in radians.
        length: Length of the lamp in pixels.
    """

    terms: NDArray[np.int64]
    amounts: FloatArray
    length: float


@dataclass(frozen=True, eq=False)
class Gap:
    """Two fronts between which flashes were not recorded.

    Each front is a flash number a + b x + c y + d x^2 + e x y + f y^2, with x
    and y in thousands of pixels.
    """

    closes: FloatArray
    reopens: FloatArray
    softness: float


@dataclass(frozen=True, eq=False)
class Line:
    """Cross-section of the glowing line at distance d from its centre.

    light(d) = core e^-(d / w)^power - rim e^-((d - rim_distance) / rim_width)^2 / 2

    The dark rim comes from the phone's sharpening. The width w changes slowly:
    log w = w0 + w1 t + w2 s + w3 t s + w4 t^2 + w5 s^2, with t and s scaled to
    run from -1 to 1.
    """

    core: FloatArray
    width: FloatArray
    power: float
    rim: FloatArray
    rim_distance: float
    rim_width: float


@dataclass(frozen=True, eq=False)
class Formula:
    """All numbers of the picture.

    Attributes:
        size: Width and height in pixels.
        path: Movement of the lamp's tip.
        angle: Shape of the lamp.
        line: Cross-section of the line.
        spots: (n, 7) glow riding on the lamp: place along it, distance beside
            it, length, width, and red, green and blue light.
        haze: Even red, green and blue light.
        film: Highest red, green and blue level.
        gap: Flashes missing from the recording, or None before it is fitted.
    """

    size: tuple[int, int]
    path: Path2D
    angle: AngleSeries
    line: Line
    spots: FloatArray
    haze: FloatArray
    film: FloatArray
    gap: Gap | None

    def count(self) -> int:
        """Return how many fitted numbers the picture uses."""
        gap = 0 if self.gap is None else self.gap.closes.size + self.gap.reopens.size + 1
        path = self.path.start.size + self.path.velocities.size + self.path.changes.size
        line = self.line.core.size + self.line.width.size + self.line.rim.size + 3
        angle = self.angle.amounts.size + 1
        return path + angle + line + gap + self.spots.size + self.haze.size + self.film.size


@dataclass(frozen=True, eq=False)
class Strands:
    """The lamp at every flash: (flashes,) times and (flashes, points) curves."""

    times: FloatArray
    x: FloatArray
    y: FloatArray
    angle: FloatArray


def flash_times() -> FloatArray:
    """Return the moments at which the lamp flashes."""
    return np.arange(LAST_FLASH + 1.0)


def tip_positions(path: Path2D, times: FloatArray) -> FloatArray:
    """Integrate the tip's velocity exactly and return (times, 2) positions."""
    steps = np.diff(path.velocities, axis=0)
    travelled = np.outer(times, path.velocities[0])
    for (moment, softness), step in zip(path.changes, steps, strict=True):
        # The integral of S(u) is ln(1 + e^u).
        since = softness * (
            np.logaddexp(0.0, (times - moment) / softness) - np.logaddexp(0.0, -moment / softness)
        )
        travelled += np.outer(since, step)
    return path.start + travelled


def angle_terms(terms: NDArray[np.int64], times: FloatArray, arc: FloatArray) -> FloatArray:
    """Return the (times, arc points, terms) value of T_m(t) T_n(s) for every term."""
    in_time = _chebyshev(2.0 * times / LAST_FLASH - 1.0, int(terms[:, 0].max()))
    along = _chebyshev(2.0 * arc / SERIES_LENGTH - 1.0, int(terms[:, 1].max()))
    return in_time[:, None, terms[:, 0]] * along[None, :, terms[:, 1]]


def trace_strands(formula: Formula, times: FloatArray) -> Strands:
    """Integrate the lamp's direction to get its curve at every flash."""
    arc = np.arange(0.0, SERIES_LENGTH + 1e-9, _ARC_STEP)
    series = formula.angle
    angle = angle_terms(series.terms, times, arc) @ series.amounts
    tip = tip_positions(formula.path, times)
    return Strands(
        times,
        tip[:, :1] + integrate(np.cos(angle), _ARC_STEP),
        tip[:, 1:] + integrate(np.sin(angle), _ARC_STEP),
        angle,
    )


def integrate(values: FloatArray, step: float) -> FloatArray:
    """Return the running integral along the second axis by the trapezium rule."""
    areas = (values[:, 1:] + values[:, :-1]) * (step / 2.0)
    return np.concatenate([np.zeros_like(values[:, :1]), np.cumsum(areas, axis=1)], axis=1)


def rise(value: FloatArray) -> FloatArray:
    """Return S(u) = 1 / (1 + e^-u)."""
    return 1.0 / (1.0 + np.exp(-np.clip(value, -50.0, 50.0)))


def shutter(
    gap: Gap, x: FloatArray, y: FloatArray, times: FloatArray, softness: float
) -> FloatArray:
    """Return how much of the flashes at ``times`` is recorded at (x, y)."""
    closes = _front(gap.closes, x, y)
    reopens = np.maximum(closes, _front(gap.reopens, x, y))
    return np.maximum(rise((closes - times) / softness), rise((times - reopens) / softness))


def spot_light(strands: Strands, spot: FloatArray, x: FloatArray, y: FloatArray) -> FloatArray:
    """Return the (flashes, pixels) light of one spot, at most 1.

    The spot is a Gaussian that sits beside the lamp and turns with it.
    """
    place = spot[0]
    beside, length, width = spot[1:4]
    angle = value_at(strands.angle, place)[:, None]
    cosine, sine = np.cos(angle), np.sin(angle)
    right = x[None, :] - value_at(strands.x, place)[:, None] + beside * sine
    down = y[None, :] - value_at(strands.y, place)[:, None] - beside * cosine
    along, across = right * cosine + down * sine, down * cosine - right * sine
    return np.exp(-0.5 * ((along / length) ** 2 + (across / width) ** 2))


def value_at(curves: FloatArray, arc: float) -> FloatArray:
    """Interpolate every strand's curve at one distance along the lamp."""
    position = min(max(arc / _ARC_STEP, 0.0), curves.shape[1] - 1.001)
    index = int(position)
    share = position - index
    return curves[:, index] * (1.0 - share) + curves[:, index + 1] * share


def glow_light(formula: Formula, strands: Strands, scale: float) -> FloatArray:
    """Return the (height, width, 3) light of the haze and all spots."""
    width, height = formula.size
    columns = np.arange(_GLOW_GRID / 2, width + _GLOW_GRID, _GLOW_GRID)
    rows = np.arange(_GLOW_GRID / 2, height + _GLOW_GRID, _GLOW_GRID)
    grid_x, grid_y = (axis.ravel() for axis in np.meshgrid(columns, rows))
    recorded = np.ones((len(strands.times), len(grid_x)))
    if formula.gap is not None:
        recorded = shutter(formula.gap, grid_x, grid_y, strands.times[:, None], GLOW_FRONT)
    light = np.tile(formula.haze, (len(grid_x), 1))
    for spot in formula.spots:
        summed = np.einsum("kx,kx->x", spot_light(strands, spot, grid_x, grid_y), recorded)
        light += summed[:, None] * spot[4:]
    field = light.reshape(len(rows), len(columns), 3)
    # The glow is smooth, so straight lines between grid points are enough.
    out_width, out_height = _output_size(formula, scale)
    field = _enlarge(field, rows, (np.arange(out_height) + 0.5) / scale)
    field = _enlarge(field.swapaxes(0, 1), columns, (np.arange(out_width) + 0.5) / scale)
    return field.swapaxes(0, 1)


def line_light(
    line: Line, distance: FloatArray, flash: float | FloatArray, arc: FloatArray, length: float
) -> FloatArray:
    """Return the (pixels, 3) light at ``distance`` from a line's centre."""
    t, s = 2.0 * flash / LAST_FLASH - 1.0, 2.0 * arc / length - 1.0
    w0, w1, w2, w3, w4, w5 = line.width
    width = np.exp(w0 + w1 * t + w2 * s + w3 * t * s + w4 * t * t + w5 * s * s)
    core = np.exp(-((distance / width) ** line.power))
    rim = np.exp(-0.5 * ((distance - line.rim_distance) / line.rim_width) ** 2)
    return core[:, None] * line.core - rim[:, None] * line.rim


def add_lines(formula: Formula, strands: Strands, scale: float, light: FloatArray) -> None:
    """Add every flash's line to ``light`` in place."""
    width, height = _output_size(formula, scale)
    flat = light.reshape(-1, 3)
    length = formula.angle.length
    knots = np.arange(strands.x.shape[1]) * _ARC_STEP
    arc = np.arange(0.0, length, 0.5 / max(1.0, scale))
    reach = int(np.ceil(_LINE_REACH * scale))
    window = np.arange(-reach, reach + 1)
    for flash, curve_x, curve_y in zip(strands.times, strands.x, strands.y, strict=True):
        x = _smooth_interpolate(arc, knots, curve_x) * scale
        y = _smooth_interpolate(arc, knots, curve_y) * scale
        near = (x > -reach) & (x < width + reach) & (y > -reach) & (y < height + reach)
        if not near.any():
            continue
        x, y, place = x[near], y[near], arc[near]
        column = np.floor(x).astype(np.int64)[:, None, None] + window[None, None, :]
        row = np.floor(y).astype(np.int64)[:, None, None] + window[None, :, None]
        # Pixel (0, 0) has its centre at (0, 0), as in the fitted photo.
        offset = 0.5 * scale - 0.5
        squared = (column - offset - x[:, None, None]) ** 2 + (row - offset - y[:, None, None]) ** 2
        inside = (
            (squared < (_LINE_REACH * scale) ** 2)
            & (column >= 0) & (column < width) & (row >= 0) & (row < height)
        )
        sample = np.broadcast_to(np.arange(len(x))[:, None, None], inside.shape)[inside]
        pixel, squared = (row * width + column)[inside], squared[inside]
        order = np.lexsort((squared, pixel))
        pixel, sample, squared = pixel[order], sample[order], squared[order]
        nearest = np.concatenate([[True], pixel[1:] != pixel[:-1]])[: len(pixel)]
        pixel, sample, squared = pixel[nearest], sample[nearest], squared[nearest]
        added = line_light(
            formula.line, np.sqrt(squared) / scale, float(flash), place[sample], length
        )
        if formula.gap is not None:
            added *= shutter(
                formula.gap, x[sample] / scale, y[sample] / scale,
                np.asarray(flash), formula.gap.softness,
            )[:, None]
        flat[pixel] += added


def draw(formula: Formula, scale: float = 1.0) -> ByteArray:
    """Return the (height, width, 3) picture.

    Raises:
        ValueError: If ``scale`` is not a positive number.
    """
    if not (np.isfinite(scale) and scale > 0):
        raise ValueError("scale must be a positive number")
    strands = trace_strands(formula, flash_times())
    light = np.ascontiguousarray(glow_light(formula, strands, scale))
    add_lines(formula, strands, scale, light)
    levels = formula.film * (1.0 - np.exp(-np.maximum(light, 0.0)))
    return np.rint(levels).astype(np.uint8)


def _chebyshev(position: FloatArray, highest: int) -> FloatArray:
    """Return T_0 to T_highest in columns, from T_n+1 = 2 u T_n - T_n-1."""
    values = [np.ones_like(position), position]
    while len(values) <= highest:
        values.append(2.0 * position * values[-1] - values[-2])
    return np.stack(values[: highest + 1], axis=-1)


def _front(numbers: FloatArray, x: FloatArray, y: FloatArray) -> FloatArray:
    """Return the flash at which a front passes (x, y)."""
    a, b, c, d, e, f = numbers
    u, v = x / _THOUSAND, y / _THOUSAND
    return a + b * u + c * v + d * u * u + e * u * v + f * v * v


def _output_size(formula: Formula, scale: float) -> tuple[int, int]:
    """Return the picture's width and height in pixels."""
    return max(1, round(formula.size[0] * scale)), max(1, round(formula.size[1] * scale))


def _enlarge(values: FloatArray, known: FloatArray, wanted: FloatArray) -> FloatArray:
    """Interpolate linearly along the first axis."""
    place = np.interp(wanted, known, np.arange(len(known)))
    lower = np.minimum(place.astype(np.int64), len(known) - 2)
    share = (place - lower)[:, None, None]
    return values[lower] * (1.0 - share) + values[lower + 1] * share


def _smooth_interpolate(wanted: FloatArray, known: FloatArray, values: FloatArray) -> FloatArray:
    """Interpolate evenly spaced values with cubic pieces (Catmull-Rom)."""
    slopes = np.gradient(values)
    place = wanted / (known[1] - known[0])
    index = np.minimum(place.astype(np.int64), len(known) - 2)
    u = place - index
    return (
        (2 * u**3 - 3 * u**2 + 1) * values[index]
        + (u**3 - 2 * u**2 + u) * slopes[index]
        + (3 * u**2 - 2 * u**3) * values[index + 1]
        + (u**3 - u**2) * slopes[index + 1]
    )


def save_png(path: Path, picture: ByteArray) -> None:
    """Write an RGB picture as a PNG file."""
    height, width, _ = picture.shape
    rows = np.hstack([np.zeros((height, 1), np.uint8), picture.reshape(height, -1)])
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    parts = ((b"IHDR", header), (b"IDAT", zlib.compress(rows.tobytes(), 9)), (b"IEND", b""))
    chunks = [
        struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        for kind, data in parts
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"".join(chunks))


def main() -> int:
    """Draw the picture named on the command line and return the exit code."""
    parser = argparse.ArgumentParser(description="Draw the pocket photo from formulas.")
    parser.add_argument("output", type=Path, help="PNG file to write")
    parser.add_argument("--scale", type=float, default=1.0, help="2 is twice the size")
    options = parser.parse_args()
    try:
        save_png(options.output, draw(PHOTO, options.scale))
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"saved {options.output}, drawn from {PHOTO.count()} numbers")
    return 0


# BEGIN NUMBERS

#: Shape of the lamp: degree in time, degree along the lamp, size in radians.
_ANGLE_TERMS = (
    (0, 0, 3.9707),
    (0, 1, 1.3084),
    (0, 2, -0.4016),
    (0, 3, 0.3181),
    (0, 5, 0.1071),
    (0, 9, -0.0354),
    (0, 10, -0.0510),
    (0, 12, 0.0351),
    (0, 13, 0.0277),
    (0, 14, 0.0195),
    (0, 15, -0.0084),
    (0, 18, -0.0183),
    (1, 0, 0.4407),
    (1, 1, 0.4758),
    (1, 2, 0.1229),
    (1, 4, 0.1862),
    (1, 7, -0.1397),
    (1, 10, 0.0548),
    (1, 12, -0.0618),
    (2, 0, -0.1862),
    (2, 3, -0.3300),
    (2, 4, -0.1635),
    (2, 5, 0.1841),
    (2, 7, 0.1676),
    (2, 8, 0.1008),
    (2, 10, -0.0424),
    (2, 11, -0.0547),
    (2, 17, 0.0078),
    (3, 1, -0.0398),
    (3, 2, 0.0868),
    (3, 3, -0.0543),
    (3, 4, 0.1398),
    (3, 6, 0.0450),
    (3, 10, 0.0401),
    (3, 15, -0.0224),
    (4, 1, -0.1143),
    (4, 5, -0.0654),
    (4, 6, 0.0600),
    (4, 7, -0.0871),
    (4, 8, 0.0374),
    (4, 11, -0.0240),
    (4, 14, 0.0504),
    (4, 18, -0.0228),
    (5, 0, 0.0538),
    (5, 2, 0.0809),
    (5, 3, -0.0370),
    (5, 5, -0.0516),
    (5, 7, -0.0668),
    (5, 8, 0.0458),
    (5, 9, -0.0470),
    (5, 14, 0.0202),
    (5, 17, 0.0151),
    (6, 0, 0.0229),
    (6, 2, 0.0503),
    (6, 4, 0.0516),
    (6, 6, 0.0301),
    (6, 8, -0.0185),
    (6, 9, -0.0229),
    (6, 10, 0.0447),
    (6, 16, -0.0181),
    (6, 17, 0.0091),
    (7, 1, 0.0170),
    (7, 2, -0.0079),
    (7, 3, 0.0147),
    (7, 7, 0.0168),
    (7, 9, 0.0305),
    (7, 10, -0.0171),
    (7, 15, 0.0276),
    (7, 16, -0.0101),
    (7, 18, 0.0187),
    (8, 1, 0.0136),
    (8, 2, -0.0133),
    (8, 3, -0.0091),
    (8, 4, -0.0112),
    (8, 7, 0.0203),
    (8, 10, -0.0327),
    (8, 11, 0.0127),
    (8, 12, -0.0157),
    (8, 15, 0.0101),
    (8, 17, 0.0099),
    (9, 0, -0.0067),
    (9, 2, 0.0057),
    (9, 4, 0.0093),
    (9, 10, 0.0091),
    (9, 11, 0.0083),
    (9, 13, 0.0061),
    (9, 16, 0.0088),
    (9, 17, -0.0197),
    (9, 18, 0.0092),
    (10, 0, -0.0038),
    (10, 2, 0.0037),
    (10, 3, 0.0037),
    (10, 6, -0.0068),
    (10, 7, -0.0037),
    (10, 9, 0.0075),
    (10, 11, -0.0066),
    (10, 12, 0.0100),
    (10, 14, -0.0065),
    (10, 17, -0.0077),
    (10, 18, 0.0107),
)

#: Glow: place along the lamp, distance beside it, length, width, red, green, blue.
_GLOW_SPOTS = (
    (0, 78, 124, 58, 0.0265, 0.0219, 0.0104),
    (8, -570, 88, 95, 0.0160, 0.0228, 0.0597),
    (14, 8, 260, 47, 0.0000, 0.0021, 0.2724),
    (94, -898, 71, 73, 0.0279, 0.0091, 0.0000),
    (228, -13, 60, 72, 0.0000, 0.0124, 0.1762),
    (240, -334, 96, 69, 0.0000, 0.0076, 0.0923),
    (246, -753, 219, 80, 0.0009, 0.0252, 0.0968),
    (251, 466, 43, 187, 0.0258, 0.0300, 0.0085),
    (282, 553, 90, 679, 0.0000, 0.0000, 0.0457),
    (299, 117, 31, 46, 0.0322, 0.0331, 0.0120),
    (331, 9, 57, 22, 0.0295, 0.0438, 0.0566),
    (525, -61, 63, 87, 0.0000, 0.0149, 0.0379),
    (562, -521, 154, 57, 0.0272, 0.0343, 0.1112),
    (591, 110, 108, 111, 0.0103, 0.0189, 0.0629),
    (775, 536, 96, 32, 0.0000, 0.0136, 0.0113),
    (824, -968, 139, 131, 0.0139, 0.0046, 0.0087),
    (846, -722, 297, 63, 0.0706, 0.0596, 0.0776),
    (865, -462, 324, 97, 0.0672, 0.0403, 0.0149),
    (985, -239, 426, 290, 0.0000, 0.0000, 0.1034),
    (989, -906, 900, 145, 0.0000, 0.0043, 0.0597),
    (1047, 512, 164, 65, 0.0342, 0.0325, 0.0678),
    (1147, 17, 188, 33, 0.0000, 0.0300, 0.0458),
    (1153, 751, 825, 109, 0.0000, 0.0096, 0.0719),
    (1421, -268, 900, 118, 0.0254, 0.0275, 0.0652),
)

#: The photo.
PHOTO = Formula(
    size=(2048, 1536),
    path=Path2D(
        start=np.array([286.3, -87.5]),
        velocities=np.array([[25.39, 43.72], [22.33, 38.46], [36.97, -12.43], [76.41, -26.45]]),
        changes=np.array([[14.57, 3.31], [32.66, 0.21], [45.01, 4.79]]),
    ),
    angle=AngleSeries(
        terms=np.array([term[:2] for term in _ANGLE_TERMS], np.int64),
        amounts=np.array([term[2] for term in _ANGLE_TERMS]),
        length=1756.0,
    ),
    line=Line(
        core=np.array([3.37, 4.46, 4.13]),
        width=np.array([0.467, -0.05, 0.045, -0.229, 0.071, 0.163]),
        power=1.58,
        rim=np.array([0.039, 0.0, 0.587]),
        rim_distance=3.50,
        rim_width=1.05,
    ),
    spots=np.array(_GLOW_SPOTS),
    haze=np.array([0.0, 0.0, 0.0]),
    film=np.array([241.0, 252.5, 254.0]),
    gap=Gap(
        closes=np.array([20.83, 15.95, -6.12, -4.16, 5.06, 2.44]),
        reopens=np.array([55.83, -14.97, -15.08, -7.5, 23.14, -0.92]),
        softness=0.12,
    ),
)

# END NUMBERS


if __name__ == "__main__":
    sys.exit(main())
