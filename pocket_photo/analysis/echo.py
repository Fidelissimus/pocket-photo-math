"""Find the echoes: faint, shifted repetitions of groups of strands."""

from dataclasses import replace

import numpy as np

from pocket_photo.arrays import BoolArray, ByteArray, FloatArray
from pocket_photo.imaging.filters import gaussian_blur, sample_bilinear
from pocket_photo.model.geometry import strand_points
from pocket_photo.model.parameters import EchoSegment, PhotoModel
from pocket_photo.rendering.echo import echo_pattern, echoed_parts
from pocket_photo.rendering.renderer import render_photo
from pocket_photo.rendering.strands import strand_distance_field

_STROBE_GROUP = 7
_ARC_SECTIONS = ((0.0, 90.0), (90.0, 400.0), (400.0, 1800.0))
_WIDTHS = (1.5, 2.5, 4.0)
_SEARCH = 26
_SHIFT_STEP = 2
_NEAREST_SHIFT = 8.0
_CLEARANCE = 7.0
_DETAIL_SIGMA = 12.0
_SQUARE = 64
_MIN_SAMPLES = 40
_MIN_PATTERN = 0.05
_MIN_IMPROVEMENT = 0.05


def find_echoes(photo: ByteArray, model: PhotoModel) -> tuple[EchoSegment, ...]:
    """Return the echoes that also improve parts of the photo not used to fit them.

    The photo is divided into a chequerboard. Position and brightness are
    fitted on one colour, and an echo is kept only if it reduces the error on
    the other colour by a clear margin.
    """
    plain = replace(model, echoes=())
    parts = tuple(stroke.part for stroke in plain.strokes)
    free = strand_distance_field(plain, 1.0, parts, _CLEARANCE) >= _CLEARANCE
    leftover = _fine_detail(photo.astype(np.float64) - render_photo(plain), free)
    rows, columns = np.indices(free.shape) // _SQUARE
    fitting = (rows + columns) % 2 == 0

    kept: list[EchoSegment] = []
    for first in range(0, len(model.motion), _STROBE_GROUP):
        last = min(first + _STROBE_GROUP, len(model.motion)) - 1
        for arc_start, arc_end in _ARC_SECTIONS:
            blank = EchoSegment(first, last, arc_start, arc_end, (0.0, 0.0), 1.0, (0.0, 0.0, 0.0))
            offset = _best_offset(plain, blank, leftover, free & fitting)
            if offset is None:
                continue
            echo = _fit_brightness(plain, replace(blank, offset=offset), leftover, free, fitting)
            if echo is not None:
                kept.append(echo)
                light = echo_pattern(plain, echo, 1.0)[..., None] * np.array(echo.levels)
                leftover -= light * free[..., None]
    return tuple(kept)


def _fine_detail(difference: FloatArray, free: BoolArray) -> FloatArray:
    """Remove broad differences, which belong to the background."""
    weight = free.astype(np.float64)
    coverage = gaussian_blur(weight, _DETAIL_SIGMA, (0, 1)) + 1e-6
    broad = gaussian_blur(difference * weight[..., None], _DETAIL_SIGMA, (0, 1))
    return (difference - broad / coverage[..., None]) * weight[..., None]


def _best_offset(
    model: PhotoModel, segment: EchoSegment, leftover: FloatArray, usable: BoolArray
) -> tuple[float, float] | None:
    """Return the shift at which the strands meet the most leftover light."""
    parts = echoed_parts(model, segment)
    if not parts:
        return None
    points = np.concatenate(
        [strand_points(model, p.strobe, np.arange(p.start, p.end, 2.0)) for p in parts]
    )
    light = leftover[..., :2].mean(axis=2)
    allowed = usable.astype(np.float64)
    shifts = range(-_SEARCH, _SEARCH + 1, _SHIFT_STEP)
    best_score = 0.0
    best: tuple[float, float] | None = None
    for dy in shifts:
        for dx in shifts:
            if np.hypot(dx, dy) < _NEAREST_SHIFT:
                continue
            x, y = points[:, 0] + dx, points[:, 1] + dy
            clear = sample_bilinear(allowed, x, y) > 0.99
            count = np.count_nonzero(clear)
            if count < _MIN_SAMPLES:
                continue
            score = float(sample_bilinear(light, x[clear], y[clear]).sum() / np.sqrt(count))
            if score > best_score:
                best_score, best = score, (float(dx), float(dy))
    return best


def _fit_brightness(
    model: PhotoModel,
    segment: EchoSegment,
    leftover: FloatArray,
    free: BoolArray,
    fitting: BoolArray,
) -> EchoSegment | None:
    """Fit width and colour, returning None if the echo fails on unseen squares."""
    best_gain = 0.0
    best: EchoSegment | None = None
    for width in _WIDTHS:
        candidate = replace(segment, width=width)
        pattern = echo_pattern(model, candidate, 1.0)
        touched = free & (pattern > _MIN_PATTERN)
        seen, unseen = touched & fitting, touched & ~fitting
        if min(np.count_nonzero(seen), np.count_nonzero(unseen)) < _MIN_SAMPLES:
            continue
        shape = pattern[seen]
        red, green, blue = (shape @ leftover[seen] / (shape @ shape)).tolist()
        levels = np.array([red, green, blue])
        before = float(np.sum(leftover[unseen] ** 2))
        after = float(np.sum((leftover[unseen] - pattern[unseen][:, None] * levels) ** 2))
        gain = float(shape @ shape * np.sum(levels**2))
        if red + green > 0 and 1.0 - after / before > _MIN_IMPROVEMENT and gain > best_gain:
            best_gain, best = gain, replace(candidate, levels=(red, green, blue))
    return best
