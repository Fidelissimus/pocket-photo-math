"""Fit the cross-section of the glowing line to the photo's pixels."""

import numpy as np

from pocket_photo.arrays import ByteArray, FloatArray
from pocket_photo.fitting.solver import minimise, numerical_slopes
from pocket_photo.formula import Line, line_light
from pocket_photo.model.geometry import full_part, offset_at
from pocket_photo.model.parameters import PhotoModel
from pocket_photo.rendering.strands import find_strand_pixels

_REACH = 8.0
_END_MARGIN = 15.0
_SAMPLES = 60_000
_ROUNDS, _TOLERANCE = 80, 1e-6
_SLOPE_STEP = 1e-4
_BRIGHTEST_SHARE = 0.985  # of the film's highest level that a glow may reach

#: Core colour, six width numbers, power, rim colour, rim distance and width.
_GUESS = (3.0, 4.0, 4.0, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5, 0.02, 0.02, 0.4, 4.0, 1.0)
_LOWEST = (1.0, 1.0, 1.0, *[-2.0] * 6, 0.8, 0.0, 0.0, 0.0, 3.5, 0.6)
_HIGHEST = (6.0, 6.0, 6.0, *[2.0] * 6, 4.0, 2.0, 2.0, 2.0, 5.5, 1.6)


def fit_line(
    photo: ByteArray, glow: FloatArray, model: PhotoModel, film: FloatArray
) -> Line:
    """Fit the line's light where strands do not cross.

    Args:
        photo: The photo.
        glow: (height, width, 3) measured glow behind the lines.
        model: The measured strands.
        film: Highest red, green and blue level.
    """
    covered = np.zeros(photo.shape[0] * photo.shape[1], np.int64)
    pixels, distances, flashes, arcs = [], [], [], []
    for stroke in model.strokes:
        found = find_strand_pixels(model, stroke.part, reach=_REACH)
        covered[found.pixels] += 1
        full = full_part(stroke)
        inner = (found.arc > full.start + _END_MARGIN) & (found.arc < full.end - _END_MARGIN)
        pixels.append(found.pixels[inner])
        distances.append(np.abs(found.sideways[inner] - offset_at(stroke, found.arc[inner])))
        flashes.append(np.full(int(inner.sum()), float(stroke.part.strobe)))
        arcs.append(found.arc[inner])
    pixel, distance, flash, arc = (
        np.concatenate(parts) for parts in (pixels, distances, flashes, arcs)
    )
    alone = np.flatnonzero(covered[pixel] == 1)
    chosen = np.random.default_rng(0).choice(alone, min(_SAMPLES, len(alone)), replace=False)
    wanted = photo.reshape(-1, 3)[pixel[chosen]].astype(np.float64)
    behind = np.clip(glow.reshape(-1, 3)[pixel[chosen]] / film, 0.0, _BRIGHTEST_SHARE)
    light_behind = -np.log(1.0 - behind)
    distance, flash, arc = distance[chosen], flash[chosen], arc[chosen]

    def residuals(values: FloatArray) -> FloatArray:
        added = line_light(_as_line(values), distance, flash, arc, model.strand_length)
        levels = film * (1.0 - np.exp(-np.maximum(light_behind + added, 0.0)))
        return np.asarray((levels - wanted).ravel())

    limits = (np.array(_LOWEST), np.array(_HIGHEST))
    slopes = numerical_slopes(residuals, np.full(len(_GUESS), _SLOPE_STEP))
    return _as_line(
        minimise(residuals, slopes, np.array(_GUESS), limits, _ROUNDS, _TOLERANCE).values
    )


def _as_line(values: FloatArray) -> Line:
    """Give the fifteen numbers their meaning."""
    return Line(
        core=values[:3],
        width=values[3:9],
        power=float(values[9]),
        rim=values[10:13],
        rim_distance=float(values[13]),
        rim_width=float(values[14]),
    )
