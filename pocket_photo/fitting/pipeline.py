"""Go from measurements of the photo to the numbers of the formulas."""

from dataclasses import replace

import numpy as np

from pocket_photo.arrays import ByteArray, FloatArray
from pocket_photo.fitting.curves import fit_curves
from pocket_photo.fitting.glow import GLOW_SPACING, fit_glow, random_spots
from pocket_photo.fitting.line import fit_line
from pocket_photo.fitting.targets import curve_targets, end_targets
from pocket_photo.formula import SERIES_LENGTH, Formula, flash_times, trace_strands
from pocket_photo.model.parameters import PhotoModel
from pocket_photo.rendering.background import render_background

_ARC_SPACING = 5.0


def fit_formula(
    photo: ByteArray,
    measured: PhotoModel,
    start: Formula | None = None,
    seed: int = 0,
    terms: int = 100,
    spots: int = 24,
    swaps: int = 12,
) -> Formula:
    """Fit all numbers of the formulas.

    Args:
        photo: The photo.
        measured: Strands, line ends and glow measured in it.
        start: Formula whose glow to improve, or None to start from random spots.
        seed: Selects the random numbers.
        terms: Number of terms that describe the lamp's shape.
        spots: Number of random light spots, if there is no ``start``.
        swaps: How often to try replacing the least useful spot.
    """
    random = np.random.default_rng(seed)
    film = np.array(measured.line_light.saturation)
    curves = fit_curves(
        curve_targets(measured, np.arange(0.0, SERIES_LENGTH + 1e-9, _ARC_SPACING)),
        measured.strand_length,
        terms,
    )
    glow = render_background(measured.background_controls, measured.height, measured.width)
    blank = np.zeros(3)
    formula = Formula(
        size=(measured.width, measured.height),
        path=curves.path,
        angle=curves.angle,
        line=fit_line(photo, glow, measured, film),
        spots=np.zeros((0, 7)),
        haze=blank,
        film=film,
        gap=None,
    )
    if start is None:
        formula = random_spots(formula, spots, random)
    else:
        formula = replace(formula, spots=start.spots, haze=start.haze, gap=start.gap)
    strands = trace_strands(formula, flash_times())
    fitted = fit_glow(
        formula, strands, _block_means(glow), end_targets(measured), swaps, random
    )
    return replace(formula, spots=fitted.spots, haze=fitted.haze, gap=fitted.gap)


def _block_means(glow: FloatArray) -> FloatArray:
    """Average the glow over squares of ``GLOW_SPACING`` pixels."""
    rows, columns = (size // GLOW_SPACING for size in glow.shape[:2])
    trimmed = glow[: rows * GLOW_SPACING, : columns * GLOW_SPACING]
    blocks = trimmed.reshape(rows, GLOW_SPACING, columns, GLOW_SPACING, 3)
    return np.asarray(blocks.mean(axis=(1, 3)))
