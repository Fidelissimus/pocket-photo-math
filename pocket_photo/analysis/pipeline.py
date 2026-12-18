"""Run all measurements of the reference photo."""

from dataclasses import dataclass, replace

import numpy as np

from pocket_photo.analysis.background import fit_colour_field
from pocket_photo.analysis.curves import SPACING, arc_lengths, tangents_and_normals
from pocket_photo.analysis.echo import find_echoes
from pocket_photo.analysis.factorization import StrandFamily, factorize
from pocket_photo.analysis.layers import separate_layers
from pocket_photo.analysis.refinement import refine_model
from pocket_photo.analysis.strokes import build_strokes
from pocket_photo.analysis.tracing import measure_ridge, trace_strands
from pocket_photo.analysis.visibility import (
    VisibleRun,
    find_seen_points,
    find_visible_runs,
    measure_strand_opacity,
)
from pocket_photo.arrays import BoolArray, ByteArray, FloatArray
from pocket_photo.errors import AnalysisError
from pocket_photo.model.parameters import LineLight, PhotoModel

#: Size of the photo the hand-read observations refer to.
REFERENCE_SHAPE = (1536, 2048, 3)

_RESIDUAL_SEARCH = 4.0
_RUN_STEP = 1.0
_EDGE_MARGIN = 6.0
_EDGE_EXTENSION = 24.0


@dataclass(frozen=True)
class AnalysisSettings:
    """How many numbers the model may spend on each part."""

    deformation_modes: int = 12
    shape_controls: int = 40
    background_rows: int = 108
    background_columns: int = 144


@dataclass(frozen=True)
class AnalysisResult:
    """A fitted model and its geometric error on the recorded strand points.

    Attributes:
        model: The fitted photo model.
        centreline_rms_by_modes: RMS sideways distance in pixels between the
            photo's lines and families with 0, 1, 2, ... deformation modes.
    """

    model: PhotoModel
    centreline_rms_by_modes: tuple[float, ...]


def analyse_photo(photo: ByteArray, settings: AnalysisSettings) -> AnalysisResult:
    """Fit a photo model to the reference photo.

    Raises:
        AnalysisError: If the image is not the reference photo's size.
    """
    if photo.shape != REFERENCE_SHAPE:
        raise AnalysisError(f"expected an image of shape {REFERENCE_SHAPE}, got {photo.shape}")
    layers = separate_layers(photo)
    strands = trace_strands(layers.opacity)
    seen = find_seen_points(layers.opacity, strands, SPACING)

    families = [
        factorize(strands, seen, modes, settings.shape_controls)
        for modes in range(settings.deformation_modes + 1)
    ]
    errors = tuple(
        _centreline_rms(layers.opacity, strands, family.curves(), seen) for family in families
    )
    family = families[-1]
    runs = _find_all_runs(layers.opacity, family)
    between_lines = np.repeat(~layers.line_mask[..., None], 3, axis=2).astype(np.float64)
    height, width, _ = photo.shape
    model = PhotoModel(
        width=width,
        height=height,
        strand_length=float(arc_lengths()[-1]),
        motion=family.motion,
        bending=family.bending,
        shape_controls=family.shape_controls,
        strokes=(),
        line_light=_no_light(),
        background_controls=fit_colour_field(
            photo.astype(np.float64),
            between_lines,
            settings.background_rows,
            settings.background_columns,
        ),
    )
    model = refine_model(photo, replace(model, strokes=build_strokes(model, runs)))
    model = replace(model, echoes=find_echoes(photo, model))
    return AnalysisResult(model, errors)


def _no_light() -> LineLight:
    """Return a line that does not shine, the starting point of the refinement."""
    return LineLight(np.zeros((4, 3)), np.zeros((0, 4, 3)), np.zeros((4, 4, 0)), (255.0,) * 3)


def _find_all_runs(opacity: FloatArray, family: StrandFamily) -> tuple[VisibleRun, ...]:
    """Find the visible runs of every strand at one-pixel resolution."""
    positions = np.arange(0.0, arc_lengths()[-1] + _RUN_STEP / 2, _RUN_STEP)
    return tuple(
        _continue_past_frame(run, positions, curve, opacity.shape)
        for strobe, curve in enumerate(family.curves(positions))
        for run in find_visible_runs(
            strobe, positions, measure_strand_opacity(opacity, curve, _RUN_STEP)
        )
    )


def _continue_past_frame(
    run: VisibleRun, positions: FloatArray, curve: FloatArray, shape: tuple[int, ...]
) -> VisibleRun:
    """Extend run ends that were only cut off by the edge of the frame."""
    limits = np.array([shape[1], shape[0]]) - 1.0

    def at_edge(position: float) -> bool:
        x_y = np.array([np.interp(position, positions, curve[:, axis]) for axis in (0, 1)])
        return bool(np.min(np.minimum(x_y, limits - x_y)) < _EDGE_MARGIN)

    if at_edge(run.full_start):
        start = max(0.0, run.full_start - _EDGE_EXTENSION)
        run = replace(run, fade_in_start=start, full_start=start)
    if at_edge(run.full_end):
        end = min(float(positions[-1]), run.full_end + _EDGE_EXTENSION)
        run = replace(run, full_end=end, fade_out_end=end)
    return run


def _centreline_rms(
    opacity: FloatArray, traced: FloatArray, reduced: FloatArray, seen: BoolArray
) -> float:
    """Return the RMS sideways distance between reduced strands and the photo's lines.

    Each reduced point is compared with the nearest point of its traced strand,
    whose own remaining offset from the photo's ridge is included.
    """
    squares: list[FloatArray] = []
    for true_curve, curve, mask in zip(traced, reduced, seen, strict=True):
        if not np.any(mask):
            continue
        gaps = curve[mask][:, None] - true_curve[None]
        nearest = np.argmin(np.sum(gaps**2, axis=2), axis=1)
        _, normal = tangents_and_normals(true_curve)
        ridge, _, _ = measure_ridge(opacity, true_curve, _RESIDUAL_SEARCH)
        sideways = np.sum((curve[mask] - true_curve[nearest]) * normal[nearest], axis=1)
        squares.append((sideways - ridge[nearest]) ** 2)
    return float(np.sqrt(np.mean(np.concatenate(squares))))
