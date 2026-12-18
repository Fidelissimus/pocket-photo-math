"""Fit the light, position and fading of the strokes to the photo's pixels.

All fits use the same picture formula. A pixel under several strokes is

    CEILING - (CEILING - background) * (1 - opacity_1) * (1 - opacity_2) * ...

which is linear in each single stroke's opacity, so every fit is a small
least-squares problem.
"""

from dataclasses import dataclass, replace

import numpy as np

from pocket_photo.analysis.visibility import VisibleRun
from pocket_photo.arrays import FloatArray
from pocket_photo.model.geometry import (
    FADE_SPACING,
    OFFSET_SPACING,
    fade_positions,
    full_part,
    offset_at,
    strand_points,
    strength_at,
)
from pocket_photo.model.parameters import LineLight, PhotoModel, StrandPart, Stroke
from pocket_photo.model.splines import cubic_basis
from pocket_photo.rendering.strands import (
    CEILING,
    HALF_WIDTH,
    StrandPixels,
    across_basis,
    find_strand_pixels,
    flash_position,
    stroke_opacity,
)

_REACH = HALF_WIDTH + 2.0
_FADE_EXTENSION = 70.0
_FADE_INTO_RUN = 400.0
_TIP_FADE_INTO_RUN = 24.0
_TIP_ARC = 15.0

_FLASH_CONTROLS, _ARC_CONTROLS, _ACROSS_CONTROLS = 8, 12, 35
_LIGHT_STIFFNESS = 3e-3
_LIGHT_PATTERNS = 16
_PIXEL_STEP = 2

_SATURATION_LEVELS = tuple(np.arange(230.0, 255.5, 0.5).tolist())

_OFFSET_STIFFNESS = 0.1
_MAX_OFFSET = 2.0
_OUTLIER = 90.0
_FADE_STIFFNESS = 1e-3
_MAX_STRENGTH = 1.1


@dataclass(frozen=True, eq=False)
class Scene:
    """A model with everything needed to fit one stroke at a time.

    Attributes:
        photo: (pixels, 3) levels of the photo.
        background: (pixels, 3) levels behind the strokes.
        model: The current model.
        found: The pixels near each stroke. They do not depend on offsets.
    """

    photo: FloatArray
    background: FloatArray
    model: PhotoModel
    found: tuple[StrandPixels, ...]

    def transmission(self) -> FloatArray:
        """Return the (pixels, 3) share of the background left by all strokes."""
        result = np.ones_like(self.photo)
        for stroke, found in zip(self.model.strokes, self.found, strict=True):
            result[found.pixels] *= 1.0 - stroke_opacity(self.model, stroke, found)
        return result


def build_strokes(model: PhotoModel, runs: tuple[VisibleRun, ...]) -> tuple[Stroke, ...]:
    """Turn visible runs into strokes whose ends leave room for fitted fades.

    Ends inside the frame are extended. Runs on the same strand become one
    stroke: a strand that was only recorded late may still be faintly visible
    earlier, so its whole beginning is left to the fit.
    """
    strokes: list[Stroke] = []
    for strobe in sorted({run.strobe for run in runs}):
        pieces = [run for run in runs if run.strobe == strobe]
        run = max(pieces, key=lambda piece: piece.full_start)
        late = run.full_start > _TIP_ARC
        start, end = run.fade_in_start, run.fade_out_end
        ends = strand_points(model, run.strobe, np.array([run.full_start, run.full_end]))
        starts_inside, ends_inside = (
            (ends > 0) & (ends < np.array([model.width, model.height]) - 1.0)
        ).all(axis=1)
        fades_in, fades_out = late or bool(starts_inside), bool(ends_inside)
        if late:
            start = 0.0
        if fades_out:
            end = min(model.strand_length, end + _FADE_EXTENSION)
        middle = (run.full_start + run.full_end) / 2
        into_run = _FADE_INTO_RUN if late else _TIP_FADE_INTO_RUN
        rise = min(run.full_start + into_run, middle) - start
        fall = end - max(run.full_end - _FADE_INTO_RUN, middle)
        blank = Stroke(
            part=StrandPart(run.strobe, start, end),
            fade_in=(0.0,) * (int(rise // FADE_SPACING) if fades_in else 0),
            fade_out=(0.0,) * (int(fall // FADE_SPACING) if fades_out else 0),
            offsets=(0.0,) * (int(np.ceil((end - start) / OFFSET_SPACING)) + 1),
        )
        rising, falling = fade_positions(blank)
        strokes.append(
            replace(
                blank,
                fade_in=_first_strengths(rising, pieces),
                fade_out=_ramp(-falling, -run.fade_out_end, -run.full_end),
            )
        )
    return tuple(strokes)


def find_all_pixels(model: PhotoModel) -> tuple[StrandPixels, ...]:
    """Find the photo pixels near every stroke."""
    return tuple(find_strand_pixels(model, stroke.part, reach=_REACH) for stroke in model.strokes)


def fit_line_light(scene: Scene, skip_crossings: bool) -> LineLight:
    """Fit a line cross-section that varies smoothly with flash and arc length.

    The full fit is then compressed to an average and a few patterns.

    Args:
        scene: The photo and the current model.
        skip_crossings: Use only pixels near a single stroke. Needed while the
            light of the other strokes is still unknown.
    """
    model = scene.model
    fields = _FLASH_CONTROLS * _ARC_CONTROLS
    size = fields * _ACROSS_CONTROLS
    grams = [np.zeros((size, size)) for _ in range(3)]
    targets = np.zeros((size, 3))
    crowd = np.zeros(len(scene.photo), np.int64)
    for found in scene.found:
        crowd[found.pixels] += 1
    transmission = scene.transmission()
    for stroke, found in zip(model.strokes, scene.found, strict=True):
        sideways = found.sideways - offset_at(stroke, found.arc)
        others = _others(model, stroke, found, transmission)
        usable = (
            (strength_at(stroke, found.arc) > 0.99)
            & (np.abs(sideways) < HALF_WIDTH)
            & ((crowd[found.pixels] == 1) | (not skip_crossings))
            & np.all((others > 0.3) & (others < 1.3), axis=1)
        )
        used = np.flatnonzero(usable)[::_PIXEL_STEP]
        if len(used) == 0:
            continue
        flash = cubic_basis(
            np.array([flash_position(model, stroke.part.strobe)]), _FLASH_CONTROLS
        )[0]
        arc = cubic_basis(found.arc[used] / model.strand_length, _ARC_CONTROLS)
        across = across_basis(sideways[used], _ACROSS_CONTROLS)
        # One stroke has one flash position, so its share of the system is a
        # Kronecker product and only the small (arc, across) part is computed.
        design = (arc[:, :, None] * across[:, None, :]).reshape(len(used), -1)
        pixels = found.pixels[used]
        room = (CEILING - scene.background[pixels]) * others[used]
        rise = scene.photo[pixels] - (CEILING - room)
        for channel in range(3):
            scaled = design * room[:, channel, None]
            local_gram, local_target = scaled.T @ scaled, scaled.T @ rise[:, channel]
            block = design.shape[1]
            for i in np.flatnonzero(flash):
                down = slice(i * block, (i + 1) * block)
                targets[down, channel] += flash[i] * local_target
                for j in np.flatnonzero(flash):
                    right = slice(j * block, (j + 1) * block)
                    grams[channel][down, right] += flash[i] * flash[j] * local_gram

    unevenness = np.kron(_steps(_FLASH_CONTROLS), np.eye(_ARC_CONTROLS)) + np.kron(
        np.eye(_FLASH_CONTROLS), _steps(_ARC_CONTROLS)
    )
    stiffness = np.kron(unevenness, np.eye(_ACROSS_CONTROLS)) + 1e-4 * np.eye(size)
    profiles = np.empty((fields, _ACROSS_CONTROLS, 3))
    for channel, gram in enumerate(grams):
        weight = _LIGHT_STIFFNESS * float(np.trace(gram)) / size
        solution = np.linalg.solve(gram + weight * stiffness, targets[:, channel])
        profiles[..., channel] = solution.reshape(fields, _ACROSS_CONTROLS)
    return _compress(profiles, model.line_light.saturation)


def fit_saturation(scene: Scene) -> LineLight:
    """Find the level at which each channel of the photo stops getting brighter."""
    unlimited = CEILING - (CEILING - scene.background) * scene.transmission()
    red, green, blue = (
        min(
            _SATURATION_LEVELS,
            key=lambda level: float(
                np.sum((np.minimum(unlimited[:, channel], level) - scene.photo[:, channel]) ** 2)
            ),
        )
        for channel in range(3)
    )
    return replace(scene.model.line_light, saturation=(red, green, blue))


def fit_offsets(scene: Scene) -> tuple[Stroke, ...]:
    """Move every stroke sideways to where the photo shows it."""
    model = scene.model
    transmission = scene.transmission()
    strokes: list[Stroke] = []
    for stroke, found in zip(model.strokes, scene.found, strict=True):
        others = _others(model, stroke, found, transmission)
        room = (CEILING - scene.background[found.pixels]) * others
        opacity = stroke_opacity(model, stroke, found)
        error = scene.photo[found.pixels] - np.clip(CEILING - room * (1.0 - opacity), 0, model.line_light.saturation)
        ahead = stroke_opacity(model, _moved(stroke, 0.25), found)
        behind = stroke_opacity(model, _moved(stroke, -0.25), found)
        effect = room * (ahead - behind) / 0.5 * (np.abs(error) < _OUTLIER)
        count = len(stroke.offsets)
        knots = stroke.part.start + OFFSET_SPACING * np.arange(count)
        hats = _hats(found.arc, knots)
        gram = hats.T @ (hats * np.sum(effect**2, axis=1)[:, None])
        strong = np.diag(gram)[np.diag(gram) > 0]
        if len(strong) == 0:
            strokes.append(stroke)
            continue
        weight = _OFFSET_STIFFNESS * float(np.median(strong))
        bend = np.diff(np.eye(count), 2, axis=0) if count > 2 else np.zeros((1, count))
        system = gram + weight * (bend.T @ bend + 0.01 * np.eye(count))
        change = np.linalg.solve(system, hats.T @ np.sum(effect * error, axis=1))
        offsets = np.clip(np.array(stroke.offsets) + change, -_MAX_OFFSET, _MAX_OFFSET)
        strokes.append(replace(stroke, offsets=tuple(offsets.tolist())))
    return tuple(strokes)


def fit_fades(scene: Scene) -> tuple[Stroke, ...]:
    """Fit how strongly each stroke shines near ends that lie inside the frame."""
    model = scene.model
    transmission = scene.transmission()
    strokes: list[Stroke] = []
    for stroke, found in zip(model.strokes, scene.found, strict=True):
        rising, falling = fade_positions(stroke)
        if len(rising) + len(falling) == 0:
            strokes.append(stroke)
            continue
        others = _others(model, stroke, found, transmission)
        room = (CEILING - scene.background[found.pixels]) * others
        steady = replace(stroke, fade_in=(), fade_out=())
        effect = room * stroke_opacity(model, steady, found)
        full = full_part(stroke)
        knots = np.concatenate([rising, [full.start, full.end], falling])
        hats = _hats(found.arc, knots)
        fixed = np.zeros(len(knots), np.bool_)
        fixed[len(rising) : len(rising) + 2] = True
        error = scene.photo[found.pixels] - (CEILING - room)
        error = error - effect * hats[:, fixed].sum(axis=1)[:, None]
        free = hats[:, ~fixed]
        gram = free.T @ (free * np.sum(effect**2, axis=1)[:, None])
        weight = _FADE_STIFFNESS * float(np.diag(gram).max()) + 1e-6
        strengths = np.linalg.solve(
            gram + weight * np.eye(len(gram)), free.T @ np.sum(effect * error, axis=1)
        )
        values = np.clip(strengths, 0.0, _MAX_STRENGTH).tolist()
        strokes.append(
            replace(
                stroke,
                fade_in=tuple(values[: len(rising)]),
                fade_out=tuple(values[len(rising) :]),
            )
        )
    return tuple(strokes)


def _others(
    model: PhotoModel, stroke: Stroke, found: StrandPixels, transmission: FloatArray
) -> FloatArray:
    """Return the transmission of all other strokes at one stroke's pixels."""
    own = 1.0 - stroke_opacity(model, stroke, found)
    return transmission[found.pixels] / np.where(np.abs(own) < 0.05, 0.05, own)


def _compress(profiles: FloatArray, saturation: tuple[float, float, float]) -> LineLight:
    """Reduce (fields, across, 3) profiles to an average and its main variations."""
    average = profiles.mean(axis=0)
    varying = (profiles - average).reshape(len(profiles), -1)
    amounts, sizes, patterns = np.linalg.svd(varying, full_matrices=False)
    kept = slice(_LIGHT_PATTERNS)
    return LineLight(
        average=average,
        patterns=patterns[kept].reshape(_LIGHT_PATTERNS, *average.shape),
        amounts=(amounts[:, kept] * sizes[kept]).reshape(_FLASH_CONTROLS, _ARC_CONTROLS, -1),
        saturation=saturation,
    )


def _moved(stroke: Stroke, distance: float) -> Stroke:
    """Return the stroke shifted sideways by ``distance`` pixels."""
    return replace(stroke, offsets=tuple(offset + distance for offset in stroke.offsets))


def _first_strengths(positions: FloatArray, runs: list[VisibleRun]) -> tuple[float, ...]:
    """Return the strengths suggested by the runs, zero where none was found."""
    strengths = np.zeros(len(positions))
    for run in runs:
        rise = np.array(_ramp(positions, run.fade_in_start, run.full_start))
        fall = np.array(_ramp(-positions, -run.fade_out_end, -run.full_end))
        strengths = np.maximum(strengths, np.minimum(rise, fall))
    return tuple(strengths.tolist())


def _ramp(positions: FloatArray, dark: float, bright: float) -> tuple[float, ...]:
    """Return strengths rising from 0 at ``dark`` to 1 at ``bright``."""
    values = np.clip((positions - dark) / max(bright - dark, 1e-6), 0.0, 1.0)
    return tuple(values.tolist())


def _hats(positions: FloatArray, knots: FloatArray) -> FloatArray:
    """Return the matrix of linear interpolation between ``knots``."""
    return np.stack(
        [np.interp(positions, knots, unit) for unit in np.eye(len(knots))], axis=1
    )


def _steps(count: int) -> FloatArray:
    """Return the penalty matrix for differences between neighbours."""
    step = np.diff(np.eye(count), axis=0)
    return step.T @ step
