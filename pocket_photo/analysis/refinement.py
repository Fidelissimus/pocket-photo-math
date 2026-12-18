"""Refine a traced model until its picture matches the photo's pixels."""

from dataclasses import replace

import numpy as np

from pocket_photo.analysis.background import fit_colour_field, reveal_background
from pocket_photo.analysis.strokes import (
    Scene,
    find_all_pixels,
    fit_fades,
    fit_line_light,
    fit_offsets,
    fit_saturation,
)
from pocket_photo.arrays import ByteArray, FloatArray
from pocket_photo.model.parameters import PhotoModel
from pocket_photo.rendering.background import render_background

_ROUNDS = 2
_OFFSET_PASSES = 2


def refine_model(photo: ByteArray, model: PhotoModel) -> PhotoModel:
    """Alternate between fitting line light, offsets, fades and background.

    Args:
        photo: The reference photo.
        model: Traced geometry, initial strokes and an initial background. Its
            line light is replaced.
    """
    pixels = photo.astype(np.float64)
    scene = Scene(
        photo=pixels.reshape(-1, 3),
        background=_background(model),
        model=model,
        found=find_all_pixels(model),
    )
    for round_number in range(_ROUNDS):
        light = fit_line_light(scene, skip_crossings=round_number == 0)
        scene = _updated(scene, replace(scene.model, line_light=light))
        for _ in range(_OFFSET_PASSES):
            scene = _updated(scene, replace(scene.model, strokes=fit_offsets(scene)))
        scene = _updated(scene, replace(scene.model, strokes=fit_fades(scene)))
        scene = _updated(scene, replace(scene.model, line_light=fit_saturation(scene)))
        levels, weights = reveal_background(pixels, scene.transmission().reshape(pixels.shape))
        rows, columns, _ = model.background_controls.shape
        controls = fit_colour_field(levels, weights, rows, columns)
        refreshed = replace(scene.model, background_controls=controls)
        scene = replace(scene, model=refreshed, background=_background(refreshed))
    return scene.model


def _updated(scene: Scene, model: PhotoModel) -> Scene:
    """Return the scene with a changed model and the same background."""
    return replace(scene, model=model)


def _background(model: PhotoModel) -> FloatArray:
    """Return the model's background as a flat list of pixels."""
    return render_background(model.background_controls, model.height, model.width).reshape(-1, 3)
