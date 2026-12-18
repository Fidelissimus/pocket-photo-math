"""Separate the photo into its smooth background and its bright lines."""

from dataclasses import dataclass

import numpy as np

from pocket_photo.arrays import BoolArray, ByteArray, FloatArray
from pocket_photo.imaging.filters import dilate, gaussian_blur

_GREEN = 1
_WHITE = 255.0
_COARSE_SIGMA = 14.0
_FILL_SIGMA = 8.0
_LINE_THRESHOLD = 9.0
_LINE_MARGIN = 4
_MASK_PASSES = 3


@dataclass(frozen=True, eq=False)
class PhotoLayers:
    """The photo split into background, line mask and line opacity.

    Attributes:
        background: (height, width, 3) photo with the lines filled in smoothly.
        line_mask: True where a line or its glow covers the background.
        opacity: Line opacity from the green channel, where lines contrast most.
    """

    background: FloatArray
    line_mask: BoolArray
    opacity: FloatArray


def separate_layers(photo: ByteArray) -> PhotoLayers:
    """Split ``photo`` into background and lines."""
    pixels = photo.astype(np.float64)
    green = pixels[..., _GREEN]
    mask = np.zeros(green.shape, np.bool_)
    for _ in range(_MASK_PASSES):  # each pass removes line light that leaked into the estimate
        estimate = _blur_unmasked(green, mask, _COARSE_SIGMA)
        mask = green - estimate > _LINE_THRESHOLD
    mask = dilate(mask, _LINE_MARGIN)
    filled = np.stack([_blur_unmasked(pixels[..., c], mask, _FILL_SIGMA) for c in range(3)], axis=-1)
    background = np.where(mask[..., None], filled, pixels)
    smooth_green = gaussian_blur(background[..., _GREEN], 2.0, (0, 1))
    opacity = np.clip((green - smooth_green) / (_WHITE - smooth_green), 0.0, 1.0)
    return PhotoLayers(background, mask, opacity)


def _blur_unmasked(values: FloatArray, mask: BoolArray, sigma: float) -> FloatArray:
    """Blur ``values`` while ignoring masked pixels."""
    weight = np.where(mask, 1e-6, 1.0)
    return gaussian_blur(values * weight, sigma, (0, 1)) / gaussian_blur(weight, sigma, (0, 1))
