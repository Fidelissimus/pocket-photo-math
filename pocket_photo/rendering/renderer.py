"""Draw measured strands and glow, to check the measurements against the photo."""

import numpy as np

from pocket_photo.arrays import ByteArray
from pocket_photo.model.parameters import PhotoModel
from pocket_photo.rendering.background import render_background
from pocket_photo.rendering.echo import echo_light
from pocket_photo.rendering.strands import CEILING, render_transmission


def render_photo(model: PhotoModel, scale: float = 1.0) -> ByteArray:
    """Draw the measurements as a (height, width, 3) picture.

    Raises:
        ValueError: If ``scale`` is not positive.
    """
    if not scale > 0:
        raise ValueError("scale must be positive")
    height, width = round(model.height * scale), round(model.width * scale)
    behind = render_background(model.background_controls, height, width) + echo_light(model, scale)
    picture = CEILING - (CEILING - behind) * render_transmission(model, scale)
    recorded = np.clip(picture, 0.0, np.array(model.line_light.saturation))
    return np.rint(recorded).astype(np.uint8)
