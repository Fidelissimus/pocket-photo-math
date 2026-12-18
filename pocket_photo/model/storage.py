"""Save measurements as JSON and load them again."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from pocket_photo.errors import ModelFormatError
from pocket_photo.model.parameters import (
    EchoSegment,
    LineLight,
    PhotoModel,
    StrandPart,
    Stroke,
)


def save_model(model: PhotoModel, path: Path) -> None:
    """Write ``model`` to ``path`` as JSON, creating parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(encode_model(model)), encoding="utf-8")


def encode_model(model: PhotoModel) -> dict[str, Any]:
    """Convert a model to JSON values, rounded to the precision that matters."""
    return {
        "width": model.width,
        "height": model.height,
        "strand_length": model.strand_length,
        "motion": np.round(model.motion, 2).tolist(),
        "bending": np.round(model.bending, 5).tolist(),
        "shape_controls": np.round(model.shape_controls, 2).tolist(),
        "strokes": [_encode_stroke(stroke) for stroke in model.strokes],
        "line_light": {
            "average": np.round(model.line_light.average, 4).tolist(),
            "patterns": np.round(model.line_light.patterns, 4).tolist(),
            "amounts": np.round(model.line_light.amounts, 4).tolist(),
            "saturation": list(model.line_light.saturation),
        },
        "background_controls": np.round(model.background_controls, 1).tolist(),
        "echoes": [asdict(echo) for echo in model.echoes],
    }


def load_model(path: Path) -> PhotoModel:
    """Read a model written by :func:`save_model`.

    Raises:
        ModelFormatError: If the file is not a valid model.
        OSError: If the file cannot be read.
    """
    try:
        document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        red, green, blue = document["line_light"]["saturation"]
        return PhotoModel(
            width=int(document["width"]),
            height=int(document["height"]),
            strand_length=float(document["strand_length"]),
            motion=np.array(document["motion"], np.float64),
            bending=np.array(document["bending"], np.float64),
            shape_controls=np.array(document["shape_controls"], np.float64),
            strokes=tuple(_decode_stroke(stroke) for stroke in document["strokes"]),
            line_light=LineLight(
                average=np.array(document["line_light"]["average"], np.float64),
                patterns=np.array(document["line_light"]["patterns"], np.float64),
                amounts=np.array(document["line_light"]["amounts"], np.float64),
                saturation=(red, green, blue),
            ),
            background_controls=np.array(document["background_controls"], np.float64),
            echoes=tuple(_decode_echo(echo) for echo in document["echoes"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ModelFormatError(f"{path} is not a valid photo model: {error}") from error


def _encode_stroke(stroke: Stroke) -> dict[str, Any]:
    """Convert a stroke to JSON values."""
    return {
        "strobe": stroke.part.strobe,
        "start": round(stroke.part.start, 1),
        "end": round(stroke.part.end, 1),
        "fade_in": np.round(stroke.fade_in, 2).tolist(),
        "fade_out": np.round(stroke.fade_out, 2).tolist(),
        "offsets": np.round(stroke.offsets, 2).tolist(),
    }


def _decode_stroke(document: dict[str, Any]) -> Stroke:
    """Rebuild a stroke from JSON values."""
    return Stroke(
        part=StrandPart(int(document["strobe"]), document["start"], document["end"]),
        fade_in=tuple(document["fade_in"]),
        fade_out=tuple(document["fade_out"]),
        offsets=tuple(document["offsets"]),
    )


def _decode_echo(document: dict[str, Any]) -> EchoSegment:
    """Rebuild an echo from JSON values."""
    values = dict(document)
    right, down = values.pop("offset")
    red, green, blue = values.pop("levels")
    return EchoSegment(offset=(right, down), levels=(red, green, blue), **values)
