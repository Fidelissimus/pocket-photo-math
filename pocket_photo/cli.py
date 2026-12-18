"""Command-line interface."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from pocket_photo import formula as formulas
from pocket_photo.analysis.pipeline import AnalysisSettings, analyse_photo
from pocket_photo.errors import PocketPhotoError
from pocket_photo.evaluation.metrics import compare_images
from pocket_photo.fitting.pipeline import fit_formula
from pocket_photo.fitting.writer import write_numbers
from pocket_photo.formula import PHOTO, draw
from pocket_photo.imaging.png import read_png, write_png
from pocket_photo.model.storage import load_model, save_model

_PROJECT = Path(__file__).resolve().parent.parent
_PHOTO_FILE = _PROJECT / "photo.png"
_OUTPUT = _PROJECT / "output"
_MEASUREMENTS = _OUTPUT / "measurements.json"


def main(arguments: Sequence[str] | None = None) -> int:
    """Run one command and return the process exit code."""
    options = _build_parser().parse_args(arguments)
    try:
        if options.command == "measure":
            _measure(options.photo, options.measurements)
        elif options.command == "fit":
            _fit(options.photo, options.measurements, options.restart, options.seed)
        elif options.command == "render":
            _save(options.output, draw(PHOTO, options.scale))
        else:
            _compare(options.photo, options.output)
    except (PocketPhotoError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


def _build_parser() -> argparse.ArgumentParser:
    """Describe the available commands and options."""
    parser = argparse.ArgumentParser(
        prog="pocket_photo", description="Recreate the accidental pocket photo from formulas."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    render = commands.add_parser("render", help="draw the picture from the formulas")
    render.add_argument("--output", type=Path, default=_OUTPUT / "render.png")
    render.add_argument("--scale", type=float, default=1.0)

    compare = commands.add_parser("compare", help="measure the match against the photo")
    compare.add_argument("--photo", type=Path, default=_PHOTO_FILE)
    compare.add_argument("--output", type=Path, default=_OUTPUT / "difference.png")

    measure = commands.add_parser("measure", help="trace the lines and the glow in the photo")
    measure.add_argument("--photo", type=Path, default=_PHOTO_FILE)
    measure.add_argument("--measurements", type=Path, default=_MEASUREMENTS)

    fit = commands.add_parser("fit", help="fit the numbers in formula.py to the measurements")
    fit.add_argument("--photo", type=Path, default=_PHOTO_FILE)
    fit.add_argument("--measurements", type=Path, default=_MEASUREMENTS)
    fit.add_argument("--restart", action="store_true", help="ignore the present glow")
    fit.add_argument("--seed", type=int, default=0)
    return parser


def _save(path: Path, picture: formulas.ByteArray) -> None:
    """Write a picture and say where it is."""
    write_png(path, picture)
    print(f"saved {path}")


def _measure(photo_path: Path, measurements_path: Path) -> None:
    """Trace the photo and save what was found for ``fit``."""
    result = analyse_photo(read_png(photo_path), AnalysisSettings())
    save_model(result.model, measurements_path)
    print(f"saved {measurements_path}")
    print("line centre error by number of deformation modes:")
    for modes, error in enumerate(result.centreline_rms_by_modes):
        print(f"  {modes}: {error:6.2f} px")


def _fit(photo_path: Path, measurements_path: Path, restart: bool, seed: int) -> None:
    """Fit the formulas and write their numbers into the source file."""
    if not measurements_path.exists():
        raise PocketPhotoError(f"{measurements_path} is missing; run 'measure' first")
    start = None if restart else PHOTO
    fitted = fit_formula(read_png(photo_path), load_model(measurements_path), start, seed)
    write_numbers(fitted, Path(formulas.__file__))
    print(f"wrote {fitted.count()} numbers to {formulas.__file__}")


def _compare(photo_path: Path, output_path: Path) -> None:
    """Report similarity and save an image of the absolute difference."""
    photo, rendering = read_png(photo_path), draw(PHOTO)
    report = compare_images(photo, rendering)
    print(f"numbers used:        {PHOTO.count()}")
    print(f"mean absolute error: {report.mean_absolute_error:.2f} of 255")
    print(f"PSNR:                {report.peak_signal_to_noise_db:.2f} dB")
    print(f"SSIM:                {report.structural_similarity:.4f}")
    difference = np.abs(photo.astype(np.int16) - rendering.astype(np.int16)).astype(np.uint8)
    _save(output_path, difference)
