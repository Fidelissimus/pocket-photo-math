"""Find which parts of each strand the camera recorded."""

from dataclasses import dataclass

import numpy as np

from pocket_photo.analysis.curves import tangents_and_normals
from pocket_photo.arrays import BoolArray, FloatArray
from pocket_photo.imaging.filters import sample_bilinear

#: A strand counts as seen above _FAINT and as fully bright above _FULL.
_FAINT = 0.2
_FULL = 0.7
_FADE_EXTENSION = 16.0 / 7.0  # full fade length relative to the part above _FAINT
_MAX_TAIL = 60.0
_MIN_FULL_LENGTH = 16.0
_MAX_GAP = 16.0
_ACROSS = np.arange(-1.5, 1.6, 0.5)
_HALF_WINDOW = 14.0


@dataclass(frozen=True)
class VisibleRun:
    """A first estimate of a stretch of one strand that the camera recorded.

    All positions are arc lengths in pixels from the strand's tip. Brightness
    rises from ``fade_in_start`` to ``full_start``, then falls from
    ``full_end`` to ``fade_out_end``.
    """

    strobe: int
    fade_in_start: float
    full_start: float
    full_end: float
    fade_out_end: float


def measure_strand_opacity(opacity: FloatArray, curve: FloatArray, step: float) -> FloatArray:
    """Return the photo's line opacity at every point of ``curve``.

    A running median along the strand ignores lines that merely cross it and
    keeps the position of abrupt ends.

    Args:
        opacity: Line opacity map.
        curve: Points spaced ``step`` pixels apart.
        step: Distance between neighbouring points.
    """
    _, normal = tangents_and_normals(curve)
    points = curve[:, None] + _ACROSS[None, :, None] * normal[:, None]
    samples = sample_bilinear(opacity, points[..., 0], points[..., 1])
    reach = round(_HALF_WINDOW / step)
    padded = np.pad(samples, ((reach, reach), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * reach + 1, axis=0)
    return np.median(windows, axis=2).max(axis=1)


def find_seen_points(opacity: FloatArray, strands: FloatArray, step: float) -> BoolArray:
    """Return which points of (strobes, points, 2) strands the camera recorded."""
    return np.stack([measure_strand_opacity(opacity, curve, step) > _FAINT for curve in strands])


def find_visible_runs(
    strobe: int, positions: FloatArray, strand_opacity: FloatArray
) -> list[VisibleRun]:
    """Convert the opacity measured along one strand into visible runs.

    Args:
        strobe: Number of the strand.
        positions: Evenly spaced arc lengths of the measurements.
        strand_opacity: Opacity at each position.
    """
    step = float(positions[1] - positions[0])
    runs: list[VisibleRun] = []
    for first, last in _merge_ranges(strand_opacity > _FAINT, round(_MAX_GAP / step)):
        full = first + np.flatnonzero(strand_opacity[first : last + 1] > _FULL)
        if len(full) * step < _MIN_FULL_LENGTH:
            continue
        start, end = float(positions[full[0]]), float(positions[full[-1]])
        rise, fall = start - float(positions[first]), float(positions[last]) - end
        runs.append(
            VisibleRun(
                strobe=strobe,
                fade_in_start=max(float(positions[0]), start - _full_fade(rise)),
                full_start=start,
                full_end=end,
                fade_out_end=min(float(positions[-1]), end + _full_fade(fall)),
            )
        )
    return runs


def _full_fade(measured: float) -> float:
    """Extend a fade measured down to _FAINT until the strand has vanished."""
    return measured + min(_MAX_TAIL, measured * (_FADE_EXTENSION - 1.0))


def _merge_ranges(present: BoolArray, max_gap: int) -> list[tuple[int, int]]:
    """Return (first, last) index pairs of true ranges, bridging short gaps."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], present, [False]]).astype(np.int8)))
    merged: list[tuple[int, int]] = []
    for start, stop in edges.reshape(-1, 2).tolist():
        if merged and start - merged[-1][1] - 1 <= max_gap:
            merged[-1] = (merged[-1][0], stop - 1)
        else:
            merged.append((start, stop - 1))
    return merged
