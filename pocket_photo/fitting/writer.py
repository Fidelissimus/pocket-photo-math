"""Write fitted numbers into ``formula.py`` as readable Python."""

from pathlib import Path

import numpy as np

from pocket_photo.arrays import FloatArray
from pocket_photo.errors import ModelFormatError
from pocket_photo.formula import Formula

_BEGIN, _END = "# BEGIN NUMBERS\n", "# END NUMBERS\n"


def write_numbers(formula: Formula, path: Path) -> None:
    """Replace the numbers between the markers in ``path``.

    Raises:
        ModelFormatError: If the markers are missing or the formula has no gap.
    """
    text = path.read_text(encoding="utf-8")
    if text.count(_BEGIN) != 1 or text.count(_END) != 1:
        raise ModelFormatError(f"{path} does not contain the number markers")
    before, rest = text.split(_BEGIN)
    after = rest.split(_END)[1]
    path.write_text(
        before + _BEGIN + format_numbers(formula) + _END + after, encoding="utf-8", newline="\n"
    )


def format_numbers(formula: Formula) -> str:
    """Return Python source that defines ``PHOTO``, rounded to what matters."""
    if formula.gap is None:
        raise ModelFormatError("the photo's formula needs its gap")
    path, angle, line, gap = formula.path, formula.angle, formula.line, formula.gap
    terms = "\n".join(
        f"    ({time}, {arc}, {amount:.4f}),"
        for (time, arc), amount in sorted(
            zip(map(tuple, angle.terms.tolist()), angle.amounts.tolist(), strict=True)
        )
    )
    spots_in_order = formula.spots[np.argsort(formula.spots[:, 0])].tolist()
    spots = "\n".join(
        f"    ({place:.0f}, {beside:.0f}, {length:.0f}, {width:.0f}, "
        f"{red:.4f}, {green:.4f}, {blue:.4f}),"
        for place, beside, length, width, red, green, blue in spots_in_order
    )
    return f'''
#: Shape of the lamp: degree in time, degree along the lamp, size in radians.
_ANGLE_TERMS = (
{terms}
)

#: Glow: place along the lamp, distance beside it, length, width, red, green, blue.
_GLOW_SPOTS = (
{spots}
)

#: The photo.
PHOTO = Formula(
    size={formula.size},
    path=Path2D(
        start=np.array({_list(path.start, 1)}),
        velocities=np.array({_list(path.velocities, 2)}),
        changes=np.array({_list(path.changes, 2)}),
    ),
    angle=AngleSeries(
        terms=np.array([term[:2] for term in _ANGLE_TERMS], np.int64),
        amounts=np.array([term[2] for term in _ANGLE_TERMS]),
        length={angle.length:.1f},
    ),
    line=Line(
        core=np.array({_list(line.core, 2)}),
        width=np.array({_list(line.width, 3)}),
        power={line.power:.2f},
        rim=np.array({_list(line.rim, 3)}),
        rim_distance={line.rim_distance:.2f},
        rim_width={line.rim_width:.2f},
    ),
    spots=np.array(_GLOW_SPOTS),
    haze=np.array({_list(formula.haze, 4)}),
    film=np.array({_list(formula.film, 1)}),
    gap=Gap(
        closes=np.array({_list(gap.closes, 2)}),
        reopens=np.array({_list(gap.reopens, 2)}),
        softness={gap.softness:.2f},
    ),
)

'''


def _list(values: FloatArray, digits: int) -> str:
    """Format an array as a Python list, without negative zeros."""
    return str((np.round(values, digits) + 0.0).tolist())
