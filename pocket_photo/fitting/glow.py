"""Fit the glow that rides on the lamp, together with the gap in the recording."""

from dataclasses import dataclass, replace

import numpy as np

from pocket_photo.arrays import FloatArray
from pocket_photo.fitting.solver import minimise
from pocket_photo.fitting.targets import EndTargets
from pocket_photo.formula import GLOW_FRONT, Formula, Gap, Strands, shutter, spot_light

#: Distance in pixels between the places where the glow is compared.
GLOW_SPACING = 32

_FRONT_NUMBERS = 12
_FRONT_GUESS = (18.0, 16.0, 0.0, 0.0, 0.0, 0.0, 34.0, 1.0, 5.0, 0.0, 0.0, 0.0)
_LINE_SOFTNESS = 0.12  # flashes
_END_WEIGHT = 45.0  # levels of error that count as much as a wrongly placed line end
# Light that only the gap keeps out of sight is discouraged, above all where the
# gap hides no line.
_HIDDEN_WEIGHT_AT_LINES, _HIDDEN_WEIGHT_ELSEWHERE = 0.05, 0.16
_NEAR_LINE = 60.0  # pixels
_HIDDEN_STRENGTH = 0.5
_ROUNDS, _TOLERANCE = 45, 5e-5
_LONGEST_STEP = 2.0
_LEAST_SIZE, _MOST_SIZE = 22.0, 900.0
_FAINTEST = -12.0  # natural logarithm of the weakest light
_CANDIDATES = 150
_HAZE_GUESS = (0.02, 0.06, 0.3)
_SLOPE_STEP = 1e-3
_END_SAMPLES = 9000


@dataclass(frozen=True, eq=False)
class GlowFit:
    """The fitted glow and gap, and the RMS error in pixel levels."""

    spots: FloatArray
    haze: FloatArray
    gap: Gap
    error: float


def fit_glow(
    formula: Formula,
    strands: Strands,
    glow: FloatArray,
    ends: EndTargets,
    swaps: int,
    random: np.random.Generator,
) -> GlowFit:
    """Improve the formula's spots, haze and gap.

    Each swap replaces the least useful spot by one that explains more of the
    remaining error, refits everything, and is kept only if the match improves.

    Args:
        formula: Supplies the film, and the spots, haze and gap to start from.
        strands: The lamp at every flash.
        glow: (rows, columns, 3) measured glow, averaged over ``GLOW_SPACING``.
        ends: Where strands were recorded.
        swaps: How many replacements to try.
        random: Source of the candidate spots.
    """
    problem = _GlowProblem(formula, strands, glow, ends, random)
    count = len(formula.spots)
    best, cost = problem.refine(problem.pack(formula))
    for _ in range(swaps):
        trial, trial_cost = problem.refine(problem.swap_weakest(best, count, random))
        if trial_cost < cost:
            best, cost = trial, trial_cost
    return problem.unpack(best)


def random_spots(
    formula: Formula, count: int, random: np.random.Generator
) -> Formula:
    """Return the formula with ``count`` arbitrary spots to start a fit from."""
    places = random.uniform(0.0, formula.angle.length, count)
    beside = random.normal(0.0, 250.0, count)
    lengths, widths = random.uniform(60.0, 300.0, count), random.uniform(50.0, 200.0, count)
    light = np.array([0.03, 0.03, 0.12]) * np.exp(random.normal(0.0, 0.3, (count, 3)))
    fronts = np.array(_FRONT_GUESS)
    return replace(
        formula,
        spots=np.column_stack([places, beside, lengths, widths, light]),
        haze=np.array(_HAZE_GUESS),
        gap=Gap(fronts[:6], fronts[6:], _LINE_SOFTNESS),
    )


class _GlowProblem:
    """Differences between the formula's glow and the measured one.

    The unknowns are, in order: 12 front numbers, then for every spot its place
    and distance in units of 40 pixels and the logarithms of its length and
    width, then the logarithms of all spots' colours and of the haze.
    """

    def __init__(
        self,
        formula: Formula,
        strands: Strands,
        glow: FloatArray,
        ends: EndTargets,
        random: np.random.Generator,
    ) -> None:
        """Lay out the grid and choose the line ends to compare."""
        rows, columns, _ = glow.shape
        middle = (GLOW_SPACING - 1) / 2
        x, y = np.meshgrid(
            np.arange(columns) * GLOW_SPACING + middle, np.arange(rows) * GLOW_SPACING + middle
        )
        self._x, self._y = x.ravel(), y.ravel()
        self._film, self._glow = formula.film, glow.reshape(-1, 3)
        self._strands, self._longest = strands, formula.angle.length
        unseen = ends.positions[ends.strength < _HIDDEN_STRENGTH]
        nearest = np.min(
            [np.hypot(self._x - x, self._y - y) for x, y in unseen[::10]], axis=0
        )
        self._hidden_weight = np.where(
            nearest < _NEAR_LINE, _HIDDEN_WEIGHT_AT_LINES, _HIDDEN_WEIGHT_ELSEWHERE
        )[:, None]
        chosen = random.choice(
            len(ends.flashes), min(_END_SAMPLES, len(ends.flashes)), replace=False
        )
        self._end_x, self._end_y = ends.positions[chosen].T
        self._end_flash, self._end_strength = ends.flashes[chosen], ends.strength[chosen]

    def pack(self, formula: Formula) -> FloatArray:
        """Turn the formula's glow into a vector of unknowns."""
        if formula.gap is None:
            raise ValueError("the fit needs a first guess of the gap")
        spots = formula.spots
        shapes = np.column_stack([spots[:, :2] / 40.0, np.log(spots[:, 2:4])])
        light = np.log(np.maximum(spots[:, 4:], np.exp(_FAINTEST)))
        haze = np.log(np.maximum(formula.haze, np.exp(_FAINTEST)))
        return np.concatenate(
            [formula.gap.closes, formula.gap.reopens, shapes.ravel(), light.ravel(), haze]
        )

    def unpack(self, values: FloatArray) -> GlowFit:
        """Turn a vector of unknowns back into a glow."""
        shapes, light, haze = self._split(values)
        error = self._levels(self._light(values)) - self._glow
        return GlowFit(
            spots=np.column_stack([_spot_shapes(shapes), np.exp(light)]),
            haze=np.exp(haze),
            gap=Gap(values[:6].copy(), values[6:12].copy(), _LINE_SOFTNESS),
            error=float(np.sqrt(np.mean(error**2))),
        )

    def refine(self, start: FloatArray) -> tuple[FloatArray, float]:
        """Move all unknowns to the nearest best values."""
        count = (len(start) - _FRONT_NUMBERS - 3) // 7
        lowest, highest = np.full(len(start), -np.inf), np.full(len(start), np.inf)
        shapes = slice(_FRONT_NUMBERS, _FRONT_NUMBERS + 4 * count)
        lowest[shapes] = np.tile(
            [0.0, -np.inf, np.log(_LEAST_SIZE), np.log(_LEAST_SIZE)], count
        )
        highest[shapes] = np.tile(
            [self._longest / 40.0, np.inf, np.log(_MOST_SIZE), np.log(_MOST_SIZE)], count
        )
        lowest[shapes.stop :] = _FAINTEST
        solution = minimise(
            self._residuals,
            self._slopes,
            start,
            (lowest, highest),
            _ROUNDS,
            _TOLERANCE,
            _LONGEST_STEP,
        )
        return solution.values, solution.cost

    def swap_weakest(
        self, values: FloatArray, count: int, random: np.random.Generator
    ) -> FloatArray:
        """Replace the least useful spot by the most promising of many random ones."""
        shapes, light, haze = (part.copy() for part in self._split(values))
        recorded = self._recorded(values[:_FRONT_NUMBERS])
        seen = self._summed_spots(shapes, recorded)
        total = np.exp(haze) + seen.T @ np.exp(light)
        levels = self._levels(total)
        errors = self._glow - levels
        without = [total - np.outer(seen[j], np.exp(light[j])) for j in range(count)]
        losses = [float(np.sum((self._levels(rest) - self._glow) ** 2)) for rest in without]
        # A little chance keeps repeated swaps from trying the same spot.
        chance = random.gumbel(size=count) * 0.15 * float(np.median(losses))
        weakest = int(np.argmin(np.array(losses) - np.sum(errors**2) + chance))
        best_gain = -1.0
        for _ in range(_CANDIDATES):
            shape = np.array(
                [
                    random.uniform(0.0, self._longest) / 40.0,
                    random.normal(0.0, 300.0) / 40.0,
                    random.uniform(np.log(30.0), np.log(400.0)),
                    random.uniform(np.log(25.0), np.log(250.0)),
                ]
            )
            effect = self._summed_spots(shape[None], recorded)[0][:, None] * (self._film - levels)
            matched = np.maximum(np.sum(effect * errors, axis=0), 0.0)
            size = np.sum(effect**2, axis=0) + 1e-6
            gain = float(np.sum(matched**2 / size))
            if gain > best_gain:
                best_gain = gain
                shapes[weakest] = shape
                light[weakest] = np.log(np.maximum(matched / size, 1e-3))
        return np.concatenate([values[:_FRONT_NUMBERS], shapes.ravel(), light.ravel(), haze])

    def _split(self, values: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return spot shapes, spot colours and haze as arrays."""
        count = (len(values) - _FRONT_NUMBERS - 3) // 7
        middle = _FRONT_NUMBERS + 4 * count
        return (
            values[_FRONT_NUMBERS:middle].reshape(count, 4),
            values[middle:-3].reshape(count, 3),
            values[-3:],
        )

    def _recorded(self, fronts: FloatArray) -> FloatArray:
        """Return the recorded share of every flash at every grid point."""
        gap = Gap(fronts[:6], fronts[6:], _LINE_SOFTNESS)
        return shutter(gap, self._x, self._y, self._strands.times[:, None], GLOW_FRONT)

    def _end_errors(self, fronts: FloatArray) -> FloatArray:
        """Return the weighted errors of where lines are recorded."""
        gap = Gap(fronts[:6], fronts[6:], _LINE_SOFTNESS)
        strength = shutter(gap, self._end_x, self._end_y, self._end_flash, _LINE_SOFTNESS)
        return _END_WEIGHT * (strength - self._end_strength)

    def _spot(self, shape: FloatArray) -> FloatArray:
        """Return one spot's (flashes, points) light."""
        return spot_light(self._strands, _spot_shapes(shape[None])[0], self._x, self._y)

    def _summed_spots(self, shapes: FloatArray, recorded: FloatArray) -> FloatArray:
        """Return the (spots, points) light summed over the flashes."""
        return np.array([np.einsum("kx,kx->x", self._spot(shape), recorded) for shape in shapes])

    def _light(self, values: FloatArray) -> FloatArray:
        """Return the (points, 3) light."""
        shapes, light, haze = self._split(values)
        seen = self._summed_spots(shapes, self._recorded(values[:_FRONT_NUMBERS]))
        return np.asarray(np.exp(haze) + seen.T @ np.exp(light))

    def _levels(self, light: FloatArray) -> FloatArray:
        """Apply the film's response."""
        return np.asarray(self._film * (1.0 - np.exp(-light)))

    def _residuals(self, values: FloatArray) -> FloatArray:
        """Return glow errors, hidden light and line end errors."""
        shapes, light, haze = self._split(values)
        everything = np.ones((len(self._strands.times), len(self._x)))
        hidden = self._levels(
            np.exp(haze) + self._summed_spots(shapes, everything).T @ np.exp(light)
        )
        levels = self._levels(self._light(values))
        return np.concatenate(
            [
                (levels - self._glow).ravel(),
                (self._hidden_weight * (hidden - levels)).ravel(),
                self._end_errors(values[:_FRONT_NUMBERS]),
            ]
        )

    def _slopes(self, values: FloatArray) -> FloatArray:
        """Return the derivatives of the residuals, recomputing only what changes."""
        shapes, light, haze = self._split(values)
        colour, count = np.exp(light), len(shapes)
        fronts = values[:_FRONT_NUMBERS]
        recorded = self._recorded(fronts)
        spots = np.array([self._spot(shape) for shape in shapes])
        seen = np.einsum("jkx,kx->jx", spots, recorded)
        full = spots.sum(axis=1)
        points = len(self._x)
        seen_slope = np.zeros((points, 3, len(values)))
        full_slope = np.zeros_like(seen_slope)
        end_slope = np.zeros((len(self._end_x), len(values)))

        per_flash = np.tensordot(colour.T, spots, axes=1)
        ends = self._end_errors(fronts)
        for index in range(_FRONT_NUMBERS):
            change = np.zeros(_FRONT_NUMBERS)
            change[index] = _SLOPE_STEP
            moved = (self._recorded(fronts + change) - recorded) / _SLOPE_STEP
            seen_slope[:, :, index] = np.einsum("ckx,kx->xc", per_flash, moved)
            end_slope[:, index] = (self._end_errors(fronts + change) - ends) / _SLOPE_STEP
        column = _FRONT_NUMBERS
        for spot in range(count):
            for index in range(4):
                change = np.zeros(4)
                change[index] = _SLOPE_STEP
                moved = (self._spot(shapes[spot] + change) - spots[spot]) / _SLOPE_STEP
                summed = np.einsum("kx,kx->x", moved, recorded)
                seen_slope[:, :, column] = summed[:, None] * colour[spot]
                full_slope[:, :, column] = moved.sum(axis=0)[:, None] * colour[spot]
                column += 1
        for spot in range(count):
            for channel in range(3):
                seen_slope[:, channel, column] = seen[spot] * colour[spot, channel]
                full_slope[:, channel, column] = full[spot] * colour[spot, channel]
                column += 1
        for channel in range(3):
            seen_slope[:, channel, column] = np.exp(haze[channel])
            full_slope[:, channel, column] = np.exp(haze[channel])
            column += 1

        seen_slope *= (self._film * np.exp(-(np.exp(haze) + seen.T @ colour)))[:, :, None]
        full_slope *= (self._film * np.exp(-(np.exp(haze) + full.T @ colour)))[:, :, None]
        hidden_slope = self._hidden_weight[..., None] * (full_slope - seen_slope)
        return np.concatenate(
            [
                seen_slope.reshape(-1, len(values)),
                hidden_slope.reshape(-1, len(values)),
                end_slope,
            ]
        )


def _spot_shapes(shapes: FloatArray) -> FloatArray:
    """Convert (n, 4) unknowns to places, distances, lengths and widths."""
    return np.column_stack([shapes[:, :2] * 40.0, np.exp(shapes[:, 2:])])
