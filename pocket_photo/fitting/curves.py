"""Fit the lamp's path and shape, keeping only the terms that matter."""

from dataclasses import dataclass

import numpy as np

from pocket_photo.arrays import FloatArray, IndexArray
from pocket_photo.fitting.solver import Solution, minimise
from pocket_photo.fitting.targets import CurveTargets
from pocket_photo.formula import AngleSeries, Path2D, angle_terms, integrate, tip_positions

_TIME_DEGREE, _ARC_DEGREE = 10, 18
_FIRST_ROUNDS, _PRUNING_ROUNDS = 25, 5
_PRUNED_SHARE = 20  # one in so many terms is dropped at a time

#: Start, four velocities, then time and softness of the three changes between them.
_PATH_GUESS = (
    *(286.0, -87.0),
    *(25.0, 44.0, 22.0, 36.0, 38.0, -13.0, 75.0, -24.0),
    *(19.6, 5.8, 32.6, 0.3, 44.4, 3.8),
)
_PATH_SIZE = len(_PATH_GUESS)
_SOFTNESS_PLACES = (11, 13, 15)
_LEAST_SOFTNESS = 0.15

_ANGLE_WEIGHT = 12.0  # pixels of error that count as much as one radian
_LENGTHWISE_WEIGHT, _TIP_LENGTHWISE_WEIGHT = 0.1, 1.0
_TIP_LENGTH = 40.0
_TIP_POINTS = 4  # points at the tip whose measured direction is unreliable
_STIFFNESS_SEEN, _STIFFNESS_HIDDEN = (20.0, 4.0), (60.0, 25.0)  # along the lamp, in time
_SMALL_TERMS = 0.1  # weight that keeps unneeded terms small


@dataclass(frozen=True, eq=False)
class CurveFit:
    """The lamp's movement and shape, and the RMS distance from the photo's lines."""

    path: Path2D
    angle: AngleSeries
    error: float


def fit_curves(targets: CurveTargets, lamp_length: float, kept_terms: int) -> CurveFit:
    """Fit all terms, then drop the least important until ``kept_terms`` remain."""
    problem = _CurveProblem(targets)
    degrees = np.meshgrid(np.arange(_TIME_DEGREE + 1), np.arange(_ARC_DEGREE + 1), indexing="ij")
    terms = np.stack([axis.ravel() for axis in degrees], axis=1).astype(np.int64)
    solution = problem.solve(terms, None, np.array(_PATH_GUESS), _FIRST_ROUNDS)
    while len(terms) > kept_terms:
        amounts = len(terms)
        spread = np.linalg.inv(solution.curvature)
        importance = solution.values[:amounts] ** 2 / np.diag(spread)[:amounts]
        count = min(max(3, amounts // _PRUNED_SHARE), amounts - kept_terms)
        dropped = np.argsort(importance)[:count]
        # Let the remaining terms take over what the dropped ones contributed.
        shift = np.linalg.solve(spread[np.ix_(dropped, dropped)], solution.values[dropped])
        values = np.delete(solution.values - spread[:, dropped] @ shift, dropped)
        terms = np.delete(terms, dropped, axis=0)
        solution = problem.solve(
            terms, values[: len(terms)], values[len(terms) :], _PRUNING_ROUNDS
        )
    amounts_fitted, path = np.split(solution.values, [len(terms)])
    series = AngleSeries(terms, amounts_fitted, lamp_length)
    return CurveFit(_as_path(path), series, problem.error(terms, solution))


class _CurveProblem:
    """Distances between the formula's curves and the measured ones."""

    def __init__(self, targets: CurveTargets) -> None:
        """Prepare the weights, which do not change during the fit."""
        self._targets = targets
        self._step = float(targets.arc[1] - targets.arc[0])
        self._times = np.arange(float(len(targets.positions)))
        self._weight = targets.visibility
        near_tip = targets.arc < _TIP_LENGTH
        self._lengthwise = self._weight * np.where(
            near_tip, _TIP_LENGTHWISE_WEIGHT, _LENGTHWISE_WEIGHT
        )
        self._angles = targets.angles.copy()
        self._angles[:, :_TIP_POINTS] = self._angles[:, _TIP_POINTS : _TIP_POINTS + 1]
        self._angle_weight = _ANGLE_WEIGHT * (self._weight > 0.5)
        hidden = self._weight <= 0
        along, in_time = (
            np.where(hidden, unseen, seen)
            for seen, unseen in zip(_STIFFNESS_SEEN, _STIFFNESS_HIDDEN, strict=True)
        )
        self._stiffness_along, self._stiffness_in_time = along[:, 1:-1], in_time[1:-1]

    def solve(
        self, terms: IndexArray, amounts: FloatArray | None, path: FloatArray, rounds: int
    ) -> Solution:
        """Fit the given terms; without first amounts, start from the measured angles."""
        basis = angle_terms(terms, self._times, self._targets.arc)
        linear = self._linear_part(basis)
        wanted = np.concatenate(
            [
                (self._angle_weight * self._angles).ravel(),
                np.zeros(len(linear) - self._angles.size),
            ]
        )
        if amounts is None:
            amounts = np.linalg.lstsq(linear, wanted, rcond=None)[0]
        count = len(terms)

        def residuals(values: FloatArray) -> FloatArray:
            places, _, _, _ = self._distances(basis, values[:count], values[count:])
            return np.concatenate([places, linear @ values[:count] - wanted])

        def slopes(values: FloatArray) -> FloatArray:
            return np.concatenate(
                [
                    self._distance_slopes(basis, values[:count], values[count:]),
                    np.hstack([linear, np.zeros((len(linear), _PATH_SIZE))]),
                ]
            )

        lowest = np.full(count + _PATH_SIZE, -np.inf)
        lowest[[count + place for place in _SOFTNESS_PLACES]] = _LEAST_SOFTNESS
        limits = (lowest, np.full_like(lowest, np.inf))
        return minimise(residuals, slopes, np.concatenate([amounts, path]), limits, rounds)

    def error(self, terms: IndexArray, solution: Solution) -> float:
        """Return the RMS sideways distance in pixels where strands are clearly seen."""
        basis = angle_terms(terms, self._times, self._targets.arc)
        count = len(terms)
        _, sideways, _, _ = self._distances(
            basis, solution.values[:count], solution.values[count:]
        )
        return float(np.sqrt(np.mean(sideways[self._weight > 0.5] ** 2)))

    def _linear_part(self, basis: FloatArray) -> FloatArray:
        """Return the weighted angles, their curvatures and the terms themselves."""
        along = basis[:, 2:] - 2.0 * basis[:, 1:-1] + basis[:, :-2]
        in_time = basis[2:] - 2.0 * basis[1:-1] + basis[:-2]
        count = basis.shape[2]
        return np.concatenate(
            [
                (self._angle_weight[..., None] * basis).reshape(-1, count),
                (self._stiffness_along[..., None] * along).reshape(-1, count),
                (self._stiffness_in_time[..., None] * in_time).reshape(-1, count),
                _SMALL_TERMS * np.eye(count),
            ]
        )

    def _distances(
        self, basis: FloatArray, amounts: FloatArray, path: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Return weighted distances, sideways distances, and the direction's cosine and sine."""
        angle = basis @ amounts
        cosine, sine = np.cos(angle), np.sin(angle)
        tip = tip_positions(_as_path(path), self._times)
        right = tip[:, :1] + integrate(cosine, self._step) - self._targets.positions[..., 0]
        down = tip[:, 1:] + integrate(sine, self._step) - self._targets.positions[..., 1]
        sideways = down * cosine - right * sine
        lengthwise = right * cosine + down * sine
        weighted = np.concatenate(
            [(sideways * self._weight).ravel(), (lengthwise * self._lengthwise).ravel()]
        )
        return weighted, sideways, cosine, sine

    def _distance_slopes(
        self, basis: FloatArray, amounts: FloatArray, path: FloatArray
    ) -> FloatArray:
        """Return the derivatives of the weighted distances."""
        _, _, cosine, sine = self._distances(basis, amounts, path)
        tips = []
        for index, value in enumerate(path):
            change = np.zeros(_PATH_SIZE)
            change[index] = 1e-4 * max(1.0, abs(float(value)))
            ahead = tip_positions(_as_path(path + change), self._times)
            behind = tip_positions(_as_path(path - change), self._times)
            tips.append((ahead - behind) / (2.0 * change[index]))
        tip = np.stack(tips, axis=-1)[:, None]
        shape = (*cosine.shape, _PATH_SIZE)
        right = np.concatenate(
            [integrate(-basis * sine[..., None], self._step), np.broadcast_to(tip[:, :, 0], shape)],
            axis=2,
        )
        down = np.concatenate(
            [
                integrate(basis * cosine[..., None], self._step),
                np.broadcast_to(tip[:, :, 1], shape),
            ],
            axis=2,
        )
        sideways = (down * cosine[..., None] - right * sine[..., None]) * self._weight[..., None]
        lengthwise = (right * cosine[..., None] + down * sine[..., None]) * self._lengthwise[
            ..., None
        ]
        count = right.shape[2]
        return np.concatenate([sideways.reshape(-1, count), lengthwise.reshape(-1, count)])


def _as_path(values: FloatArray) -> Path2D:
    """Give the path numbers their meaning."""
    return Path2D(values[:2], values[2:10].reshape(4, 2), values[10:].reshape(3, 2))
