"""Nonlinear least squares by the Levenberg-Marquardt method."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from pocket_photo.arrays import FloatArray

_FIRST_DAMPING = 1e-3
_MOST_ATTEMPTS = 8
_DAMPING_UP, _DAMPING_DOWN = 6.0, 0.25
_LEAST_DAMPING = 1e-7
_LEAST_CURVATURE = 1e-6


@dataclass(frozen=True, eq=False)
class Solution:
    """Fitted values, their sum of squares and the curvature matrix there."""

    values: FloatArray
    cost: float
    curvature: FloatArray


def minimise(
    residuals: Callable[[FloatArray], FloatArray],
    slopes: Callable[[FloatArray], FloatArray],
    start: FloatArray,
    limits: tuple[FloatArray, FloatArray],
    rounds: int,
    tolerance: float = 1e-4,
    longest_step: float = np.inf,
) -> Solution:
    """Minimise the sum of squared ``residuals``.

    Args:
        residuals: Returns the (n,) errors for a vector of values.
        slopes: Returns their (n, values) derivatives.
        start: First guess.
        limits: Lowest and highest allowed values.
        rounds: Largest number of steps.
        tolerance: Relative improvement below which the search stops.
        longest_step: Largest change of any value in one step.
    """
    values = np.clip(start, *limits)
    errors = residuals(values)
    cost, damping = float(errors @ errors), _FIRST_DAMPING
    matrix = slopes(values)
    curvature = matrix.T @ matrix
    for _ in range(rounds):
        gradient = matrix.T @ errors
        for _ in range(_MOST_ATTEMPTS):
            ridge = damping * np.maximum(np.diag(curvature), _LEAST_CURVATURE)
            step = np.linalg.solve(curvature + np.diag(ridge), -gradient)
            step = np.clip(step, -longest_step, longest_step)
            trial = np.clip(values + step, *limits)
            trial_errors = residuals(trial)
            trial_cost = float(trial_errors @ trial_errors)
            if trial_cost < cost:
                break
            damping *= _DAMPING_UP
        else:
            break
        improvement = 1.0 - trial_cost / cost
        values, errors, cost = trial, trial_errors, trial_cost
        damping = max(damping * _DAMPING_DOWN, _LEAST_DAMPING)
        matrix = slopes(values)
        curvature = matrix.T @ matrix
        if improvement < tolerance:
            break
    return Solution(values, cost, curvature)


def numerical_slopes(
    function: Callable[[FloatArray], FloatArray], steps: FloatArray
) -> Callable[[FloatArray], FloatArray]:
    """Return a function that estimates the derivatives by central differences."""

    def slopes(values: FloatArray) -> FloatArray:
        columns = []
        for index, step in enumerate(steps):
            change = np.zeros_like(values)
            change[index] = step
            columns.append((function(values + change) - function(values - change)) / (2.0 * step))
        return np.stack(columns, axis=1)

    return slopes
