"""Image similarity measures."""

from dataclasses import dataclass

import numpy as np

from pocket_photo.arrays import ByteArray, FloatArray
from pocket_photo.imaging.filters import gaussian_blur

_LUMA = np.array([0.299, 0.587, 0.114])


@dataclass(frozen=True)
class MatchReport:
    """How closely two images agree."""

    mean_absolute_error: float
    peak_signal_to_noise_db: float
    structural_similarity: float


def compare_images(reference: ByteArray, candidate: ByteArray) -> MatchReport:
    """Compare two RGB images of equal size.

    Raises:
        ValueError: If the images differ in size.
    """
    if reference.shape != candidate.shape:
        raise ValueError(f"cannot compare {reference.shape} with {candidate.shape}")
    first, second = reference.astype(np.float64), candidate.astype(np.float64)
    difference = first - second
    mean_square = float(np.mean(difference**2))
    ratio = float("inf") if mean_square == 0 else 10 * float(np.log10(255.0**2 / mean_square))
    return MatchReport(
        mean_absolute_error=float(np.mean(np.abs(difference))),
        peak_signal_to_noise_db=ratio,
        structural_similarity=_structural_similarity(first @ _LUMA, second @ _LUMA),
    )


def _structural_similarity(first: FloatArray, second: FloatArray) -> float:
    """Return the mean SSIM with the standard 1.5 pixel Gaussian window."""
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

    def local_mean(values: FloatArray) -> FloatArray:
        return gaussian_blur(values, 1.5, (0, 1))

    mean_a, mean_b = local_mean(first), local_mean(second)
    variance_a = local_mean(first**2) - mean_a**2
    variance_b = local_mean(second**2) - mean_b**2
    covariance = local_mean(first * second) - mean_a * mean_b
    score = ((2 * mean_a * mean_b + c1) * (2 * covariance + c2)) / (
        (mean_a**2 + mean_b**2 + c1) * (variance_a + variance_b + c2)
    )
    return float(np.mean(score))
