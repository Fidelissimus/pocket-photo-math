"""Smoothing, dilation and sub-pixel sampling."""

import numpy as np

from pocket_photo.arrays import BoolArray, FloatArray


def gaussian_blur(values: FloatArray, sigma: float, axes: tuple[int, ...]) -> FloatArray:
    """Blur ``values`` along ``axes`` with a Gaussian, repeating the edge values."""
    radius = max(1, int(np.ceil(3.0 * sigma)))
    offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= kernel.sum()
    result = np.asarray(values, np.float64)
    for axis in axes:
        moved = np.moveaxis(result, axis, 0)
        length = moved.shape[0]
        padding = [(radius, radius)] + [(0, 0)] * (moved.ndim - 1)
        padded = np.pad(moved, padding, mode="edge")
        blurred = np.zeros_like(moved)
        for tap, weight in enumerate(kernel):
            blurred += weight * padded[tap : tap + length]
        result = np.moveaxis(blurred, 0, axis)
    return result


def dilate(mask: BoolArray, radius: int) -> BoolArray:
    """Grow the true region of a 2-D mask by ``radius`` pixels in a square."""
    grown = mask.copy()
    for axis in (0, 1):
        source = np.moveaxis(grown, axis, 0)
        target = source.copy()
        for shift in range(1, radius + 1):
            target[shift:] |= source[:-shift]
            target[:-shift] |= source[shift:]
        grown = np.moveaxis(target, 0, axis)
    return grown


def sample_bilinear(image: FloatArray, x: FloatArray, y: FloatArray) -> FloatArray:
    """Sample a 2-D image at fractional positions; outside the frame is zero."""
    height, width = image.shape
    inside = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    x_safe, y_safe = np.where(inside, x, 0.0), np.where(inside, y, 0.0)
    left = np.minimum(x_safe.astype(np.int64), width - 2)
    top = np.minimum(y_safe.astype(np.int64), height - 2)
    fx, fy = x_safe - left, y_safe - top
    upper = image[top, left] * (1 - fx) + image[top, left + 1] * fx
    lower = image[top + 1, left] * (1 - fx) + image[top + 1, left + 1] * fx
    return np.where(inside, upper * (1 - fy) + lower * fy, 0.0)
