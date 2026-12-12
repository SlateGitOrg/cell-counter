"""Count-conserving density maps built from dot annotations."""

from __future__ import annotations

import numpy as np

KERNEL_SIGMA = 1.5


def _axis_weights(centres: np.ndarray, length: int, sigma: float) -> np.ndarray:
    """Per-dot 1-D Gaussian over pixel centres 0..length-1, each row summing to exactly 1.

    Evaluating the kernel only on pixels that exist truncates it at the border; dividing by the
    sum over those pixels renormalises it, so a dot next to an edge or corner still adds 1.
    """
    grid = np.arange(length, dtype=np.float64)[None, :]
    w = np.exp(-0.5 * ((grid - centres[:, None]) / sigma) ** 2)
    return w / w.sum(axis=1, keepdims=True)


def density_map(
    dots: np.ndarray, shape: tuple[int, int], sigma: float = KERNEL_SIGMA
) -> np.ndarray:
    """Density map whose sum equals the number of dots.

    The 2-D Gaussian is separable, so normalising each axis to sum to 1 normalises the product.
    `dots` is an (n, 2) array of (row, col) centres in pixel coordinates; they may be fractional.
    """
    dots = np.asarray(dots, dtype=np.float64).reshape(-1, 2)
    height, width = shape
    if len(dots) == 0:
        return np.zeros(shape, dtype=np.float64)
    wy = _axis_weights(dots[:, 0], height, sigma)
    wx = _axis_weights(dots[:, 1], width, sigma)
    return np.einsum("ny,nx->yx", wy, wx)
