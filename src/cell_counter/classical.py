"""Baseline: Gaussian blur, Otsu threshold, connected components, area-based split."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    """Threshold (a histogram bin edge) maximising the between-class variance.

    Class 0 is everything strictly below the returned edge. Implemented from the histogram with
    cumulative sums; ties resolve to the lowest edge.
    """
    values = np.asarray(values, dtype=np.float64).ravel()
    hist, edges = np.histogram(values, bins=bins)
    centres = 0.5 * (edges[:-1] + edges[1:])
    weight = hist.astype(np.float64)
    w0 = np.cumsum(weight)[:-1]
    w1 = weight.sum() - w0
    m0 = np.cumsum(weight * centres)[:-1]
    m1 = (weight * centres).sum() - m0
    with np.errstate(divide="ignore", invalid="ignore"):
        between = w0 * w1 * (m0 / w0 - m1 / w1) ** 2
    between = np.nan_to_num(between, nan=-1.0)
    return float(edges[1:-1][int(np.argmax(between))])


def component_areas(mask: np.ndarray) -> np.ndarray:
    """Pixel areas of the 4-connected components of a boolean mask."""
    labels, n = ndimage.label(mask)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    return np.bincount(labels.ravel())[1:]


@dataclass
class ClassicalCounter:
    """Threshold-and-label counter.

    `single_area` is the median area of one isolated nucleus; `fit` measures it on separated
    nuclei. A component up to `split_ratio` times that area counts as one nucleus, a larger one
    counts as round(area / single_area). Components smaller than `min_area` are speckle.
    """

    single_area: float = 30.0
    blur_sigma: float = 1.0
    split_ratio: float = 2.0
    min_area: int = 3

    def foreground(self, image: np.ndarray) -> np.ndarray:
        blurred = ndimage.gaussian_filter(np.asarray(image, dtype=np.float64), self.blur_sigma)
        return blurred > otsu_threshold(blurred)

    def fit(self, images: np.ndarray) -> ClassicalCounter:
        """Set `single_area` to the median component area over a stack of sparse fields."""
        areas = np.concatenate([component_areas(self.foreground(im)) for im in images])
        areas = areas[areas >= self.min_area]
        if len(areas) == 0:
            raise ValueError("no components found to calibrate the single-nucleus area")
        self.single_area = float(np.median(areas))
        return self

    def count(self, image: np.ndarray) -> int:
        areas = component_areas(self.foreground(image))
        areas = areas[areas >= self.min_area]
        total = 0
        for a in areas:
            if a <= self.split_ratio * self.single_area:
                total += 1
            else:
                total += max(1, int(round(a / self.single_area)))
        return total

    def count_many(self, images: np.ndarray) -> np.ndarray:
        return np.array([self.count(im) for im in images], dtype=np.float64)
