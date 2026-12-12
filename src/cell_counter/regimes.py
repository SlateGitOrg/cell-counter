"""Density regimes that every result in this package is stratified by."""

from __future__ import annotations

import numpy as np

# Inclusive count bounds per regime. The synthesizer draws counts from these ranges and the
# metrics bucket fields by their true count with the same boundaries.
REGIME_RANGES: dict[str, tuple[int, int]] = {
    "sparse": (5, 20),
    "medium": (21, 60),
    "confluent": (61, 150),
}
REGIMES: tuple[str, ...] = tuple(REGIME_RANGES)


def regime_of(count: float) -> str:
    """Name of the regime a true count belongs to (sparse <= 20, medium 21-60, confluent > 60)."""
    if count <= REGIME_RANGES["sparse"][1]:
        return "sparse"
    if count <= REGIME_RANGES["medium"][1]:
        return "medium"
    return "confluent"


def regime_mask(counts: np.ndarray, regime: str) -> np.ndarray:
    """Boolean mask of the entries of `counts` that fall in `regime`."""
    if regime not in REGIME_RANGES:
        raise ValueError(f"unknown regime {regime!r}; expected one of {REGIMES}")
    return np.array([regime_of(c) == regime for c in np.asarray(counts)], dtype=bool)
