"""Count and localisation metrics, stratified by density regime."""

from __future__ import annotations

import numpy as np

from .regimes import REGIMES, regime_mask


def _edges(length: int, parts: int) -> np.ndarray:
    return np.linspace(0, length, parts + 1).round().astype(int)


def grid_sums(density: np.ndarray, level: int) -> np.ndarray:
    """Sums over the 4**level cells of a 2**level x 2**level grid laid over a 2-D map."""
    parts = 2**level
    ye, xe = _edges(density.shape[0], parts), _edges(density.shape[1], parts)
    out = np.empty((parts, parts), dtype=np.float64)
    for i in range(parts):
        for j in range(parts):
            out[i, j] = density[ye[i] : ye[i + 1], xe[j] : xe[j + 1]].sum()
    return out


def game(pred: np.ndarray, true: np.ndarray, level: int) -> float:
    """GAME(L) for one image: sum over the 4**L cells of |predicted - true| cell mass.

    GAME(0) is the absolute count error. Higher levels also penalise mass put in the wrong place,
    so a model cannot score well by spreading the right total uniformly.
    """
    if pred.shape != true.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {true.shape}")
    return float(np.abs(grid_sums(pred, level) - grid_sums(true, level)).sum())


def game_mean(preds: np.ndarray, trues: np.ndarray, level: int) -> float:
    """Mean GAME(L) over a stack of maps."""
    return float(np.mean([game(p, t, level) for p, t in zip(preds, trues, strict=True)]))


def mae(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(pred, float) - np.asarray(true, float))))


def signed_relative_error(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """(pred - true) / true per field; negative means undercount."""
    true = np.asarray(true, float)
    return (np.asarray(pred, float) - true) / true


def mean_signed_relative_error(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean(signed_relative_error(pred, true)))


def mean_abs_relative_error(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean(np.abs(signed_relative_error(pred, true))))


def stratify(
    pred: np.ndarray, true: np.ndarray, extra: dict[str, np.ndarray] | None = None
) -> dict[str, dict[str, float]]:
    """Per-regime MAE, mean signed relative error and field count, plus any `extra` per-field
    series (for example GAME values) averaged within each regime."""
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    out: dict[str, dict[str, float]] = {}
    for regime in REGIMES:
        m = regime_mask(true, regime)
        row: dict[str, float] = {"n": float(m.sum())}
        if m.any():
            row["mae"] = mae(pred[m], true[m])
            row["signed"] = mean_signed_relative_error(pred[m], true[m])
            for name, series in (extra or {}).items():
                row[name] = float(np.mean(np.asarray(series)[m]))
        out[regime] = row
    return out
