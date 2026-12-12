"""End-to-end experiment: data, training, baseline calibration and the per-regime table."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .classical import ClassicalCounter
from .metrics import game, mean_abs_relative_error, stratify
from .model import CountNet
from .regimes import REGIMES
from .synth import Dataset, generate_dataset
from .targets import density_map
from .tiling import predict_density
from .training import TrainConfig, TrainResult, train

N_TRAIN, N_VAL, N_TEST = 400, 100, 150
STREAM_TRAIN, STREAM_VAL, STREAM_TEST = 0, 1, 2
GAME_LEVEL = 2


@dataclass
class Splits:
    train: Dataset
    val: Dataset
    test: Dataset


def make_splits(seed: int = 0, n_train: int = N_TRAIN, n_val: int = N_VAL, n_test: int = N_TEST):
    return Splits(
        generate_dataset(n_train, seed, stream=STREAM_TRAIN),
        generate_dataset(n_val, seed, stream=STREAM_VAL),
        generate_dataset(n_test, seed, stream=STREAM_TEST),
    )


def fit_classical(train_ds: Dataset) -> ClassicalCounter:
    """Calibrate the baseline's single-nucleus area on the sparse training fields only."""
    sparse = train_ds.images[train_ds.counts <= 20]
    return ClassicalCounter().fit(sparse)


def train_on_splits(splits: Splits, cfg: TrainConfig | None = None) -> TrainResult:
    return train(splits.train, splits.val, cfg or TrainConfig())


def uniform_density(count: float, shape: tuple[int, int]) -> np.ndarray:
    """A map with the right total spread evenly: GAME(0) is 0 but locations are ignored."""
    return np.full(shape, count / (shape[0] * shape[1]))


def evaluate(model: CountNet, classical: ClassicalCounter, test: Dataset) -> dict:
    """Per-regime table values for the network and the baseline on `test`."""
    shape = test.images.shape[1:]
    truth = [density_map(d, shape) for d in test.dots]
    maps = [predict_density(model, im) for im in test.images]
    net_counts = np.array([m.sum() for m in maps])
    net_game = np.array([game(m, t, GAME_LEVEL) for m, t in zip(maps, truth, strict=True)])
    uni_game = np.array(
        [
            game(uniform_density(c, shape), t, GAME_LEVEL)
            for c, t in zip(test.counts, truth, strict=True)
        ]
    )
    cls_counts = classical.count_many(test.images)
    return {
        "classical": stratify(cls_counts, test.counts),
        "network": stratify(net_counts, test.counts, {"game": net_game, "uniform_game": uni_game}),
        "overall_abs_rel": mean_abs_relative_error(net_counts, test.counts),
        "net_game": float(net_game.mean()),
        "uniform_game": float(uni_game.mean()),
        "net_counts": net_counts,
        "classical_counts": cls_counts,
    }


def format_table(result: dict) -> str:
    """Plain-text regime table: classical vs network MAE and signed error, plus GAME(2)."""
    head = (
        f"{'regime':<10}{'fields':>7}{'cls MAE':>9}{'cls signed':>12}"
        f"{'net MAE':>9}{'net signed':>12}{'net GAME2':>11}{'unif GAME2':>12}"
    )
    lines = [head, "-" * len(head)]
    for regime in REGIMES:
        c, n = result["classical"][regime], result["network"][regime]
        lines.append(
            f"{regime:<10}{int(n['n']):>7}{c['mae']:>9.2f}{c['signed']:>+12.1%}"
            f"{n['mae']:>9.2f}{n['signed']:>+12.1%}{n['game']:>11.2f}{n['uniform_game']:>12.2f}"
        )
    lines.append(
        f"overall network mean |relative error|: {result['overall_abs_rel']:.1%}; "
        f"GAME(2) {result['net_game']:.2f} vs uniform {result['uniform_game']:.2f}"
    )
    return "\n".join(lines)
