"""Training loop (seeded, CPU) and checkpoint I/O."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .metrics import mae
from .model import CountNet, build_model
from .synth import Dataset
from .targets import density_map
from .tiling import predict_density


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 0
    epochs: int = 6
    batch_size: int = 16
    lr: float = 3e-3
    weight_decay: float = 1e-5
    count_weight: float = 1.0


@dataclass
class TrainResult:
    model: CountNet
    best_epoch: int
    history: list[dict[str, float]] = field(default_factory=list)


def configure_determinism() -> None:
    """Single-threaded, deterministic CPU kernels: the same seed gives the same weights."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def make_targets(ds: Dataset, sigma: float | None = None) -> np.ndarray:
    kwargs = {} if sigma is None else {"sigma": sigma}
    return np.stack([density_map(d, ds.images.shape[1:], **kwargs) for d in ds.dots])


def predict_counts(model: CountNet, images: np.ndarray) -> np.ndarray:
    """Raw whole-field counts for a stack of images."""
    return np.array([predict_density(model, im).sum() for im in images])


def _augment(
    x: torch.Tensor, y: torch.Tensor, g: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random flips and a random quarter-turn applied identically to images and targets."""
    k = int(torch.randint(0, 4, (1,), generator=g))
    flip = bool(torch.randint(0, 2, (1,), generator=g))
    x, y = torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (2, 3))
    if flip:
        x, y = torch.flip(x, (3,)), torch.flip(y, (3,))
    return x, y


def train(train_ds: Dataset, val_ds: Dataset, cfg: TrainConfig | None = None) -> TrainResult:
    """Train a CountNet on `train_ds`; keep the epoch with the lowest validation count MAE."""
    cfg = cfg or TrainConfig()
    model = build_model(cfg.seed)
    g = torch.Generator().manual_seed(cfg.seed)
    x = torch.from_numpy(train_ds.images.astype(np.float32))[:, None]
    y = torch.from_numpy(make_targets(train_ds).astype(np.float32))[:, None] * model.scale
    n = len(x)
    steps = cfg.epochs * -(-n // cfg.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps)
    best, best_state, best_epoch, history = float("inf"), None, 0, []
    for epoch in range(cfg.epochs):
        model.train()
        order = torch.randperm(n, generator=g)
        total = 0.0
        for i in range(0, n, cfg.batch_size):
            idx = order[i : i + cfg.batch_size]
            xb, yb = _augment(x[idx], y[idx], g)
            pred = model(xb)
            loss = F.mse_loss(pred, yb)
            if cfg.count_weight:
                dcount = (pred.sum((1, 2, 3)) - yb.sum((1, 2, 3))) / model.scale
                loss = loss + cfg.count_weight * dcount.abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss.detach()) * len(idx)
        model.eval()
        val_mae = mae(predict_counts(model, val_ds.images), val_ds.counts)
        history.append({"epoch": epoch + 1, "loss": total / n, "val_mae": val_mae})
        if val_mae < best:
            best, best_epoch = val_mae, epoch + 1
            best_state = copy.deepcopy(model.state_dict())
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    return TrainResult(model, best_epoch, history)


def save_model(model: CountNet, path: Path) -> None:
    torch.save(model.state_dict(), path)


def load_model(path: Path) -> CountNet:
    model = CountNet()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model
