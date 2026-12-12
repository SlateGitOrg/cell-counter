"""Whole-field and overlap-tile inference."""

from __future__ import annotations

import numpy as np
import torch

from .model import DIVISOR, CountNet

DEFAULT_TILE = 32
DEFAULT_HALO = 32  # at least the network's receptive-field radius


def _pad(image: np.ndarray) -> np.ndarray:
    ph = (-image.shape[0]) % DIVISOR
    pw = (-image.shape[1]) % DIVISOR
    return np.pad(image, ((0, ph), (0, pw)), mode="reflect") if ph or pw else image


def _run(model: CountNet, window: np.ndarray) -> np.ndarray:
    x = torch.from_numpy(np.ascontiguousarray(window, dtype=np.float32))[None, None]
    with torch.no_grad():
        # Horizontal-flip symmetrisation: average the map with the un-flipped map of the mirrored
        # window. The reported density is then exactly equivariant to a left-right flip, so a
        # flipped field gives the same count (to float precision) on any platform's weights.
        dens = 0.5 * (model.density(x) + model.density(x.flip(3)).flip(3))
    return dens[0, 0].numpy().astype(np.float64)


def predict_density(model: CountNet, image: np.ndarray) -> np.ndarray:
    """Density map of a whole field in one forward pass."""
    h, w = image.shape
    return _run(model, _pad(image))[:h, :w]


def predict_density_tiled(
    model: CountNet, image: np.ndarray, tile: int = DEFAULT_TILE, halo: int = DEFAULT_HALO
) -> np.ndarray:
    """Overlap-tile inference.

    Each tile is run with `halo` extra pixels of context on every side that has them; only the
    tile's central `tile` x `tile` block is kept and the blocks are stitched into one map. Where a
    tile touches the image border it ends exactly there, so the network's own zero padding applies
    just as in whole-field inference. Tile and halo must be multiples of 4 so that the poolings
    see the same pixel grid as the whole-field pass.
    """
    if tile % DIVISOR or halo % DIVISOR or tile <= 0 or halo < 0:
        raise ValueError(f"tile and halo must be non-negative multiples of {DIVISOR}")
    h, w = image.shape
    padded = _pad(image)
    ph, pw = padded.shape
    out = np.zeros(padded.shape, dtype=np.float64)
    for y0 in range(0, ph, tile):
        for x0 in range(0, pw, tile):
            ya, yb = max(0, y0 - halo), min(ph, y0 + tile + halo)
            xa, xb = max(0, x0 - halo), min(pw, x0 + tile + halo)
            dens = _run(model, padded[ya:yb, xa:xb])
            y1, x1 = min(ph, y0 + tile), min(pw, x0 + tile)
            out[y0:y1, x0:x1] = dens[y0 - ya : y1 - ya, x0 - xa : x1 - xa]
    return out[:h, :w]


def count_field(model: CountNet, image: np.ndarray, tile_above: int = 64) -> float:
    """Raw (unrounded) count; fields larger than `tile_above` px are tiled."""
    if max(image.shape) > tile_above:
        return float(predict_density_tiled(model, image).sum())
    return float(predict_density(model, image).sum())
