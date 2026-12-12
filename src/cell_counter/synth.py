"""Seeded synthetic fluorescence fields with dot annotations at nucleus centres.

Realistic properties, all deterministic given the seed:

* nuclei are rotated elliptical Gaussian blobs whose radius (taken as two standard deviations
  along the major axis) is 2-4 px, with per-nucleus brightness;
* up to 60 nuclei are placed uniformly; above that placement is clustered by a Thomas process
  (Gaussian offspring scattered around parent points), which is what a confluent patch looks like;
* the image gets vignetting, out-of-focus haze (a blurred copy of the in-focus signal), Poisson
  shot noise and Gaussian read noise.

Rendering is additive, so overlapping nuclei merge into one bright blob. That is the effect that
makes threshold-and-label pipelines undercount.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from .regimes import REGIME_RANGES, REGIMES

TRAIN_SIZE = 64
TILE_SIZE = 128
MIN_COUNT = 5
MAX_COUNT = 150


@dataclass(frozen=True)
class SynthConfig:
    """Generator parameters (tuned so the confluent undercount is clearly visible)."""

    radius: tuple[float, float] = (2.0, 4.0)
    minor_ratio: tuple[float, float] = (0.6, 1.0)
    brightness: tuple[float, float] = (0.7, 1.0)
    cluster_above: int = 60
    cluster_sigma: float = 6.0
    parents_per_nuclei: float = 0.08
    edge_margin: float = 2.0
    background: float = 0.05
    haze_sigma: float = 7.0
    haze_gain: float = 0.5
    vignette: tuple[float, float] = (0.1, 0.25)
    photons: float = 60.0
    read_noise: float = 0.02


DEFAULT_CONFIG = SynthConfig()


@dataclass(frozen=True)
class Field:
    """One synthetic field: image plus the dot annotations that define its true count."""

    image: np.ndarray
    dots: np.ndarray = field(repr=False)

    @property
    def count(self) -> int:
        return len(self.dots)


@dataclass(frozen=True)
class Dataset:
    """A stack of fields of equal size."""

    images: np.ndarray
    dots: list[np.ndarray] = field(repr=False)
    counts: np.ndarray

    def __len__(self) -> int:
        return len(self.dots)


def _uniform_dots(
    rng: np.random.Generator, n: int, size: int, margin: float, min_dist: float
) -> np.ndarray:
    lo, hi = margin, size - 1 - margin
    if min_dist <= 0:
        return rng.uniform(lo, hi, size=(n, 2))
    placed: list[np.ndarray] = []
    for _ in range(200 * n):
        p = rng.uniform(lo, hi, size=2)
        if all(np.hypot(*(p - q)) >= min_dist for q in placed):
            placed.append(p)
            if len(placed) == n:
                return np.array(placed)
    raise ValueError(f"could not place {n} dots {min_dist} px apart in a {size}x{size} field")


def _clustered_dots(rng: np.random.Generator, n: int, size: int, cfg: SynthConfig) -> np.ndarray:
    """Thomas process conditioned on n points: each point picks a parent and a Gaussian offset."""
    lo, hi = cfg.edge_margin, size - 1 - cfg.edge_margin
    n_parents = max(2, int(round(cfg.parents_per_nuclei * n)))
    parents = rng.uniform(lo, hi, size=(n_parents, 2))
    out = np.empty((0, 2))
    for _ in range(200):
        if len(out) >= n:
            break
        pick = rng.integers(0, n_parents, size=n)
        pts = parents[pick] + rng.normal(0.0, cfg.cluster_sigma, size=(n, 2))
        inside = np.all((pts >= lo) & (pts <= hi), axis=1)
        out = np.vstack([out, pts[inside]])
    else:
        raise ValueError(
            f"could not place {n} clustered dots in a {size}x{size} field "
            f"(cluster_sigma={cfg.cluster_sigma} is too large for it)"
        )
    return out[:n]


def sample_dots(
    rng: np.random.Generator,
    n: int,
    size: int,
    cfg: SynthConfig = DEFAULT_CONFIG,
    min_dist: float = 0.0,
) -> np.ndarray:
    """Nucleus centres as an (n, 2) array of (row, col); clustered above `cfg.cluster_above`."""
    if n > cfg.cluster_above and min_dist <= 0:
        return _clustered_dots(rng, n, size, cfg)
    return _uniform_dots(rng, n, size, cfg.edge_margin, min_dist)


def render_nuclei(
    dots: np.ndarray, rng: np.random.Generator, size: int, cfg: SynthConfig = DEFAULT_CONFIG
) -> np.ndarray:
    """Noise-free additive rendering of elliptical Gaussian nuclei centred on `dots`."""
    n = len(dots)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    radius = rng.uniform(*cfg.radius, size=n)
    sigma_major = radius / 2.0
    sigma_minor = sigma_major * rng.uniform(*cfg.minor_ratio, size=n)
    theta = rng.uniform(0.0, np.pi, size=n)
    gain = rng.uniform(*cfg.brightness, size=n)
    dy = yy[None] - dots[:, 0, None, None]
    dx = xx[None] - dots[:, 1, None, None]
    cos, sin = np.cos(theta)[:, None, None], np.sin(theta)[:, None, None]
    u = dx * cos + dy * sin
    v = -dx * sin + dy * cos
    blobs = np.exp(
        -0.5 * ((u / sigma_major[:, None, None]) ** 2 + (v / sigma_minor[:, None, None]) ** 2)
    )
    return np.einsum("n,nyx->yx", gain, blobs)


def vignette(size: int, strength: float) -> np.ndarray:
    c = (size - 1) / 2.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    r2 = ((yy - c) ** 2 + (xx - c) ** 2) / (2 * c**2)
    return 1.0 - strength * r2


def generate_field(
    seed: int | np.random.Generator,
    size: int = TRAIN_SIZE,
    count: int | None = None,
    min_dist: float = 0.0,
    cfg: SynthConfig = DEFAULT_CONFIG,
) -> Field:
    """One field. `count` defaults to a uniform draw from 5-150."""
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    n = int(rng.integers(MIN_COUNT, MAX_COUNT + 1)) if count is None else int(count)
    if not MIN_COUNT <= n <= MAX_COUNT:
        raise ValueError(f"count must be within {MIN_COUNT}-{MAX_COUNT}, got {n}")
    dots = sample_dots(rng, n, size, cfg, min_dist)
    signal = render_nuclei(dots, rng, size, cfg)
    haze = cfg.haze_gain * ndimage.gaussian_filter(signal, cfg.haze_sigma, mode="constant")
    clean = (signal + haze + cfg.background) * vignette(size, rng.uniform(*cfg.vignette))
    noisy = rng.poisson(np.clip(clean, 0.0, None) * cfg.photons) / cfg.photons
    noisy = noisy + rng.normal(0.0, cfg.read_noise, size=clean.shape)
    return Field(image=noisy.astype(np.float32), dots=dots)


def generate_dataset(
    n_fields: int,
    seed: int,
    size: int = TRAIN_SIZE,
    cfg: SynthConfig = DEFAULT_CONFIG,
    stream: int = 0,
) -> Dataset:
    """`n_fields` fields cycling through the density regimes so every regime is represented.

    Field i uses its own generator `default_rng([seed, stream, i])`, so datasets with different
    `stream` values (train, validation, test) never share a field.
    """
    images, dots, counts = [], [], []
    for i in range(n_fields):
        rng = np.random.default_rng([seed, stream, i])
        lo, hi = REGIME_RANGES[REGIMES[i % len(REGIMES)]]
        f = generate_field(rng, size, int(rng.integers(lo, hi + 1)), cfg=cfg)
        images.append(f.image)
        dots.append(f.dots)
        counts.append(f.count)
    return Dataset(np.stack(images), dots, np.array(counts))


def stack(fields: list[Field]) -> Dataset:
    """Bundle already generated fields into a Dataset."""
    return Dataset(
        np.stack([f.image for f in fields]),
        [f.dots for f in fields],
        np.array([f.count for f in fields]),
    )
