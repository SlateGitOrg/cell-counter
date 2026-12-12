import numpy as np
import pytest
from scipy import ndimage

from cell_counter.regimes import REGIMES, regime_of
from cell_counter.synth import (
    DEFAULT_CONFIG,
    TILE_SIZE,
    TRAIN_SIZE,
    generate_dataset,
    generate_field,
    render_nuclei,
    sample_dots,
    vignette,
)


def _mean_nn_distance(dots):
    d = np.hypot(dots[:, None, 0] - dots[None, :, 0], dots[:, None, 1] - dots[None, :, 1])
    np.fill_diagonal(d, np.inf)
    return d.min(axis=1).mean()


def test_same_seed_same_field_and_different_seed_differs():
    a, b, c = generate_field(5, count=40), generate_field(5, count=40), generate_field(6, count=40)
    assert np.array_equal(a.image, b.image) and np.array_equal(a.dots, b.dots)
    assert not np.array_equal(a.image, c.image)


@pytest.mark.parametrize("size", [TRAIN_SIZE, TILE_SIZE])
def test_field_shape_dtype_and_annotation_count(size):
    f = generate_field(1, size=size, count=33)
    assert f.image.shape == (size, size) and f.image.dtype == np.float32
    assert f.count == 33 == len(f.dots)
    assert f.dots.min() >= 0 and f.dots.max() <= size - 1


@pytest.mark.parametrize("count", [4, 151])
def test_count_outside_5_to_150_is_rejected(count):
    with pytest.raises(ValueError):
        generate_field(0, count=count)


def test_default_counts_cover_the_documented_range():
    counts = [generate_field(s).count for s in range(60)]
    assert min(counts) >= 5 and max(counts) <= 150
    assert max(counts) - min(counts) > 60


def test_min_dist_is_respected():
    f = generate_field(2, count=20, min_dist=8.0)
    d = np.hypot(f.dots[:, None, 0] - f.dots[None, :, 0], f.dots[:, None, 1] - f.dots[None, :, 1])
    np.fill_diagonal(d, np.inf)
    assert d.min() >= 8.0


def test_impossible_placement_raises():
    with pytest.raises(ValueError):
        sample_dots(np.random.default_rng(0), 60, 32, DEFAULT_CONFIG, min_dist=12.0)


def test_high_density_placement_is_clustered_relative_to_uniform():
    clustered = [
        _mean_nn_distance(sample_dots(np.random.default_rng(s), 100, 64)) for s in range(10)
    ]
    rng = np.random.default_rng(0)
    uniform = [_mean_nn_distance(rng.uniform(2, 61, size=(100, 2))) for _ in range(10)]
    assert np.mean(clustered) < 0.85 * np.mean(uniform)


def test_dots_sit_on_nucleus_centres_of_the_noise_free_render():
    rng = np.random.default_rng(4)
    dots = sample_dots(rng, 15, 64, DEFAULT_CONFIG, min_dist=8.0)
    clean = render_nuclei(dots, rng, 64)
    for y, x in dots:
        y0, x0 = int(round(y)), int(round(x))
        win = clean[max(0, y0 - 3) : y0 + 4, max(0, x0 - 3) : x0 + 4]
        py, px = np.unravel_index(win.argmax(), win.shape)
        assert abs(py + max(0, y0 - 3) - y) <= 1.5 and abs(px + max(0, x0 - 3) - x) <= 1.5


def test_nuclei_are_rendered_additively():
    rng = np.random.default_rng(9)
    one = render_nuclei(np.array([[20.0, 20.0]]), np.random.default_rng(9), 40)
    two = render_nuclei(np.array([[20.0, 20.0], [20.0, 20.0]]), rng, 40)
    assert two.max() > one.max() * 1.2


def test_vignetting_dims_the_corners_and_leaves_the_centre():
    v = vignette(64, 0.2)
    assert v[31:33, 31:33].min() == pytest.approx(1.0, abs=1e-3)
    assert v[0, 0] == pytest.approx(0.8)
    assert v[0, 0] == v[-1, -1] == v[0, -1]


def test_poisson_and_read_noise_leave_a_small_nonzero_residual():
    f = generate_field(7, count=30)
    resid = f.image - ndimage.gaussian_filter(f.image, 1.0)
    assert 0.01 < resid.std() < 0.3
    assert f.image.std() > 0.05


def test_dataset_cycles_regimes_evenly_and_streams_do_not_overlap():
    ds = generate_dataset(150, seed=0, stream=2)
    assert len(ds) == 150 and ds.images.shape == (150, 64, 64)
    by_regime = [sum(regime_of(c) == r for c in ds.counts) for r in REGIMES]
    assert by_regime == [50, 50, 50]
    other = generate_dataset(6, seed=0, stream=1)
    assert not np.array_equal(ds.images[:6], other.images)
    again = generate_dataset(6, seed=0, stream=2)
    assert np.array_equal(ds.images[:6], again.images)


def test_clustered_placement_gives_up_instead_of_looping_forever():
    from dataclasses import replace

    cfg = replace(DEFAULT_CONFIG, cluster_sigma=1e7)
    with pytest.raises(ValueError, match="clustered dots"):
        sample_dots(np.random.default_rng(0), 100, 64, cfg)
