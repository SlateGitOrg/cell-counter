import numpy as np
import pytest

from cell_counter.synth import TILE_SIZE, generate_field
from cell_counter.tiling import count_field, predict_density, predict_density_tiled


def _fields(n=8):
    return [
        generate_field(np.random.default_rng([9, i]), size=TILE_SIZE, count=c).image
        for i, c in enumerate([5, 20, 45, 70, 100, 130, 150, 90][:n])
    ]


def test_tiled_count_is_within_one_percent_of_whole_field(model):
    for img in _fields():
        whole = predict_density(model, img).sum()
        tiled = predict_density_tiled(model, img).sum()
        assert tiled == pytest.approx(whole, rel=0.01)


def test_tiled_map_matches_whole_map_pixel_for_pixel(model):
    img = _fields()[4]
    whole, tiled = predict_density(model, img), predict_density_tiled(model, img)
    assert tiled.shape == whole.shape == (TILE_SIZE, TILE_SIZE)
    assert np.abs(tiled - whole).max() < 1e-5 * max(1.0, whole.max())


def test_a_halo_that_is_too_small_visibly_breaks_the_match(model):
    img = _fields()[5]
    whole = predict_density(model, img)
    no_halo = predict_density_tiled(model, img, tile=16, halo=0)
    assert np.abs(no_halo - whole).max() > 1e-3


def test_non_square_and_non_multiple_of_four_fields(model):
    img = generate_field(3, size=TILE_SIZE, count=60).image[:70, :99]
    whole, tiled = predict_density(model, img), predict_density_tiled(model, img)
    assert whole.shape == tiled.shape == (70, 99)
    assert tiled.sum() == pytest.approx(whole.sum(), rel=0.01)


@pytest.mark.parametrize("tile,halo", [(30, 32), (32, 30), (0, 32), (32, -4)])
def test_invalid_tile_or_halo_is_rejected(model, tile, halo):
    with pytest.raises(ValueError):
        predict_density_tiled(model, np.zeros((64, 64), dtype=np.float32), tile=tile, halo=halo)


def test_count_field_tiles_large_inputs_and_matches_whole_pass(model):
    img = _fields()[3]
    assert count_field(model, img) == pytest.approx(predict_density(model, img).sum(), rel=0.01)
    small = generate_field(1, count=40).image
    assert count_field(model, small) == pytest.approx(predict_density(model, small).sum())
