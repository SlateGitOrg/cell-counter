import numpy as np
import pytest

from cell_counter.metrics import (
    game,
    game_mean,
    grid_sums,
    mae,
    mean_abs_relative_error,
    mean_signed_relative_error,
    signed_relative_error,
    stratify,
)
from cell_counter.regimes import regime_mask, regime_of


def test_game0_equals_absolute_count_error():
    rng = np.random.default_rng(1)
    for _ in range(5):
        pred, true = rng.random((8, 8)), rng.random((8, 8))
        assert game(pred, true, 0) == pytest.approx(abs(pred.sum() - true.sum()))


def test_game1_on_hand_made_4x4_pair():
    true = np.array([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 2], [0, 0, 0, 0]], dtype=float)
    pred = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0], [0, 0, 0, 2]], dtype=float)
    # quadrant sums true: [[1, 0], [0, 2]]; pred: [[1, 1], [0, 2]] -> 0 + 1 + 0 + 0 = 1
    assert grid_sums(true, 1).tolist() == [[1.0, 0.0], [0.0, 2.0]]
    assert grid_sums(pred, 1).tolist() == [[1.0, 1.0], [0.0, 2.0]]
    assert game(pred, true, 1) == 1.0
    # at L=2 each pixel is its own cell: 1 + 1 + 1 + 2 + 2 = 7
    assert game(pred, true, 2) == 7.0
    assert game(pred, true, 0) == 1.0  # 4 predicted vs 3 true


def test_game_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        game(np.zeros((4, 4)), np.zeros((4, 5)), 1)


def test_game_is_zero_for_identical_maps_and_grows_with_level():
    rng = np.random.default_rng(5)
    a = rng.random((16, 16))
    b = a[::-1].copy()  # same mass, mirrored: the total is right, the places are wrong
    assert game(a, a, 3) == 0.0
    assert game(a, b, 0) == pytest.approx(0.0, abs=1e-9)
    assert game(a, b, 1) <= game(a, b, 2) + 1e-9 <= game(a, b, 3) + 2e-9
    assert game(a, b, 2) > 0


def test_game_mean_averages_over_images():
    t = np.zeros((2, 4, 4))
    p = np.zeros((2, 4, 4))
    p[0, 0, 0] = 2.0
    assert game_mean(p, t, 0) == 1.0


def test_grid_sums_handles_sizes_not_divisible_by_the_grid():
    m = np.ones((5, 7))
    cells = grid_sums(m, 1)
    assert cells.sum() == 35.0
    assert cells.shape == (2, 2)


def test_mae_and_relative_errors():
    pred, true = np.array([8.0, 33.0]), np.array([10.0, 30.0])
    assert mae(pred, true) == 2.5
    assert signed_relative_error(pred, true).tolist() == pytest.approx([-0.2, 0.1])
    assert mean_signed_relative_error(pred, true) == pytest.approx(-0.05)
    assert mean_abs_relative_error(pred, true) == pytest.approx(0.15)


def test_regime_boundaries():
    assert [regime_of(c) for c in (5, 20, 21, 60, 61, 150)] == [
        "sparse",
        "sparse",
        "medium",
        "medium",
        "confluent",
        "confluent",
    ]
    assert regime_mask(np.array([10, 30, 90]), "medium").tolist() == [False, True, False]
    with pytest.raises(ValueError):
        regime_mask(np.array([1]), "dense")


def test_stratify_splits_by_true_count_and_averages_extras():
    true = np.array([10, 20, 30, 100, 120])
    pred = np.array([10, 22, 27, 80, 108])
    out = stratify(pred, true, {"game": np.array([1.0, 3.0, 5.0, 7.0, 9.0])})
    assert out["sparse"]["n"] == 2 and out["sparse"]["mae"] == 1.0
    assert out["sparse"]["game"] == 2.0
    assert out["medium"]["mae"] == 3.0 and out["medium"]["signed"] == pytest.approx(-0.1)
    assert out["confluent"]["mae"] == 16.0
    assert out["confluent"]["signed"] == pytest.approx((-0.2 - 0.1) / 2)
