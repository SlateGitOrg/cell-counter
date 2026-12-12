"""Claims about the trained network (seed 0), checked on the 150 held-out test fields."""

import numpy as np
import pytest

from cell_counter.metrics import mae
from cell_counter.regimes import REGIMES, regime_mask
from cell_counter.tiling import predict_density


def test_network_beats_baseline_on_confluent_fields_by_a_factor_of_two(results):
    net = results["network"]["confluent"]["mae"]
    cls = results["classical"]["confluent"]["mae"]
    assert net <= 0.5 * cls


def test_overall_mean_relative_error_is_at_most_ten_percent(results):
    assert results["overall_abs_rel"] <= 0.10


def test_confluent_counts_are_unbiased(results):
    assert abs(results["network"]["confluent"]["signed"]) <= 0.05


def test_network_beats_baseline_where_it_fails_and_stays_close_where_it_does_not(results):
    """Per-regime MAE ratio (network / classical), measured over training seeds 0-2.

    Sparse 1.65-2.70 (the baseline is near-perfect on separated nuclei, so no win is claimed
    there), medium 0.25-0.38, confluent 0.07-0.08. The bounds leave at least 1.4x headroom for
    platform-dependent weights.
    """
    ratio = {r: results["network"][r]["mae"] / results["classical"][r]["mae"] for r in REGIMES}
    assert ratio["sparse"] <= 4.0
    assert ratio["medium"] <= 0.75
    assert ratio["confluent"] <= 0.5


def test_network_localises_better_than_a_uniform_map_with_the_right_total(results):
    assert results["net_game"] < results["uniform_game"]
    for regime in ("sparse", "medium", "confluent"):
        row = results["network"][regime]
        assert row["game"] < row["uniform_game"]


def test_uniform_map_has_zero_game0(splits):
    from cell_counter.evaluation import uniform_density
    from cell_counter.metrics import game
    from cell_counter.targets import density_map

    shape = splits.test.images.shape[1:]
    for dots in splits.test.dots[:5]:
        u, t = uniform_density(len(dots), shape), density_map(dots, shape)
        assert game(u, t, 0) == pytest.approx(0.0, abs=1e-9)


def test_horizontally_flipped_fields_give_counts_within_three_percent(model, splits):
    imgs = splits.test.images
    orig = np.array([predict_density(model, im).sum() for im in imgs])
    flipped = np.array([predict_density(model, im[:, ::-1].copy()).sum() for im in imgs])
    rel = np.abs(flipped - orig) / orig
    # The brief's bound, applied to every field (no count-dependent relaxation). Inference averages
    # the map with the mirrored pass (tiling._run), so the real difference is float rounding.
    assert rel.max() <= 0.03
    assert rel.max() <= 1e-4


def test_stratification_covers_fifty_fields_per_regime(results, splits):
    assert [int(results["network"][r]["n"]) for r in ("sparse", "medium", "confluent")] == [50] * 3
    assert len(splits.train) == 400 and len(splits.val) == 100 and len(splits.test) == 150


def test_baseline_count_error_is_dominated_by_the_confluent_regime(results, splits):
    cls = results["classical_counts"]
    t = splits.test.counts
    errs = {r: mae(cls[regime_mask(t, r)], t[regime_mask(t, r)]) for r in ("sparse", "confluent")}
    assert errs["confluent"] > 10 * errs["sparse"]
