import numpy as np
import pytest

from cell_counter.classical import ClassicalCounter, component_areas, otsu_threshold
from cell_counter.synth import generate_field, stack


def _brute_force_otsu(values, bins=256):
    hist, edges = np.histogram(values, bins=bins)
    best_edge, best_var = None, -1.0
    for e in edges[1:-1]:
        lo, hi = values[values < e], values[values >= e]
        if len(lo) == 0 or len(hi) == 0:
            continue
        var = (len(lo) / len(values)) * (len(hi) / len(values)) * (lo.mean() - hi.mean()) ** 2
        if var > best_var:
            best_edge, best_var = e, var
    return best_edge


def test_otsu_equals_brute_force_maximiser_on_bimodal_histogram():
    rng = np.random.default_rng(0)
    values = np.concatenate([rng.normal(0.2, 0.05, 6000), rng.normal(0.75, 0.08, 2500)])
    assert otsu_threshold(values) == pytest.approx(_brute_force_otsu(values))
    assert 0.3 < otsu_threshold(values) < 0.6


def test_otsu_equals_brute_force_on_skewed_data():
    rng = np.random.default_rng(1)
    values = np.concatenate([rng.normal(0.1, 0.03, 9000), rng.normal(0.5, 0.2, 300)])
    assert otsu_threshold(values, bins=64) == pytest.approx(_brute_force_otsu(values, 64))


def test_otsu_on_constant_image_does_not_crash():
    assert np.isfinite(otsu_threshold(np.full((8, 8), 0.5)))


def test_component_areas_uses_4_connectivity():
    mask = np.zeros((6, 6), dtype=bool)
    mask[0:2, 0:2] = True  # area 4
    mask[3, 3] = mask[4, 4] = True  # diagonal neighbours: two separate components
    assert sorted(component_areas(mask).tolist()) == [1, 1, 4]
    assert component_areas(np.zeros((3, 3), dtype=bool)).size == 0


def test_area_split_counts_a_large_blob_as_several_nuclei():
    cc = ClassicalCounter(single_area=20.0, blur_sigma=0.1, split_ratio=2.0)
    img = np.zeros((40, 40))
    img[2:7, 2:6] = 1.0  # area 20: one nucleus
    img[20:30, 10:22] = 1.0  # area 120: six nuclei
    assert cc.count(img) == 1 + 6


def test_fit_measures_median_single_nucleus_area(splits):
    sparse = splits.train.images[splits.train.counts <= 20]
    cc = ClassicalCounter().fit(sparse)
    assert 10 < cc.single_area < 60


def test_fit_rejects_empty_input():
    with pytest.raises(ValueError):
        ClassicalCounter().fit(np.zeros((2, 1, 2)))  # every component is below min_area


def test_baseline_is_near_perfect_on_separated_nuclei(classical):
    fields = [
        generate_field(np.random.default_rng([1, i]), count=5 + i % 16, min_dist=8.0)
        for i in range(40)
    ]
    ds = stack(fields)
    err = np.abs(classical.count_many(ds.images) - ds.counts)
    assert err.mean() <= 0.5


def test_baseline_undercounts_confluent_fields(results):
    assert results["classical"]["confluent"]["signed"] <= -0.20


def test_baseline_undercount_grows_with_density(results):
    s = [results["classical"][r]["signed"] for r in ("sparse", "medium", "confluent")]
    assert s[0] > s[1] > s[2]
