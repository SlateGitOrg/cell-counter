import numpy as np
import pytest

from cell_counter.targets import KERNEL_SIGMA, density_map


def test_kernel_sigma_is_one_and_a_half():
    assert KERNEL_SIGMA == 1.5


@pytest.mark.parametrize(
    "dot",
    [(32.0, 32.0), (0.0, 0.0), (0.4, 63.0), (63.0, 63.0), (63.0, 0.6), (0.9, 30.5), (31.7, 0.2)],
)
def test_single_dot_sums_to_one_even_at_edges_and_corners(dot):
    m = density_map(np.array([dot]), (64, 64))
    assert m.sum() == pytest.approx(1.0, abs=1e-5)
    assert m.min() >= 0


def test_random_dots_including_border_dots_sum_to_count():
    rng = np.random.default_rng(3)
    interior = rng.uniform(0, 63, size=(40, 2))
    border = np.array(
        [[0.0, 0.0], [0.5, 63.0], [63.0, 0.5], [62.5, 62.5], [1.0, 20.0], [20.0, 1.0]]
    )
    dots = np.vstack([interior, border])
    assert density_map(dots, (64, 64)).sum() == pytest.approx(len(dots), abs=1e-5)


def test_dots_outside_the_interior_still_conserve_mass_on_non_square_fields():
    dots = np.array([[1.0, 5.0], [10.0, 0.0], [3.0, 39.0]])
    assert density_map(dots, (12, 40)).sum() == pytest.approx(3.0, abs=1e-5)


def test_empty_annotation_gives_zero_map():
    m = density_map(np.zeros((0, 2)), (8, 8))
    assert m.shape == (8, 8)
    assert m.sum() == 0.0


def test_interior_kernel_matches_gaussian_ratios_and_peaks_at_the_dot():
    m = density_map(np.array([[32.0, 32.0]]), (64, 64))
    assert np.unravel_index(m.argmax(), m.shape) == (32, 32)
    assert m[32, 33] / m[32, 32] == pytest.approx(np.exp(-0.5 / 1.5**2), rel=1e-9)
    assert m[34, 32] / m[32, 32] == pytest.approx(np.exp(-2.0 / 1.5**2), rel=1e-9)


def test_truncated_kernel_is_renormalised_to_more_mass_per_pixel_at_the_edge():
    corner = density_map(np.array([[0.0, 0.0]]), (64, 64))
    centre = density_map(np.array([[32.0, 32.0]]), (64, 64))
    assert corner[0, 0] > 2.0 * centre[32, 32]


def test_two_dots_add():
    a = density_map(np.array([[10.0, 10.0]]), (32, 32))
    b = density_map(np.array([[20.0, 5.0]]), (32, 32))
    both = density_map(np.array([[10.0, 10.0], [20.0, 5.0]]), (32, 32))
    assert np.allclose(both, a + b)
