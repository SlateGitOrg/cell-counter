import numpy as np
import pytest
import torch

from cell_counter.model import CountNet, build_model, parameter_count
from cell_counter.synth import generate_dataset
from cell_counter.training import TrainConfig, load_model, save_model, train


def test_parameter_budget_is_about_forty_six_thousand():
    assert 44_000 <= parameter_count(build_model()) <= 48_000


def test_output_is_non_negative_and_shape_preserving():
    m = build_model(0).eval()
    x = torch.randn(3, 1, 32, 48) * 3
    out = m(x)
    assert out.shape == (3, 1, 32, 48)
    assert (out > 0).all()


def test_count_is_sum_of_density_divided_by_scale():
    m = build_model(0).eval()
    x = torch.rand(1, 1, 32, 32)
    with torch.no_grad():
        assert float(m.density(x).sum()) == pytest.approx(float(m(x).sum() / m.scale), rel=1e-6)
    assert float(m.scale) == 100.0


def test_sizes_not_divisible_by_four_are_rejected():
    with pytest.raises(ValueError):
        build_model(0)(torch.zeros(1, 1, 30, 32))


def test_same_seed_gives_identical_initial_weights_and_different_seed_does_not():
    a, b, c = build_model(3), build_model(3), build_model(4)
    for (_, pa), (_, pb) in zip(a.state_dict().items(), b.state_dict().items(), strict=True):
        assert torch.equal(pa, pb)
    assert not torch.equal(a.enc0[0].weight, c.enc0[0].weight)


def test_same_seed_gives_identical_trained_weights():
    tr, va = generate_dataset(12, 5, stream=0), generate_dataset(6, 5, stream=1)
    cfg = TrainConfig(seed=2, epochs=1, batch_size=6)
    a, b = train(tr, va, cfg).model, train(tr, va, cfg).model
    for (_, pa), (_, pb) in zip(a.state_dict().items(), b.state_dict().items(), strict=True):
        assert torch.equal(pa, pb)


def test_checkpoint_round_trip(tmp_path, model):
    path = tmp_path / "m.pt"
    save_model(model, path)
    loaded = load_model(path)
    x = torch.rand(1, 1, 64, 64)
    with torch.no_grad():
        assert torch.equal(model(x), loaded(x))
    assert isinstance(loaded, CountNet)


def test_validation_mae_improves_over_training(trained):
    h = [e["val_mae"] for e in trained.history]
    assert min(h) < 0.2 * h[0]
    assert trained.best_epoch == int(np.argmin(h)) + 1
