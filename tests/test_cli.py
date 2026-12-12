import re
from pathlib import Path

import numpy as np
import pytest

from cell_counter import cli
from cell_counter.evaluation import make_splits
from cell_counter.synth import generate_field
from cell_counter.training import save_model

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _clean(text: str) -> str:
    return " ".join(ANSI.sub("", text).split())


@pytest.fixture
def checkpoint(tmp_path, model):
    path = tmp_path / "model.pt"
    save_model(model, path)
    return path


def test_synth_writes_field_and_dots(tmp_path, capsys):
    out = tmp_path / "f.npy"
    assert cli.main(["synth", "--out", str(out), "--count", "25", "--seed", "3"]) == 0
    assert np.load(out).shape == (64, 64)
    assert np.load(tmp_path / "f.dots.npy").shape == (25, 2)
    assert "25 nuclei" in _clean(capsys.readouterr().out)


def test_synth_is_reproducible(tmp_path):
    a, b = tmp_path / "a.npy", tmp_path / "b.npy"
    cli.main(["synth", "--out", str(a), "--count", "40", "--seed", "8"])
    cli.main(["synth", "--out", str(b), "--count", "40", "--seed", "8"])
    assert np.array_equal(np.load(a), np.load(b))


def test_count_prints_rounded_count_and_raw_sum(tmp_path, checkpoint, capsys):
    f = generate_field(21, count=80)
    path = tmp_path / "field.npy"
    np.save(path, f.image)
    assert cli.main(["count", str(path), "--model", str(checkpoint)]) == 0
    m = re.fullmatch(r"count: (\d+) \(raw sum (\d+\.\d{2})\)", _clean(capsys.readouterr().out))
    assert m, "unexpected output format"
    assert int(m.group(1)) == round(float(m.group(2)))
    # error over training seeds 0-2 was 0.2-2.8 nuclei; 8 leaves ~3x headroom
    assert abs(int(m.group(1)) - 80) <= 8


def test_count_tiles_a_large_field(tmp_path, checkpoint, capsys):
    f = generate_field(22, size=128, count=60)
    path = tmp_path / "big.npy"
    np.save(path, f.image)
    assert cli.main(["count", str(path), "--model", str(checkpoint)]) == 0
    assert "count:" in capsys.readouterr().out


def test_count_rejects_non_2d_input(tmp_path, checkpoint, capsys):
    path = tmp_path / "bad.npy"
    np.save(path, np.zeros((2, 8, 8)))
    assert cli.main(["count", str(path), "--model", str(checkpoint)]) == 2
    assert "expected a 2-D field" in capsys.readouterr().err


def test_evaluate_prints_one_row_per_regime(checkpoint, capsys, monkeypatch):
    monkeypatch.setattr(cli, "make_splits", lambda seed: make_splits(seed, 24, 6, 12))
    assert cli.main(["evaluate", "--model", str(checkpoint)]) == 0
    out = _clean(capsys.readouterr().out)
    for regime in ("sparse", "medium", "confluent"):
        assert re.search(rf"{regime} 4 ", out)
    assert "GAME(2)" in out


def test_train_writes_a_loadable_checkpoint(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cli, "make_splits", lambda seed: make_splits(seed, 12, 6, 6))
    out = tmp_path / "m.pt"
    assert cli.main(["train", "--out", str(out), "--epochs", "1"]) == 0
    assert out.stat().st_size > 0
    assert "best epoch 1" in capsys.readouterr().out


def test_unknown_command_is_an_argparse_error():
    with pytest.raises(SystemExit) as e:
        cli.main(["frobnicate"])
    assert e.value.code == 2


def test_committed_sample_field_is_small_and_matches_the_generator():
    root = Path(__file__).resolve().parent.parent / "data"
    sample = root / "sample_field.npy"
    assert sample.stat().st_size < 50_000
    arr = np.load(sample)
    ref = generate_field(7, count=72)
    assert arr.shape == (64, 64) and np.allclose(arr, ref.image, atol=1e-4)
    assert len(np.load(root / "sample_field.dots.npy")) == 72


def test_network_recovers_the_count_of_the_committed_sample(model):
    from cell_counter.tiling import count_field

    sample = np.load(Path(__file__).resolve().parent.parent / "data" / "sample_field.npy")
    # error over training seeds 0-2 was 0.5-2.7 nuclei; 7 leaves ~2.5x headroom
    assert abs(count_field(model, sample) - 72) <= 7


def test_count_reports_a_missing_checkpoint_cleanly(tmp_path, capsys):
    path = tmp_path / "f.npy"
    np.save(path, np.zeros((16, 16)))
    assert cli.main(["count", str(path), "--model", str(tmp_path / "nope.pt")]) == 2
    assert "cannot load checkpoint" in capsys.readouterr().err


def test_count_reports_a_corrupt_checkpoint_cleanly(tmp_path, capsys):
    path = tmp_path / "f.npy"
    np.save(path, np.zeros((16, 16)))
    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"not a checkpoint")
    assert cli.main(["count", str(path), "--model", str(bad)]) == 2
    assert "cannot load checkpoint" in capsys.readouterr().err
