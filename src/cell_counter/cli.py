"""Command line interface: synth, train, count, evaluate."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

from .evaluation import evaluate, fit_classical, format_table, make_splits, train_on_splits
from .synth import TRAIN_SIZE, generate_field
from .tiling import count_field
from .training import TrainConfig, configure_determinism, load_model, save_model


def _cmd_synth(args: argparse.Namespace) -> int:
    f = generate_field(args.seed, size=args.size, count=args.count)
    out = Path(args.out)
    np.save(out, f.image)
    dots_path = out.with_name(out.stem + ".dots.npy")
    np.save(dots_path, f.dots)
    print(f"wrote {out} ({args.size}x{args.size}, {f.count} nuclei) and {dots_path}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    configure_determinism()
    splits = make_splits(args.seed)
    result = train_on_splits(splits, TrainConfig(seed=args.seed, epochs=args.epochs))
    for h in result.history:
        print(f"epoch {int(h['epoch']):>2}  loss {h['loss']:.4f}  val MAE {h['val_mae']:.2f}")
    save_model(result.model, Path(args.out))
    print(f"best epoch {result.best_epoch}; saved {args.out}")
    return 0


def _cmd_count(args: argparse.Namespace) -> int:
    image = np.load(args.field)
    if image.ndim != 2:
        print(f"error: expected a 2-D field, got shape {image.shape}", file=sys.stderr)
        return 2
    try:
        model = load_model(Path(args.model))
    except (OSError, RuntimeError, pickle.UnpicklingError, EOFError) as exc:
        print(f"error: cannot load checkpoint {args.model}: {exc}", file=sys.stderr)
        return 2
    raw = count_field(model, image)
    print(f"count: {int(round(raw))}  (raw sum {raw:.2f})")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    configure_determinism()
    splits = make_splits(args.seed)
    model = load_model(Path(args.model))
    print(format_table(evaluate(model, fit_classical(splits.train), splits.test)))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cell-counter", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("synth", help="write a synthetic field (.npy) and its dot annotations")
    s.add_argument("--out", required=True, help="output .npy path for the image")
    s.add_argument("--count", type=int, default=None, help="number of nuclei (5-150)")
    s.add_argument("--size", type=int, default=TRAIN_SIZE, help="field size in pixels")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=_cmd_synth)

    t = sub.add_parser("train", help="train the U-Net on 400 synthetic fields")
    t.add_argument("--out", required=True, help="checkpoint path, for example model.pt")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    t.set_defaults(func=_cmd_train)

    c = sub.add_parser("count", help="count nuclei in a field stored as .npy")
    c.add_argument("field", help="2-D .npy array")
    c.add_argument("--model", required=True, help="checkpoint written by `train`")
    c.set_defaults(func=_cmd_count)

    e = sub.add_parser("evaluate", help="per-regime table on the 150 test fields")
    e.add_argument("--model", required=True)
    e.add_argument("--seed", type=int, default=0)
    e.set_defaults(func=_cmd_evaluate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
