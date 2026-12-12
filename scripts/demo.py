"""Train the U-Net on 400 synthetic fields and print the per-regime comparison table."""

from __future__ import annotations

from cell_counter.evaluation import (
    evaluate,
    fit_classical,
    format_table,
    make_splits,
    train_on_splits,
)
from cell_counter.training import configure_determinism


def main() -> None:
    configure_determinism()
    splits = make_splits(seed=0)
    classical = fit_classical(splits.train)
    print(
        f"data: {len(splits.train)} train / {len(splits.val)} val / {len(splits.test)} test fields"
        f" (64x64, synthetic); baseline single-nucleus area {classical.single_area:.0f} px"
    )
    result = train_on_splits(splits)
    print(f"trained 6 epochs, best validation epoch {result.best_epoch}")
    print()
    print(format_table(evaluate(result.model, classical, splits.test)))


if __name__ == "__main__":
    main()
