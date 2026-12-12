"""Shared fixtures. The U-Net is trained once per session and reused by every test."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from cell_counter.evaluation import (
    evaluate,
    fit_classical,
    make_splits,
    train_on_splits,
)


@pytest.fixture(autouse=True)
def _fixed_seeds():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)


def pytest_configure(config):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


@pytest.fixture(scope="session")
def splits():
    return make_splits(seed=0)


@pytest.fixture(scope="session")
def trained(splits):
    torch.manual_seed(0)
    return train_on_splits(splits)


@pytest.fixture(scope="session")
def model(trained):
    return trained.model


@pytest.fixture(scope="session")
def classical(splits):
    return fit_classical(splits.train)


@pytest.fixture(scope="session")
def results(model, classical, splits):
    return evaluate(model, classical, splits.test)
