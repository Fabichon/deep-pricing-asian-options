"""Tests de l'entraînement différentiel (prix, Delta, Vega)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from generate_dataset import black_scholes_call, monte_carlo_asian_call_gpu, sample_option_parameters
from model import TrainingData, build_model, train_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_data(n: int, seed: int) -> TrainingData:
    X = sample_option_parameters(n, seed=seed)
    mc = monte_carlo_asian_call_gpu(X, n_paths=10_000, compute_greeks=True, seed=seed)
    return TrainingData(X=X, price=mc["price"], bs=black_scholes_call(*X.T), delta=mc["delta"], vega=mc["vega"])


@pytest.fixture(scope="module")
def tiny_data():
    return make_data(512, seed=1), make_data(512, seed=2)


def test_differential_loss_reduces_greek_error(tiny_data):
    train, val = tiny_data
    hists = {}
    for kind, lam in (("silu", 0.0), ("silu_diff", 1.0)):
        hists[kind] = train_model(
            build_model(kind, train, seed=42), train, val, DEVICE,
            n_updates=600, eval_every=100, lambda_delta=lam, lambda_vega=lam, seed=42,
        )
    for greek in ("delta", "vega"):
        assert hists["silu_diff"]["val_greeks_norm"][greek] < hists["silu"]["val_greeks_norm"][greek]


def test_differential_training_updates_every_weight(tiny_data):
    train, val = tiny_data
    model = build_model("silu_diff", train, seed=42)
    before = {k: v.detach().clone() for k, v in model.named_parameters()}
    train_model(model, train, val, DEVICE, n_updates=1, eval_every=1, lambda_delta=1.0, lambda_vega=1.0)
    for name, param in model.named_parameters():
        assert torch.isfinite(param).all(), name
        assert not torch.equal(param.detach().cpu(), before[name]), name


def test_training_set_smaller_than_batch(tiny_data):
    train, val = tiny_data
    small = train.subset(100)
    assert len(small.X) == len(small.vega) == 100
    hist = train_model(
        build_model("silu_diff", small, seed=42), small, val, DEVICE,
        n_updates=20, eval_every=10, batch_size=512, lambda_delta=1.0, lambda_vega=1.0,
    )
    assert len(hist["val_losses"]) == 2
    assert np.isfinite(hist["val_losses"]).all()
