"""Tests du benchmark à précision égale."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from benchmark import break_even_options, find_equivalent_paths, run_benchmark
from generate_dataset import monte_carlo_asian_call_gpu, sample_option_parameters
from model import AsianPricingNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="module")
def reference():
    p = sample_option_parameters(128, seed=21)
    return p, monte_carlo_asian_call_gpu(p, n_paths=200_000, compute_greeks=True, chunk_size=64, seed=99)


def test_break_even():
    assert break_even_options(10.0, 1e-3, 0.0) == 10_000
    assert break_even_options(10.0, 1e-6, 1e-3) is None


def test_equivalent_paths_decrease_with_looser_target(reference):
    p, ref = reference
    tight = find_equivalent_paths(p, ref, {"price": 0.01}, DEVICE)
    loose = find_equivalent_paths(p, ref, {"price": 0.1}, DEVICE)
    assert loose["n_paths"] < tight["n_paths"]


def test_every_target_must_be_reached(reference):
    p, ref = reference
    out = find_equivalent_paths(p, ref, {"price": 0.1, "delta": 0.0}, DEVICE, path_grid=(1_000, 5_000))
    assert out["n_paths"] is None


def test_unreachable_target_returns_none(reference):
    p, ref = reference
    out = find_equivalent_paths(p, ref, {"price": 0.0}, DEVICE, path_grid=(100, 200))
    assert out["n_paths"] is None
    assert [c["n_paths"] for c in out["curve"]] == [100, 200]


def test_run_benchmark_is_json_serialisable():
    model = AsianPricingNet(np.full(5, 1.0), np.full(5, 50.0), 15.0, 20.0).to(DEVICE)
    X = sample_option_parameters(32, seed=4)
    out = run_benchmark(model, X, 10.0, 40.0, DEVICE, n_ref_options=32, n_ref_paths=2_000, sizes=(100,))
    json.dumps(out, allow_nan=False)
    for entry in out["comparisons"].values():
        assert {"nn_us_per_option", "analytic_us_per_option", "break_even_with_search"} <= set(entry)
    assert set(out["analytic_rmse"]) == {"price", "delta", "vega"}


def test_curve_pools_errors_over_seeds(reference):
    p, ref = reference
    single = [
        find_equivalent_paths(p, ref, {"price": 0.1}, DEVICE, path_grid=(1_000,), seeds=(s,))["curve"][0]["price"]
        for s in (1, 2)
    ]
    pooled = find_equivalent_paths(p, ref, {"price": 0.1}, DEVICE, path_grid=(1_000,), seeds=(1, 2))["curve"][0]["price"]
    assert pooled == pytest.approx(np.sqrt(np.mean(np.square(single))))
