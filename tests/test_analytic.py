"""Tests de la borne inférieure par conditionnement (Curran, Rogers & Shi)."""

from __future__ import annotations

import numpy as np
import torch

from analytic import conditional_lower_bound
from generate_dataset import (
    black_scholes_call,
    black_scholes_greeks,
    geometric_asian_call_discrete,
    monte_carlo_asian_call_gpu,
    sample_option_parameters,
)

CPU = torch.device("cpu")


def bound(p, **kwargs):
    return conditional_lower_bound(p, CPU, dtype=torch.float64, **kwargs)


def test_single_date_is_black_scholes():
    p = sample_option_parameters(200, seed=1)
    out, greeks = bound(p, n_steps=1), black_scholes_greeks(*p.T)
    np.testing.assert_allclose(out["price"], black_scholes_call(*p.T), atol=1e-9)
    for key in ("delta", "vega", "gamma"):
        np.testing.assert_allclose(out[key], greeks[key], atol=1e-8)


def test_bound_lies_between_geometric_price_and_monte_carlo():
    p = sample_option_parameters(300, seed=2)
    mc = monte_carlo_asian_call_gpu(p, n_paths=200_000, chunk_size=100, seed=2)
    price = bound(p)["price"]
    assert np.all(price >= geometric_asian_call_discrete(*p.T) - 1e-9)
    assert np.all(price <= mc["price"] + 5 * mc["price_se"] + 1e-3)
    assert np.sqrt(np.mean((price - mc["price"]) ** 2)) < 0.02


def test_bound_greeks_match_finite_differences():
    p = sample_option_parameters(200, seed=3)
    out = bound(p)

    def shifted(col, h, key):
        up, dn = p.copy(), p.copy()
        up[:, col] += h
        dn[:, col] -= h
        return (bound(up)[key] - bound(dn)[key]) / (2 * h)

    np.testing.assert_allclose(out["delta"], shifted(0, 1e-3, "price"), atol=1e-6)
    np.testing.assert_allclose(out["vega"], shifted(4, 1e-5, "price"), atol=1e-4)
    np.testing.assert_allclose(out["gamma"], shifted(0, 1e-3, "delta"), atol=1e-6)
