"""Tests de la variable de contrôle géométrique (prix et Greeks)."""

from __future__ import annotations

import warnings

import numpy as np

from generate_dataset import (
    geometric_asian_call_discrete,
    geometric_asian_greeks_discrete,
    monte_carlo_asian_call_gpu,
    sample_option_parameters,
)


def test_geometric_greeks_match_finite_differences():
    p = sample_option_parameters(200, seed=3)
    g = geometric_asian_greeks_discrete(*p.T, n_steps=50)
    for key, col, h in (("delta", 0, 1e-3), ("vega", 4, 1e-5)):
        up, dn = p.copy(), p.copy()
        up[:, col] += h
        dn[:, col] -= h
        fd = (geometric_asian_call_discrete(*up.T) - geometric_asian_call_discrete(*dn.T)) / (2 * h)
        np.testing.assert_allclose(g[key], fd, atol=1e-4)


def test_control_variate_is_unbiased():
    p = sample_option_parameters(64, seed=5)
    common = dict(n_paths=400_000, compute_greeks=True, chunk_size=32)
    a = monte_carlo_asian_call_gpu(p, control_variate=False, seed=1, **common)
    b = monte_carlo_asian_call_gpu(p, control_variate=True, seed=2, **common)
    for k, tol in (("price", 2e-3), ("delta", 2e-4), ("vega", 2e-2), ("gamma", 5e-5)):
        se = np.hypot(a[f"{k}_se"], b[f"{k}_se"])
        assert np.all(np.abs(a[k] - b[k]) <= 5 * se + tol), k


def test_control_variate_divides_price_se_by_three():
    p = sample_option_parameters(256, seed=8)
    raw = monte_carlo_asian_call_gpu(p, n_paths=20_000, control_variate=False, seed=8)
    cv = monte_carlo_asian_call_gpu(p, n_paths=20_000, control_variate=True, seed=8)
    assert cv["price_se"].mean() < raw["price_se"].mean() / 3


def test_deep_otm_gives_finite_values():
    p = np.array([[50.0, 150.0, 0.1, 0.01, 0.10]])
    out = monte_carlo_asian_call_gpu(p, n_paths=10_000, compute_greeks=True)
    assert all(np.isfinite(v).all() for v in out.values())
    assert out["price"][0] >= 0.0


def test_control_variate_helps_with_few_paths():
    """Le contrôle doit rester actif quand peu de trajectoires finissent dans la monnaie."""
    p = sample_option_parameters(1_000, seed=6)
    ref = monte_carlo_asian_call_gpu(p, n_paths=200_000, seed=60)["price"]
    rmse = {
        cv: np.sqrt(np.mean((monte_carlo_asian_call_gpu(p, n_paths=200, control_variate=cv, seed=6)["price"] - ref) ** 2))
        for cv in (False, True)
    }
    assert rmse[True] < rmse[False] / 4


def test_read_only_parameters_do_not_warn():
    """Les tableaux issus de pandas sont en lecture seule : ils doivent être acceptés sans avertissement."""
    p = sample_option_parameters(4, seed=1)
    p.setflags(write=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        monte_carlo_asian_call_gpu(p, n_paths=100)
