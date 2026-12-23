"""Tests mathématiques et numériques du moteur Monte Carlo GPU & des bornes analytiques."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

from generate_dataset import (
    black_scholes_call,
    black_scholes_greeks,
    geometric_asian_call_discrete,
    monte_carlo_asian_call_cpu_numpy,
    monte_carlo_asian_call_gpu,
    sample_option_parameters,
)


@pytest.mark.parametrize("control_variate", [False, True])
def test_asian_m1_matches_black_scholes_price_and_greeks(control_variate):
    """Pour M=1 date d'observation (t_1 = T), le Call Asiatique est identique au Call Européen BS."""
    params = np.array(
        [
            [100.0, 100.0, 1.0, 0.03, 0.25],  # ATM
            [120.0, 100.0, 0.5, 0.04, 0.20],  # ITM
            [85.0, 100.0, 1.5, 0.02, 0.35],   # OTM
        ],
        dtype=np.float64,
    )
    bs_price = black_scholes_call(*params.T)
    bs_g = black_scholes_greeks(*params.T)

    mc = monte_carlo_asian_call_gpu(
        params=params,
        n_paths=400_000,
        n_steps=1,
        antithetic=True,
        compute_greeks=True,
        gamma_rel_bump=0.01,
        chunk_size=16,
        seed=123,
        control_variate=control_variate,
    )

    np.testing.assert_allclose(mc["price"], bs_price, atol=0.05, rtol=5e-3)
    np.testing.assert_allclose(mc["delta"], bs_g["delta"], atol=5e-3, rtol=1e-2)
    np.testing.assert_allclose(mc["vega"], bs_g["vega"], atol=0.25, rtol=1e-2)
    np.testing.assert_allclose(mc["gamma"], bs_g["gamma"], atol=2e-3, rtol=5e-2)


def test_antithetic_reduces_standard_error():
    """Les variables antithétiques doivent réduire l'erreur standard MC à nombre de trajectoires égal."""
    params = sample_option_parameters(n_samples=64, seed=7)
    mc_crude = monte_carlo_asian_call_gpu(
        params=params, n_paths=40_000, n_steps=50, antithetic=False, control_variate=False, seed=7
    )
    mc_anti = monte_carlo_asian_call_gpu(
        params=params, n_paths=40_000, n_steps=50, antithetic=True, control_variate=False, seed=7
    )
    assert mc_anti["price_se"].mean() < 0.70 * mc_crude["price_se"].mean()


def test_no_arbitrage_bounds_discrete_asian_m50():
    """Vérifie 0 <= C_Geom <= C_Asian <= C_BS et 0 <= Delta <= 1 pour M=50."""
    params = sample_option_parameters(n_samples=128, seed=99)
    bs_price = black_scholes_call(*params.T)
    geom_price = geometric_asian_call_discrete(*params.T, n_steps=50)
    mc = monte_carlo_asian_call_gpu(
        params=params, n_paths=100_000, n_steps=50, antithetic=True, compute_greeks=True, seed=99
    )

    # Tolérance statistique 4*SE pour bruit MC résiduel
    assert np.all(mc["price"] >= -1e-9)
    assert np.all(mc["price"] >= geom_price - 4.0 * mc["price_se"] - 1e-4)
    assert np.all(mc["price"] <= bs_price + 4.0 * mc["price_se"] + 1e-4)
    assert np.all(mc["delta"] >= -1e-6)
    assert np.all(mc["delta"] <= 1.0 + 1e-3)
    assert np.all(mc["gamma"] >= -1e-5)


def test_cpu_numpy_and_gpu_pytorch_consistency():
    """Les implémentations MC GPU (PyTorch) et MC CPU (NumPy) doivent converger vers les mêmes prix."""
    params = np.array(
        [
            [100.0, 100.0, 1.0, 0.03, 0.25],
            [115.0, 95.0, 1.5, 0.02, 0.30],
            [80.0, 110.0, 0.75, 0.04, 0.40],
        ],
        dtype=np.float64,
    )
    mc_gpu = monte_carlo_asian_call_gpu(params, n_paths=200_000, n_steps=50, seed=11)
    mc_cpu = monte_carlo_asian_call_cpu_numpy(params, n_paths=80_000, n_steps=50, seed=22)
    np.testing.assert_allclose(mc_cpu, mc_gpu["price"], atol=0.12, rtol=1.5e-2)


def test_reproducibility_fixed_seed():
    """Deux appels avec la même graine doivent produire des résultats bit-à-bit identiques."""
    params = sample_option_parameters(n_samples=16, seed=42)
    r1 = monte_carlo_asian_call_gpu(params, n_paths=10_000, n_steps=50, compute_greeks=True, seed=42)
    r2 = monte_carlo_asian_call_gpu(params, n_paths=10_000, n_steps=50, compute_greeks=True, seed=42)
    for key in ("price", "price_se", "delta", "vega", "gamma"):
        np.testing.assert_array_equal(r1[key], r2[key])


def test_silu_gives_nonzero_gamma_while_relu_gives_zero_gamma():
    """Vérifie que SiLU produit un Gamma non nul via autograd alors que ReLU donne Gamma = 0."""
    from Deep_Pricing_Asian_Options import AsianPricingNet, compute_autograd_greeks

    torch.manual_seed(42)
    x_mean = np.array([100.0, 100.0, 1.0, 0.03, 0.3])
    x_std = np.array([28.0, 28.0, 0.55, 0.01, 0.11])
    x_probe = np.array(
        [
            [100.0, 100.0, 1.0, 0.03, 0.25],
            [110.0, 95.0, 0.8, 0.02, 0.30],
            [90.0, 105.0, 1.5, 0.04, 0.20],
        ],
        dtype=np.float64,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    net_silu = AsianPricingNet(x_mean, x_std, 12.0, 15.0, activation="silu", positive_output=True).to(device)
    net_relu = AsianPricingNet(x_mean, x_std, 12.0, 15.0, activation="relu", positive_output=False).to(device)

    g_silu = compute_autograd_greeks(net_silu, x_probe, device=device)
    g_relu = compute_autograd_greeks(net_relu, x_probe, device=device)

    assert np.all(g_silu["price"] > 0.0)
    assert np.all(np.abs(g_silu["gamma"]) > 1e-7)
    np.testing.assert_allclose(g_relu["gamma"], 0.0, atol=1e-7)



def test_autograd_greeks_accept_read_only_parameters():
    """Les tableaux issus de pandas sont en lecture seule : pas d'avertissement attendu."""
    from model import AsianPricingNet, compute_autograd_greeks

    x = sample_option_parameters(4, seed=1)
    model = AsianPricingNet(x_mean=x.mean(0), x_std=x.std(0), y_mean=10.0, y_std=5.0)
    x.setflags(write=False)
    torch.set_warn_always(True)  # sinon PyTorch n'avertit qu'une fois par processus
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            compute_autograd_greeks(model, x, torch.device("cpu"))
    finally:
        torch.set_warn_always(False)
