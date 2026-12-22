"""
Moteur Monte Carlo vectorisé sur GPU (PyTorch) pour options Call Asiatiques arithmétiques
=========================================================================================
Génère le dataset de vérité terrain reproductible (prix + erreur standard MC + bornes
analytiques BS/Géométrique + Greeks pathwise Delta/Vega et Gamma CRN mixte).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

# Domaine de paramètres par défaut (identique à deep-pricing-black-scholes pour comparabilité)
PARAM_BOUNDS: Dict[str, Tuple[float, float]] = {
    "Spot_Price": (50.0, 150.0),
    "Strike_Price": (50.0, 150.0),
    "Maturity_Time": (0.1, 2.0),
    "Risk_Free_Rate": (0.01, 0.05),
    "Volatility": (0.10, 0.50),
}

FEATURE_COLUMNS = [
    "Spot_Price",
    "Strike_Price",
    "Maturity_Time",
    "Risk_Free_Rate",
    "Volatility",
]


def set_all_seeds(seed: int = 42) -> None:
    """Fixe toutes les graines aléatoires (NumPy, PyTorch CPU & CUDA)."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def black_scholes_call(
    S: np.ndarray,
    K: np.ndarray,
    T: np.ndarray,
    r: np.ndarray,
    sigma: np.ndarray,
) -> np.ndarray:
    """Formule fermée de Black-Scholes pour un Call européen (borne supérieure de l'Asiatique pour r >= 0)."""
    S = np.asarray(S, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)

    vol_sqrt_t = np.maximum(sigma * np.sqrt(T), 1e-12)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def black_scholes_greeks(
    S: np.ndarray,
    K: np.ndarray,
    T: np.ndarray,
    r: np.ndarray,
    sigma: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Greeks analytiques de Black-Scholes (Delta, Vega, Gamma) — utiles pour validation à M=1."""
    S = np.asarray(S, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)

    sqrt_t = np.sqrt(T)
    vol_sqrt_t = np.maximum(sigma * sqrt_t, 1e-12)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / vol_sqrt_t
    pdf_d1 = norm.pdf(d1)
    return {
        "delta": norm.cdf(d1),
        "vega": S * pdf_d1 * sqrt_t,
        "gamma": pdf_d1 / (S * vol_sqrt_t),
    }


def geometric_asian_call_discrete(
    S: np.ndarray,
    K: np.ndarray,
    T: np.ndarray,
    r: np.ndarray,
    sigma: np.ndarray,
    n_steps: int = 50,
) -> np.ndarray:
    """
    Formule fermée exacte du Call Asiatique géométrique à moyenne discrète (Kemna & Vorst, 1990).
    Borne inférieure théorique stricte du Call Asiatique arithmétique (inégalité AM-GM).
    """
    S = np.asarray(S, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)

    m = float(n_steps)
    sigma_g = sigma * np.sqrt((m + 1.0) * (2.0 * m + 1.0) / (6.0 * m * m))
    mu_g = (r - 0.5 * sigma**2) * ((m + 1.0) / (2.0 * m)) + 0.5 * sigma_g**2

    vol_sqrt_t = np.maximum(sigma_g * np.sqrt(T), 1e-12)
    d1 = (np.log(S / K) + (mu_g + 0.5 * sigma_g**2) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return np.exp(-r * T) * (S * np.exp(mu_g * T) * norm.cdf(d1) - K * norm.cdf(d2))


def geometric_asian_greeks_discrete(
    S: np.ndarray,
    K: np.ndarray,
    T: np.ndarray,
    r: np.ndarray,
    sigma: np.ndarray,
    n_steps: int = 50,
) -> Dict[str, np.ndarray]:
    """
    Prix, Delta et Vega exacts du Call Asiatique géométrique discret.
    Ce sont les espérances connues de la variable de contrôle du Monte Carlo.
    """
    S, K, T, r, sigma = (np.asarray(v, dtype=np.float64) for v in (S, K, T, r, sigma))

    m = float(n_steps)
    a = (m + 1.0) / (2.0 * m)
    c = np.sqrt((m + 1.0) * (2.0 * m + 1.0) / (6.0 * m * m))
    sigma_g = c * sigma
    mu_g = (r - 0.5 * sigma**2) * a + 0.5 * sigma_g**2

    sqrt_t = np.sqrt(T)
    vol_sqrt_t = np.maximum(sigma_g * sqrt_t, 1e-12)
    d1 = (np.log(S / K) + (mu_g + 0.5 * sigma_g**2) * T) / vol_sqrt_t
    forward = S * np.exp(mu_g * T)
    dmu_dsigma = c**2 * sigma - a * sigma
    return {
        "price": geometric_asian_call_discrete(S, K, T, r, sigma, n_steps=n_steps),
        "delta": np.exp((mu_g - r) * T) * norm.cdf(d1),
        "vega": np.exp(-r * T) * forward * (norm.pdf(d1) * sqrt_t * c + T * dmu_dsigma * norm.cdf(d1)),
    }


def _apply_control_variate(
    x: torch.Tensor, control: torch.Tensor, control_mean: torch.Tensor, min_active: int = 20
) -> torch.Tensor:
    """
    Renvoie x - beta * (control - control_mean), avec un beta optimal par option (une option par ligne).

    beta = 1 si le contrôle est non nul sur moins de `min_active` tirages ou s'il est constant : beta serait
    alors trop mal estimé (options très en dehors de la monnaie). Avec beta = 1, l'estimateur reste sans biais et
    le prix reste supérieur au prix géométrique, car la moyenne arithmétique domine sur chaque trajectoire.
    """
    centered = control - control.mean(dim=1, keepdim=True)
    var = (centered * centered).mean(dim=1, keepdim=True)
    cov = (centered * (x - x.mean(dim=1, keepdim=True))).mean(dim=1, keepdim=True)
    usable = ((control != 0.0).sum(dim=1, keepdim=True) >= min_active) & (var > 0.0)
    beta = torch.where(usable, cov / torch.where(usable, var, torch.ones_like(var)), torch.ones_like(var))
    return x - beta * (control - control_mean)


def sample_option_parameters(
    n_samples: int,
    seed: int = 42,
    bounds: Optional[Dict[str, Tuple[float, float]]] = None,
) -> np.ndarray:
    """Échantillonne uniformément n_samples vecteurs (S, K, T, r, sigma) en float64."""
    rng = np.random.default_rng(seed)
    b = bounds or PARAM_BOUNDS
    params = np.empty((n_samples, 5), dtype=np.float64)
    for idx, col in enumerate(FEATURE_COLUMNS):
        lo, hi = b[col]
        params[:, idx] = rng.uniform(lo, hi, size=n_samples)
    return params


@torch.no_grad()
def monte_carlo_asian_call_gpu(
    params: np.ndarray,
    n_paths: int = 100_000,
    n_steps: int = 50,
    antithetic: bool = True,
    compute_greeks: bool = False,
    gamma_rel_bump: float = 0.01,
    chunk_size: int = 500,
    device: Optional[torch.device] = None,
    seed: int = 42,
    control_variate: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Pricing Monte Carlo vectorisé sur GPU (PyTorch) d'un Call Asiatique arithmétique discret.

    Utilise :
      - Simulation exacte log-Euler du mouvement brownien géométrique (float32 sur GPU)
      - Variables antithétiques (Z, -Z) pour réduire la variance
      - Variable de contrôle géométrique (Kemna & Vorst) sur le prix et chaque Greek
      - Accumulation float64 des prix, erreurs standard et Greeks
      - Dérivées Pathwise exactes pour Delta et Vega (Broadie & Glasserman)
      - Estimateur mixte Pathwise + Différences finies centrées CRN pour Gamma

    Paramètres
    ----------
    params : np.ndarray de forme (N, 5) -> [S, K, T, r, sigma]
    n_paths : nombre total de trajectoires par option (pair si antithetic=True)
    n_steps : nombre de dates d'observation équidistantes M
    antithetic : active les paires antithétiques (Z, -Z)
    compute_greeks : calcule aussi Delta (pathwise), Vega (pathwise) et Gamma (CRN-PW)
    gamma_rel_bump : bump relatif h/S pour l'estimateur mixte Gamma (défaut 1%)
    chunk_size : nombre d'options traitées simultanément en VRAM
    device : torch.device cible (CUDA par défaut si disponible)
    seed : graine aléatoire reproductible
    control_variate : corrige chaque estimateur avec son équivalent géométrique, d'espérance connue
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    params_arr = np.array(params, dtype=np.float64)  # copie : PyTorch refuse les tableaux en lecture seule
    if params_arr.ndim != 2 or params_arr.shape[1] != 5:
        raise ValueError(f"params doit être de forme (N, 5), reçu {params_arr.shape}")

    n_options = params_arr.shape[0]
    if antithetic:
        if n_paths % 2 != 0:
            raise ValueError("n_paths doit être pair lorsque antithetic=True")
        n_sim = n_paths // 2
    else:
        n_sim = n_paths

    # Générateur local pour reproductibilité stricte sur le device cible
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    keys = ("price", "delta", "vega", "gamma") if compute_greeks else ("price",)
    result: Dict[str, np.ndarray] = {
        name: np.empty(n_options, dtype=np.float64) for key in keys for name in (key, f"{key}_se")
    }

    inv_m = 1.0 / float(n_steps)
    mean_time_factor = (n_steps + 1.0) / (2.0 * n_steps)  # moyenne des t_j rapportée à T

    if control_variate:
        S_all, K_all, T_all, r_all, sigma_all = params_arr.T
        geom = geometric_asian_greeks_discrete(S_all, K_all, T_all, r_all, sigma_all, n_steps=n_steps)
        # Le Gamma simulé est une différence finie : son contrôle a pour espérance la même différence finie
        up, down = (
            geometric_asian_greeks_discrete(
                S_all * (1.0 + bump), K_all, T_all, r_all, sigma_all, n_steps=n_steps
            )["delta"]
            for bump in (gamma_rel_bump, -gamma_rel_bump)
        )
        geom["gamma"] = (up - down) / (2.0 * gamma_rel_bump * S_all)

    for start in range(0, n_options, chunk_size):
        end = min(start + chunk_size, n_options)
        bsz = end - start
        p_chunk = params_arr[start:end]

        S0 = torch.as_tensor(p_chunk[:, 0], dtype=torch.float32, device=device).unsqueeze(1)
        K = torch.as_tensor(p_chunk[:, 1], dtype=torch.float32, device=device).unsqueeze(1)
        T = torch.as_tensor(p_chunk[:, 2], dtype=torch.float32, device=device).unsqueeze(1)
        r = torch.as_tensor(p_chunk[:, 3], dtype=torch.float32, device=device).unsqueeze(1)
        sigma = torch.as_tensor(p_chunk[:, 4], dtype=torch.float32, device=device).unsqueeze(1)

        dt = T * inv_m
        sqrt_dt = torch.sqrt(dt)
        drift = (r - 0.5 * sigma * sigma) * dt
        vol_step = sigma * sqrt_dt
        discount = torch.exp(-r * T)

        S_pos = S0.expand(bsz, n_sim).clone()
        sum_pos = torch.zeros((bsz, n_sim), dtype=torch.float32, device=device)

        if antithetic:
            S_neg = S0.expand(bsz, n_sim).clone()
            sum_neg = torch.zeros((bsz, n_sim), dtype=torch.float32, device=device)

        if compute_greeks or control_variate:
            W_cum = torch.zeros((bsz, n_sim), dtype=torch.float32, device=device)
        if control_variate:
            W_sum = torch.zeros((bsz, n_sim), dtype=torch.float32, device=device)
        if compute_greeks:
            dsum_dsigma_pos = torch.zeros((bsz, n_sim), dtype=torch.float32, device=device)
            if antithetic:
                dsum_dsigma_neg = torch.zeros((bsz, n_sim), dtype=torch.float32, device=device)

        for step in range(1, n_steps + 1):
            z = torch.randn((bsz, n_sim), generator=gen, device=device, dtype=torch.float32)
            dz = vol_step * z
            S_pos.mul_(torch.exp(drift + dz))
            sum_pos.add_(S_pos)

            if antithetic:
                S_neg.mul_(torch.exp(drift - dz))
                sum_neg.add_(S_neg)

            if compute_greeks or control_variate:
                W_cum.add_(sqrt_dt * z)
            if control_variate:
                W_sum.add_(W_cum)
            if compute_greeks:
                t_j = dt * float(step)
                sigma_tj = sigma * t_j
                dsum_dsigma_pos.add_(S_pos * (W_cum - sigma_tj))
                if antithetic:
                    dsum_dsigma_neg.add_(S_neg * (-W_cum - sigma_tj))

        # Un couple (moyenne arithmétique, d(moyenne)/d(sigma), moyenne de W) par trajectoire et son antithétique
        sides = [(sum_pos * inv_m, dsum_dsigma_pos * inv_m if compute_greeks else None, 1.0)]
        if antithetic:
            sides.append((sum_neg * inv_m, dsum_dsigma_neg * inv_m if compute_greeks else None, -1.0))

        def estimators(avg: torch.Tensor, davg_dsigma: Optional[torch.Tensor]) -> Dict[str, torch.Tensor]:
            """Prix et Greeks actualisés par trajectoire pour une moyenne donnée (arithmétique ou géométrique)."""
            out = {"price": torch.clamp(avg - K, min=0.0) * discount}
            if compute_greeks:
                in_money = (avg > K).to(torch.float32)
                davg_dS = avg / S0
                out["delta"] = discount * in_money * davg_dS
                out["vega"] = discount * in_money * davg_dsigma
                # Gamma mixte Pathwise + CRN centré : S_bar(S0 +- h) = (1 +- eps) * S_bar(S0)
                in_window = ((1.0 + gamma_rel_bump) * avg > K).to(torch.float32) - (
                    (1.0 - gamma_rel_bump) * avg > K
                ).to(torch.float32)
                out["gamma"] = discount * in_window * davg_dS / (2.0 * gamma_rel_bump * S0)
            return out

        # Moyenne par paire antithétique, en float64 pour la précision statistique
        arith: Dict[str, torch.Tensor] = {}
        control: Dict[str, torch.Tensor] = {}
        weight = 1.0 / len(sides)
        for avg, davg_dsigma, sign in sides:
            for key, val in estimators(avg, davg_dsigma).items():
                arith[key] = arith.get(key, 0.0) + weight * val.to(torch.float64)
            if control_variate:
                mean_w = sign * inv_m * W_sum
                mean_t = T * mean_time_factor
                geo_avg = S0 * torch.exp((r - 0.5 * sigma * sigma) * mean_t + sigma * mean_w)
                for key, val in estimators(geo_avg, geo_avg * (mean_w - sigma * mean_t)).items():
                    control[key] = control.get(key, 0.0) + weight * val.to(torch.float64)

        for key, x in arith.items():
            if control_variate:
                c_mean = torch.as_tensor(geom[key][start:end], dtype=torch.float64, device=device).unsqueeze(1)
                x = _apply_control_variate(x, control[key], c_mean)
            result[key][start:end] = x.mean(dim=1).cpu().numpy()
            result[f"{key}_se"][start:end] = (x.std(dim=1, unbiased=True) / np.sqrt(n_sim)).cpu().numpy()

    return result


def monte_carlo_asian_call_cpu_numpy(
    params: np.ndarray,
    n_paths: int = 10_000,
    n_steps: int = 50,
    antithetic: bool = True,
    chunk_size: int = 200,
    seed: int = 42,
) -> np.ndarray:
    """
    Pricing Monte Carlo CPU vectorisé en NumPy (float64) avec variables antithétiques.
    Implémentation indépendante, utilisée par les tests pour recouper le moteur GPU.
    """
    params_arr = np.asarray(params, dtype=np.float64)
    n_options = params_arr.shape[0]
    n_sim = n_paths // 2 if antithetic else n_paths
    rng = np.random.default_rng(seed)
    prices = np.empty(n_options, dtype=np.float64)
    inv_m = 1.0 / float(n_steps)

    for start in range(0, n_options, chunk_size):
        end = min(start + chunk_size, n_options)
        bsz = end - start
        p = params_arr[start:end]

        S0 = p[:, 0:1]
        K = p[:, 1:2]
        T = p[:, 2:3]
        r = p[:, 3:4]
        sigma = p[:, 4:5]

        dt = T * inv_m
        drift = (r - 0.5 * sigma**2) * dt
        vol_step = sigma * np.sqrt(dt)
        discount = np.exp(-r * T)

        S_pos = np.broadcast_to(S0, (bsz, n_sim)).copy()
        sum_pos = np.zeros((bsz, n_sim), dtype=np.float64)

        if antithetic:
            S_neg = np.broadcast_to(S0, (bsz, n_sim)).copy()
            sum_neg = np.zeros((bsz, n_sim), dtype=np.float64)

        for _ in range(n_steps):
            z = rng.standard_normal((bsz, n_sim))
            dz = vol_step * z
            S_pos *= np.exp(drift + dz)
            sum_pos += S_pos
            if antithetic:
                S_neg *= np.exp(drift - dz)
                sum_neg += S_neg

        payoff_pos = np.maximum(sum_pos * inv_m - K, 0.0) * discount
        if antithetic:
            payoff_neg = np.maximum(sum_neg * inv_m - K, 0.0) * discount
            prices[start:end] = 0.5 * (payoff_pos + payoff_neg).mean(axis=1)
        else:
            prices[start:end] = payoff_pos.mean(axis=1)

    return prices


def generate_dataset(
    output_path: Path = Path("asian_options_dataset.csv"),
    n_samples: int = 100_000,
    n_paths: int = 100_000,
    n_steps: int = 50,
    seed: int = 42,
    chunk_size: int = 500,
    compute_greeks: bool = False,
) -> pd.DataFrame:
    """Génère et sauvegarde le dataset complet d'options Call Asiatiques arithmétiques."""
    set_all_seeds(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 72)
    print("GÉNÉRATION DU DATASET — CALL ASIATIQUE ARITHMÉTIQUE (MONTE CARLO GPU)")
    print("=" * 72)
    print(f"Device       : {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"Échantillons : {n_samples:,} options")
    print(f"Monte Carlo  : {n_paths:,} chemins (antithétiques) × {n_steps} pas de temps")
    print(f"Graine (seed): {seed}")

    params = sample_option_parameters(n_samples=n_samples, seed=seed)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    mc = monte_carlo_asian_call_gpu(
        params=params,
        n_paths=n_paths,
        n_steps=n_steps,
        antithetic=True,
        compute_greeks=compute_greeks,
        chunk_size=chunk_size,
        device=device,
        seed=seed,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    bs_prices = black_scholes_call(
        params[:, 0], params[:, 1], params[:, 2], params[:, 3], params[:, 4]
    )
    geom_prices = geometric_asian_call_discrete(
        params[:, 0], params[:, 1], params[:, 2], params[:, 3], params[:, 4], n_steps=n_steps
    )

    df = pd.DataFrame(params, columns=FEATURE_COLUMNS)
    df["Asian_Call_Price"] = mc["price"]
    df["MC_Std_Error"] = mc["price_se"]
    df["BS_Call_Price"] = bs_prices
    df["Geom_Asian_Price"] = geom_prices
    if compute_greeks:
        df["MC_Delta"] = mc["delta"]
        df["MC_Delta_SE"] = mc["delta_se"]
        df["MC_Vega"] = mc["vega"]
        df["MC_Vega_SE"] = mc["vega_se"]
        df["MC_Gamma"] = mc["gamma"]
        df["MC_Gamma_SE"] = mc["gamma_se"]

    output_path = Path(output_path)
    df.to_csv(output_path, index=False)
    meta = {
        "elapsed_s": elapsed,
        "n_samples": n_samples,
        "n_paths": n_paths,
        "n_steps": n_steps,
        "seed": seed,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
    }
    output_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n✅ Dataset généré en {elapsed:.2f} s ({n_samples / elapsed:,.0f} options/s)")
    print(f"   Fichier sauvegardé : {output_path.resolve()} ({output_path.stat().st_size / 1e6:.2f} Mo)")
    print(f"   Prix Asiatique     : min={df['Asian_Call_Price'].min():.4f}€, "
          f"médiane={df['Asian_Call_Price'].median():.4f}€, "
          f"moyenne={df['Asian_Call_Price'].mean():.4f}€, "
          f"max={df['Asian_Call_Price'].max():.4f}€")
    print(f"   Erreur Std MC (SE) : moyenne={df['MC_Std_Error'].mean():.5f}€, "
          f"médiane={df['MC_Std_Error'].median():.5f}€, "
          f"P95={df['MC_Std_Error'].quantile(0.95):.5f}€, "
          f"max={df['MC_Std_Error'].max():.5f}€")
    print(f"   IC 95% moyen (±1.96·SE) : ±{1.96 * df['MC_Std_Error'].mean():.5f}€")
    print(f"   Écart moyen (BS - Asiatique) : {(df['BS_Call_Price'] - df['Asian_Call_Price']).mean():.4f}€")
    pct_below_bs = float(np.mean(df["Asian_Call_Price"] <= df["BS_Call_Price"] + 3.0 * df["MC_Std_Error"] + 1e-4) * 100)
    pct_above_geom = float(np.mean(df["Asian_Call_Price"] >= df["Geom_Asian_Price"] - 3.0 * df["MC_Std_Error"] - 1e-4) * 100)
    print(f"   Cohérence théorique (à 3·SE + 1e-4€) : Geom ≤ Asian ({pct_above_geom:.2f}%), Asian ≤ BS ({pct_below_bs:.2f}%)")
    print("=" * 72)
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Génère le dataset Monte Carlo GPU d'options Call Asiatiques arithmétiques."
    )
    parser.add_argument("--output", type=Path, default=Path("asian_options_dataset.csv"))
    parser.add_argument("--n-samples", type=int, default=100_000)
    parser.add_argument("--n-paths", type=int, default=100_000)
    parser.add_argument("--n-steps", type=int, default=50)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--with-greeks", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_dataset(
        output_path=args.output,
        n_samples=args.n_samples,
        n_paths=args.n_paths,
        n_steps=args.n_steps,
        seed=args.seed,
        chunk_size=args.chunk_size,
        compute_greeks=args.with_greeks,
    )
