"""
Approximation analytique du Call asiatique arithmétique par conditionnement (Curran, 1994 ; Rogers & Shi, 1995).

Le prix est minoré par E[(E[A | G] - K)+], où A est la moyenne arithmétique et G la moyenne géométrique.
Sachant G, chaque S_tj est log-normal : la borne se réduit à une racine en dimension 1 et à une somme de fonctions
de répartition normales. Sous Black-Scholes, elle est très proche du vrai prix. C'est donc le concurrent le plus
sérieux du réseau sur ce produit, mais elle repose sur la forme log-normale du modèle.
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np
import torch


@torch.no_grad()
def conditional_lower_bound(
    params: np.ndarray,
    device: torch.device,
    n_steps: int = 50,
    dtype: torch.dtype = torch.float32,
    compute_greeks: bool = True,
    n_newton: int = 6,
    chunk_size: int = 200_000,
) -> Dict[str, np.ndarray]:
    """Borne inférieure du prix, et ses dérivées exactes Delta, Vega et Gamma, pour des paramètres (S, K, T, r, sigma)."""
    params = np.array(params, dtype=np.float64)
    chunks = []
    for start in range(0, len(params), chunk_size):
        x = torch.as_tensor(params[start : start + chunk_size], dtype=dtype, device=device)
        S, K, T, r, sigma = x.unsqueeze(2).unbind(1)
        j = torch.arange(1, n_steps + 1, dtype=dtype, device=device)
        t = T * j / n_steps
        # a_j = Cov(W_tj, moyenne de W) / écart-type(moyenne de W)
        std_mean = torch.sqrt(T * (n_steps + 1) * (2 * n_steps + 1) / (6 * n_steps**2))
        a = T * j * (2 * n_steps + 1 - j) / (2 * n_steps**2) / std_mean
        vol = sigma * a
        growth = torch.exp(r * t)

        # Racine z* de E[A | z] = K. Le log de E[A | z] est convexe et croissant en z : Newton converge vite.
        log_drift = torch.log(S / K) + r * t - 0.5 * vol * vol
        z = -log_drift.mean(1, keepdim=True) / vol.mean(1, keepdim=True)
        for _ in range(n_newton):
            exponent = log_drift + vol * z
            weights = torch.softmax(exponent, dim=1)
            log_mean = torch.logsumexp(exponent, dim=1, keepdim=True) - math.log(n_steps)
            z = z - log_mean / (weights * vol).sum(1, keepdim=True)

        d = vol - z
        cdf = torch.special.ndtr(d)
        discount = torch.exp(-r * T)
        delta = discount * (growth * cdf).mean(1, keepdim=True)
        out = {"price": S * delta - discount * K * torch.special.ndtr(-z)}
        if compute_greeks:
            # z* annule l'intégrande : sa dérivée ne contribue ni à Delta ni à Vega
            pdf = torch.exp(-0.5 * d * d) / math.sqrt(2 * math.pi)
            slope = (torch.softmax(log_drift + vol * z, dim=1) * vol).sum(1, keepdim=True)
            out["delta"] = delta
            out["vega"] = discount * S * (growth * pdf * a).mean(1, keepdim=True)
            out["gamma"] = discount * (growth * pdf).mean(1, keepdim=True) / (S * slope)
        chunks.append(torch.cat(list(out.values()), dim=1))
    stacked = torch.cat(chunks).cpu().numpy().astype(np.float64)
    return {key: stacked[:, i] for i, key in enumerate(out)}
