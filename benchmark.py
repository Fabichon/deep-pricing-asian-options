"""
Benchmark : réseau de neurones contre Monte Carlo avec variable de contrôle, à précision égale, et contre
l'approximation analytique par conditionnement.

Comparer un réseau à un Monte Carlo n'a de sens qu'à erreur égale. On mesure donc l'erreur du réseau, puis le
nombre de chemins dont le Monte Carlo a besoin pour faire aussi bien, et seulement ensuite les temps de calcul.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from analytic import conditional_lower_bound
from generate_dataset import monte_carlo_asian_call_gpu, sample_option_parameters
from model import compute_autograd_greeks

PATH_GRID = (100, 200, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000)
GREEK_TARGETS = ("price", "delta", "vega")
N_TIMED_MC_OPTIONS = 20_000
PATH_SEEDS = (42, 43, 44, 45, 46)


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _mc_chunk(n_paths: int) -> int:
    """Taille de lot qui occupe bien le GPU quel que soit le nombre de chemins, sans saturer la mémoire."""
    return max(1, min(N_TIMED_MC_OPTIONS, 20_000_000 // n_paths))


def _median_seconds(fn: Callable[[], Any], device: torch.device, n_runs: int) -> float:
    """Temps médian de `fn`, après un tour de chauffe à la taille réelle."""

    def timed() -> float:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter() - t0

    timed()
    return float(np.median([timed() for _ in range(n_runs)]))


def find_equivalent_paths(
    params: np.ndarray,
    reference: Dict[str, np.ndarray],
    targets: Dict[str, float],
    device: torch.device,
    path_grid: Sequence[int] = PATH_GRID,
    seeds: Sequence[int] = PATH_SEEDS,
    control_variate: bool = True,
) -> Dict[str, Any]:
    """
    Nombre de chemins avec lequel le Monte Carlo atteint toutes les erreurs (RMSE) de `targets`.

    L'erreur est mesurée sur `path_grid`, en regroupant plusieurs graines pour lisser le hasard. Entre deux points de la grille, elle décroît en 1/sqrt(n) : on affine
    ainsi le nombre de chemins, au lieu de l'arrondir au point supérieur, ce qui avantagerait le réseau.
    `n_paths` vaut None si la précision demandée n'est jamais atteinte.
    """
    compute_greeks = any(key != "price" for key in targets)
    curve: List[Dict[str, float]] = []
    n_equivalent: Optional[int] = None
    for n_paths in path_grid:
        runs = [
            monte_carlo_asian_call_gpu(
                params, n_paths=n_paths, compute_greeks=compute_greeks, chunk_size=_mc_chunk(n_paths),
                device=device, seed=seed, control_variate=control_variate,
            )
            for seed in seeds
        ]
        errors = {key: float(np.sqrt(np.mean([_rmse(mc[key], reference[key]) ** 2 for mc in runs]))) for key in targets}
        curve.append({"n_paths": n_paths, **errors})
        if n_equivalent is None and all(errors[key] <= targets[key] for key in targets):
            ratio = max((errors[key] / targets[key]) ** 2 if targets[key] > 0 else 1.0 for key in targets)
            n_equivalent = max(path_grid[0], 2 * math.ceil(n_paths * ratio / 2))
    return {"n_paths": n_equivalent, "curve": curve}


def break_even_options(fixed_cost_s: float, mc_s_per_option: float, nn_s_per_option: float) -> Optional[int]:
    """Nombre d'options à partir duquel le réseau amortit son coût fixe (None s'il n'est pas plus rapide)."""
    saved = mc_s_per_option - nn_s_per_option
    return math.ceil(fixed_cost_s / saved) if saved > 0 else None


def run_benchmark(
    model: torch.nn.Module,
    X_test: np.ndarray,
    fixed_cost_s: float,
    search_cost_s: float,
    device: torch.device,
    n_ref_options: int = 2_000,
    n_ref_paths: int = 1_000_000,
    sizes: Sequence[int] = (10_000, 100_000, 1_000_000),
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Compare le réseau et le Monte Carlo sur le même GPU, pour le prix seul puis pour le prix et les Greeks.
    `fixed_cost_s` est le temps de génération des données et d'entraînement, `search_cost_s` celui de la recherche
    des poids de la perte. Tous les temps partent de tableaux NumPy et y reviennent, transferts compris.
    """
    model = model.to(device).eval()
    X_ref = X_test[:n_ref_options]
    reference = monte_carlo_asian_call_gpu(
        X_ref, n_paths=n_ref_paths, compute_greeks=True, chunk_size=_mc_chunk(n_ref_paths), device=device,
        seed=seed + 1_000,
    )
    nn_out = compute_autograd_greeks(model, X_ref, device=device)
    nn_rmse = {key: _rmse(nn_out[key], reference[key]) for key in GREEK_TARGETS}

    bound = conditional_lower_bound(X_ref, device)
    analytic_rmse = {key: _rmse(bound[key], reference[key]) for key in GREEK_TARGETS}

    @torch.no_grad()
    def nn_price(params: np.ndarray) -> np.ndarray:
        return model(torch.as_tensor(params, dtype=torch.float32, device=device)).cpu().numpy()

    nn_ms: Dict[str, Dict[str, float]] = {}
    for size in sizes:
        params = sample_option_parameters(size, seed=seed + size)
        x = torch.as_tensor(params, dtype=torch.float32, device=device)
        with torch.no_grad():
            pure = _median_seconds(lambda: model(x), device, 20)
        end_to_end = _median_seconds(lambda: nn_price(params), device, 20)
        greeks = _median_seconds(
            lambda: compute_autograd_greeks(model, params, device=device, batch_size=100_000), device, 5
        )
        nn_ms[str(size)] = {"price": pure * 1e3, "price_end_to_end": end_to_end * 1e3, "price_and_greeks": greeks * 1e3}

    largest_params = sample_option_parameters(max(sizes), seed=seed + max(sizes))
    n_mc = min(N_TIMED_MC_OPTIONS, max(sizes))
    mc_params = sample_option_parameters(n_mc, seed=seed + 7)
    largest = nn_ms[str(max(sizes))]
    comparisons: Dict[str, Any] = {}
    for name, keys, nn_total_ms in (
        ("price", ("price",), largest["price_end_to_end"]),
        ("price_and_greeks", GREEK_TARGETS, largest["price_and_greeks"]),
    ):
        targets = {key: nn_rmse[key] for key in keys}
        with_cv = find_equivalent_paths(X_ref, reference, targets, device)
        without_cv = find_equivalent_paths(X_ref, reference, targets, device, control_variate=False)
        nn_s = nn_total_ms / 1e3 / max(sizes)
        analytic_s = _median_seconds(
            lambda: conditional_lower_bound(largest_params, device, compute_greeks=len(keys) > 1), device, 5
        ) / max(sizes)
        entry: Dict[str, Any] = {
            "n_paths": with_cv["n_paths"],
            "n_paths_without_control": without_cv["n_paths"],
            "curve": with_cv["curve"],
            "curve_without_control": without_cv["curve"],
            "nn_us_per_option": nn_s * 1e6,
            "analytic_us_per_option": analytic_s * 1e6,
            "mc_us_per_option": None,
            "speedup": None,
            "break_even_options": None,
            "break_even_with_search": None,
        }
        if with_cv["n_paths"] is not None:
            n_paths = with_cv["n_paths"]
            mc_s = _median_seconds(
                lambda: monte_carlo_asian_call_gpu(
                    mc_params, n_paths=n_paths, compute_greeks=len(keys) > 1, chunk_size=_mc_chunk(n_paths),
                    device=device, seed=seed,
                ),
                device,
                3,
            ) / n_mc
            entry["mc_us_per_option"] = mc_s * 1e6
            entry["speedup"] = mc_s / nn_s
            entry["break_even_options"] = break_even_options(fixed_cost_s, mc_s, nn_s)
            entry["break_even_with_search"] = break_even_options(fixed_cost_s + search_cost_s, mc_s, nn_s)
        comparisons[name] = entry

    return {
        "n_ref_options": len(X_ref),
        "n_ref_paths": n_ref_paths,
        "ref_mean_se": {key: float(reference[f"{key}_se"].mean()) for key in GREEK_TARGETS},
        "nn_rmse": nn_rmse,
        "analytic_rmse": analytic_rmse,
        "nn_ms": nn_ms,
        "fixed_cost_s": fixed_cost_s,
        "search_cost_s": search_cost_s,
        "comparisons": comparisons,
    }
