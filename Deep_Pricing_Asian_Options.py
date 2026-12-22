"""
Deep pricing d'options asiatiques par differential learning
============================================================
Call asiatique arithmétique à moyenne discrète (50 constatations), sans formule fermée.

Quatre entraînements de même architecture sont comparés :
  - `relu`      : apprend le prix, activation ReLU (baseline) ;
  - `silu`      : apprend le prix, activation lisse et pénalité de non-arbitrage ;
  - `silu_long` : comme `silu`, avec deux fois plus de mises à jour (même temps de calcul que `silu_diff`) ;
  - `silu_diff` : même réseau, apprend le prix, Delta et Vega (differential learning).

Le pipeline mesure la précision du prix et des Greeks, l'effet de la taille du jeu d'entraînement, et la vitesse
contre un Monte Carlo avec variable de contrôle, à précision égale, et contre une approximation analytique.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

import plots
from benchmark import run_benchmark
from generate_dataset import FEATURE_COLUMNS, generate_dataset, monte_carlo_asian_call_gpu
from model import (
    AsianPricingNet,
    TrainingData,
    TrainingJob,
    compute_autograd_greeks,
    restore_model,
    run_job,
    run_jobs,
)

SEED = 42
N_STEPS = 50
DATASET_PATH = Path("asian_options_dataset.csv")
QUICK_DATASET_PATH = Path("asian_options_dataset_quick.csv")
QUICK_DIR = Path("quick_results")
KINDS = ("relu", "silu", "silu_long", "silu_diff")
CURVE_KINDS = ("silu", "silu_long", "silu_diff")
LABEL_COLUMNS = ["Asian_Call_Price", "MC_Std_Error", "BS_Call_Price", "Geom_Asian_Price", "MC_Delta", "MC_Vega", "MC_Gamma"]


@dataclass(frozen=True)
class PipelineConfig:
    """Taille des calculs du pipeline."""

    n_samples: int = 100_000
    n_paths: int = 100_000
    n_updates: int = 27_400
    seeds: Tuple[int, ...] = (42, 43, 44)
    curve_sizes: Tuple[int, ...] = (1_000, 5_000, 20_000, 70_000)
    lambda_grid: Tuple[float, ...] = (0.1, 1.0)
    n_greek_options: int = 2_000
    n_greek_paths: int = 400_000
    n_ref_options: int = 2_000
    n_ref_paths: int = 1_000_000
    bench_sizes: Tuple[int, ...] = (10_000, 100_000, 1_000_000)


FULL = PipelineConfig()
QUICK = PipelineConfig(
    n_samples=5_000, n_paths=20_000, n_updates=2_000, seeds=(42,), curve_sizes=(1_000, 3_500),
    n_greek_options=500, n_greek_paths=100_000, n_ref_options=500, n_ref_paths=100_000, bench_sizes=(10_000, 100_000),
)


def load_dataset(path: Path) -> pd.DataFrame:
    """Charge le dataset et vérifie que tous les labels nécessaires sont présents."""
    df = pd.read_csv(path)
    missing = [c for c in FEATURE_COLUMNS + LABEL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Colonnes absentes de {path} : {', '.join(missing)}. "
            "Régénérer le dataset avec : python generate_dataset.py --with-greeks"
        )
    return df


def to_training_data(df: pd.DataFrame) -> TrainingData:
    return TrainingData(
        X=df[FEATURE_COLUMNS].to_numpy(dtype=np.float64),
        price=df["Asian_Call_Price"].to_numpy(dtype=np.float64),
        bs=df["BS_Call_Price"].to_numpy(dtype=np.float64),
        delta=df["MC_Delta"].to_numpy(dtype=np.float64),
        vega=df["MC_Vega"].to_numpy(dtype=np.float64),
    )


def evaluate_pricing_and_no_arbitrage(
    model: AsianPricingNet,
    X_test: np.ndarray,
    y_test: np.ndarray,
    bs_test: np.ndarray,
    geom_test: np.ndarray,
    device: torch.device,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Évalue la précision en float64 sur y_test réel et vérifie les bornes de non-arbitrage."""
    greeks = compute_autograd_greeks(model, X_test, device=device)
    y_pred = greeks["price"]
    deltas = greeks["delta"]
    y_true = np.asarray(y_test, dtype=np.float64)
    bs_true = np.asarray(bs_test, dtype=np.float64)

    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))

    # Erreurs relatives rigoureuses : sur y_true > 0 (évite toute division par zéro sur deep OTM exact 0)
    mask_pos = y_true > 1e-6
    mask_1 = y_true >= 1.0
    mask_5 = y_true >= 5.0

    rel_err_pos = np.abs((y_true[mask_pos] - y_pred[mask_pos]) / y_true[mask_pos]) * 100.0
    rel_err_1 = np.abs((y_true[mask_1] - y_pred[mask_1]) / y_true[mask_1]) * 100.0
    rel_err_5 = np.abs((y_true[mask_5] - y_pred[mask_5]) / y_true[mask_5]) * 100.0

    # Contrôles de non-arbitrage
    neg_strict = float(np.mean(y_pred < 0.0) * 100.0)
    neg_tol = float(np.mean(y_pred < -0.01) * 100.0)
    min_pred = float(np.min(y_pred))

    above_bs_strict = float(np.mean(y_pred > bs_true) * 100.0)
    above_bs_tol = float(np.mean(y_pred > bs_true + 0.01) * 100.0)
    max_bs_excess = float(np.max(y_pred - bs_true))

    below_geom_tol = float(np.mean(y_pred < np.asarray(geom_test) - 0.01) * 100.0)

    delta_in_01 = float(np.mean((deltas >= 0.0) & (deltas <= 1.0)) * 100.0)
    delta_in_01_tol = float(np.mean((deltas >= -0.01) & (deltas <= 1.01)) * 100.0)

    metrics = {
        "r2": r2,
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "pct_exact_zero_true": float(np.mean(~mask_pos) * 100.0),
        "pct_ge_1": float(np.mean(mask_1) * 100.0),
        "pct_ge_5": float(np.mean(mask_5) * 100.0),
        "median_rel_err_global_pct": float(np.median(rel_err_pos)),
        "mape_global_pct": float(np.mean(rel_err_pos)),
        "pct_lt_1pct_global": float(np.mean(rel_err_pos < 1.0) * 100.0),
        "median_rel_err_ge1_pct": float(np.median(rel_err_1)),
        "mape_ge1_pct": float(np.mean(rel_err_1)),
        "pct_lt_1pct_ge1": float(np.mean(rel_err_1 < 1.0) * 100.0),
        "median_rel_err_ge5_pct": float(np.median(rel_err_5)),
        "mape_ge5_pct": float(np.mean(rel_err_5)),
        "pct_lt_1pct_ge5": float(np.mean(rel_err_5 < 1.0) * 100.0),
        "viol_neg_strict_pct": neg_strict,
        "viol_neg_001_pct": neg_tol,
        "min_pred_price": min_pred,
        "viol_above_bs_strict_pct": above_bs_strict,
        "viol_above_bs_001_pct": above_bs_tol,
        "max_bs_excess": max_bs_excess,
        "viol_below_geom_001_pct": below_geom_tol,
        "delta_in_01_strict_pct": delta_in_01,
        "delta_in_01_tol_pct": delta_in_01_tol,
        "delta_min": float(np.min(deltas)),
        "delta_max": float(np.max(deltas)),
    }
    return metrics, greeks


def select_lambdas(
    train: TrainingData, val: TrainingData, grid: Sequence[float] = (0.1, 1.0), n_updates: int = 27_400
) -> Tuple[Tuple[float, float], List[Dict[str, float]]]:
    """
    Choisit (lambda_delta, lambda_vega) sur la validation : plus petite somme des MSE normalisées
    du prix, de Delta et de Vega. Le jeu de test n'intervient jamais ici.
    """
    jobs = [TrainingJob("silu_diff", SEED, len(train.X), n_updates, ld, lv) for ld in grid for lv in grid]
    scores = []
    for job, (_, hist) in zip(jobs, run_jobs(jobs, train, val)):
        errors = {"price": hist["best_val_mse_norm"], **hist["val_greeks_norm"]}
        scores.append(
            {
                "lambda_delta": job.lambda_delta, "lambda_vega": job.lambda_vega, **errors,
                "total": sum(errors.values()), "train_time_s": hist["train_time_s"],
            }
        )
    best = min(scores, key=lambda s: s["total"])
    return (best["lambda_delta"], best["lambda_vega"]), scores


def _mean_std(rows: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Moyenne et écart-type (non biaisé) sur les graines."""
    return {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=min(1, len(rows) - 1)))} for k in rows[0]}


def _greek_metrics(reference: Dict[str, np.ndarray], predicted: Dict[str, np.ndarray]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for key in ("delta", "vega", "gamma"):
        out[f"{key}_r2"] = float(r2_score(reference[key], predicted[key]))
        out[f"{key}_mae"] = float(mean_absolute_error(reference[key], predicted[key]))
        out[f"{key}_rmse"] = float(np.sqrt(mean_squared_error(reference[key], predicted[key])))
    return out


def _load_or_generate(path: Path, cfg: PipelineConfig) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    meta_path = path.with_suffix(".meta.json")
    if not path.exists():
        generate_dataset(path, n_samples=cfg.n_samples, n_paths=cfg.n_paths, n_steps=N_STEPS, seed=SEED, compute_greeks=True)
    elif not meta_path.exists():
        raise ValueError(f"{meta_path} est absent : régénérer le dataset avec python generate_dataset.py --with-greeks")
    return load_dataset(path), json.loads(meta_path.read_text(encoding="utf-8"))


def run_full_pipeline(
    dataset_path: Path | None = None, save_dir: Path | None = None, quick: bool = False
) -> Dict[str, Any]:
    """
    Exécute toute l'étude, écrit les six graphiques et `results_summary.json`, et renvoie le résumé.
    Par défaut, le mode réduit écrit dans `quick_results/` pour ne pas écraser les résultats publiés.
    """
    cfg = QUICK if quick else FULL
    dataset_path = Path(dataset_path or (QUICK_DATASET_PATH if quick else DATASET_PATH))
    save_dir = Path(save_dir or (QUICK_DIR if quick else "."))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"PyTorch {torch.__version__} sur {gpu_name}, mode {'réduit' if quick else 'complet'}")

    # 1. Données : 70 % entraînement, 15 % validation, 15 % test
    df, meta = _load_or_generate(dataset_path, cfg)
    df_train, df_rest = train_test_split(df, test_size=0.30, random_state=SEED)
    df_val, df_test = train_test_split(df_rest, test_size=0.50, random_state=SEED)
    train, val, test = (to_training_data(part) for part in (df_train, df_val, df_test))
    n_train = len(train.X)
    print(f"Données : {n_train:,} entraînement, {len(val.X):,} validation, {len(test.X):,} test")

    # 2. Poids de la perte différentielle, choisis sur la validation
    print("\nChoix des poids de la perte différentielle")
    (l_delta, l_vega), grid_scores = select_lambdas(train, val, cfg.lambda_grid, cfg.n_updates)
    print(f"Retenus : lambda_delta = {l_delta}, lambda_vega = {l_vega}")

    # 3. Entraînements : quatre variantes sur toutes les données, puis courbe d'apprentissage
    def make_job(kind: str, seed: int, size: int) -> TrainingJob:
        weights = (l_delta, l_vega) if kind == "silu_diff" else (0.0, 0.0)
        n_updates = 2 * cfg.n_updates if kind == "silu_long" else cfg.n_updates
        return TrainingJob("silu" if kind == "silu_long" else kind, seed, size, n_updates, *weights)

    print("\nEntraînements")
    main_job = make_job("silu_diff", cfg.seeds[0], n_train)
    # Seul sur le GPU : son temps d'entraînement sert au calcul du seuil de rentabilité
    results = {main_job: run_job(main_job, train, val, device)}
    curve_sizes = sorted({min(size, n_train) for size in cfg.curve_sizes} | {n_train})
    jobs = [make_job(kind, seed, n_train) for kind in KINDS for seed in cfg.seeds]
    jobs += [make_job(kind, seed, size) for size in curve_sizes[:-1] for kind in CURVE_KINDS for seed in cfg.seeds]
    jobs = [job for job in jobs if job != main_job]
    results.update(zip(jobs, run_jobs(jobs, train, val)))
    models = {job: restore_model(job, state, train, device) for job, (state, _) in results.items()}

    # 4. Précision sur le test : prix contre les labels, Greeks contre un Monte Carlo plus fin
    X_greeks = test.X[: cfg.n_greek_options]
    mc_greeks = monte_carlo_asian_call_gpu(
        X_greeks, n_paths=cfg.n_greek_paths, compute_greeks=True, chunk_size=50, device=device, seed=SEED + 77
    )
    geom_test = df_test["Geom_Asian_Price"].to_numpy()
    model_summary: Dict[str, Any] = {}
    main_metrics: Dict[str, float] = {}
    for kind in KINDS:
        pricing, greeks = [], []
        for seed in cfg.seeds:
            job = make_job(kind, seed, n_train)
            metrics, _ = evaluate_pricing_and_no_arbitrage(models[job], test.X, test.price, test.bs, geom_test, device)
            pricing.append(metrics)
            greeks.append(_greek_metrics(mc_greeks, compute_autograd_greeks(models[job], X_greeks, device)))
            if job == main_job:
                main_metrics = metrics
        val_mse = [results[make_job(kind, seed, n_train)][1]["best_val_mse_norm"] for seed in cfg.seeds]
        model_summary[kind] = {
            "pricing": _mean_std(pricing), "greeks": _mean_std(greeks), "val_price_mse_norm": float(np.mean(val_mse))
        }

    # 5. Courbe d'apprentissage, sur tout le jeu de test
    gamma_test = df_test["MC_Gamma"].to_numpy()
    learning_curve = []
    for size in curve_sizes:
        for kind in CURVE_KINDS:
            for seed in cfg.seeds:
                out = compute_autograd_greeks(models[make_job(kind, seed, size)], test.X, device)
                truth = {"price": test.price, "delta": test.delta, "vega": test.vega, "gamma": gamma_test}
                rmse = {f"rmse_{k}": float(np.sqrt(mean_squared_error(v, out[k]))) for k, v in truth.items()}
                learning_curve.append({"size": size, "kind": kind, "seed": seed, **rmse})

    # 6. Vitesse à précision égale
    print("\nBenchmark à précision égale")
    main_model = models[main_job]
    train_time = results[main_job][1]["train_time_s"]
    bench = run_benchmark(
        main_model, test.X, fixed_cost_s=meta["elapsed_s"] + train_time,
        search_cost_s=sum(g["train_time_s"] for g in grid_scores), device=device,
        n_ref_options=cfg.n_ref_options, n_ref_paths=cfg.n_ref_paths, sizes=cfg.bench_sizes, seed=SEED,
    )

    # 7. Graphiques
    spot = np.linspace(60.0, 140.0, 81)
    X_curve = np.column_stack([spot, *(np.full_like(spot, v) for v in (100.0, 1.0, 0.03, 0.25))])
    reference = monte_carlo_asian_call_gpu(
        X_curve, n_paths=cfg.n_greek_paths, compute_greeks=True, chunk_size=50, device=device, seed=SEED + 88
    )
    first = {kind: make_job(kind, cfg.seeds[0], n_train) for kind in KINDS}
    curves = {kind: compute_autograd_greeks(models[job], X_curve, device) for kind, job in first.items()}
    y_pred = compute_autograd_greeks(main_model, test.X, device)["price"]
    save_dir.mkdir(parents=True, exist_ok=True)
    plots.plot_convergence({kind: results[first[kind]][1] for kind in ("relu", "silu", "silu_diff")}, save_dir / "convergence.png")
    plots.plot_predictions_vs_real(
        test.price, y_pred, df_test["MC_Std_Error"].to_numpy(), main_metrics, save_dir / "predictions_vs_real.png"
    )
    plots.plot_error_heatmap(test.X, test.price, y_pred, save_dir / "error_heatmap.png")
    curves.pop("silu")  # la version longue est la meilleure des deux baselines SiLU
    plots.plot_greeks(spot, reference, curves, save_dir / "greeks_autograd.png")
    plots.plot_learning_curve(learning_curve, save_dir / "learning_curve.png")
    plots.plot_benchmark(bench, save_dir / "benchmark.png")

    summary: Dict[str, Any] = {
        "hardware": {"gpu": gpu_name, "torch_version": torch.__version__},
        "config": {"quick": quick, "n_steps": N_STEPS, **asdict(cfg)},
        "dataset": {
            **meta,
            "n_train": n_train,
            "n_val": len(val.X),
            "n_test": len(test.X),
            "mean_price": float(df["Asian_Call_Price"].mean()),
            "mean_bs_price": float(df["BS_Call_Price"].mean()),
            "mean_price_se": float(df["MC_Std_Error"].mean()),
        },
        "n_params": sum(p.numel() for p in main_model.parameters()),
        "train_time_s": train_time,
        "lambdas": {"delta": l_delta, "vega": l_vega, "grid": grid_scores},
        "models": model_summary,
        "greeks_reference_mean_se": {k: float(mc_greeks[f"{k}_se"].mean()) for k in ("delta", "vega", "gamma")},
        "learning_curve": learning_curve,
        "benchmark": bench,
    }
    (save_dir / "results_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    print_summary(summary)
    return summary


def print_summary(summary: Dict[str, Any]) -> None:
    """Affiche les résultats principaux."""
    print(f"\n{'Modèle':<12}{'RMSE prix':>12}{'R² Delta':>12}{'R² Vega':>12}{'R² Gamma':>12}")
    for kind, m in summary["models"].items():
        g = m["greeks"]
        print(
            f"{kind:<12}{m['pricing']['rmse']['mean']:>12.4f}"
            + "".join(f"{g[f'{k}_r2']['mean']:>12.6f}" for k in ("delta", "vega", "gamma"))
        )
    print(f"{'analytique':<12}{summary['benchmark']['analytic_rmse']['price']:>12.4f}")
    for name, c in summary["benchmark"]["comparisons"].items():
        if c["speedup"] is None:
            print(f"{name} : le Monte Carlo n'atteint pas la précision du réseau sur la grille testée")
        else:
            print(
                f"{name} : ×{c['speedup']:,.0f} à précision égale ({c['n_paths']:,} chemins), "
                f"rentable à partir de {c['break_even_options']:,} options"
                if c["break_even_options"] is not None
                else f"{name} : ×{c['speedup']:.2f} à précision égale, jamais rentable"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deep pricing d'options asiatiques par differential learning.")
    parser.add_argument("--quick", action="store_true", help="version réduite, quelques minutes sans GPU")
    run_full_pipeline(quick=parser.parse_args().quick)
