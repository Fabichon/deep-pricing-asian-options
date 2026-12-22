"""
Deep Pricing d'Options Exotiques sans formule analytique (Monte Carlo -> Réseau de neurones)
============================================================================================
Option Call Asiatique arithmétique à moyenne discrète (M = 50 constatations).
Compare un MLP lisse (SiLU + contrainte de non-arbitrage) à une baseline ReLU sur :
  1. Précision des prix (métriques float64 sans biais de normalisation)
  2. Respect des bornes de non-arbitrage (C >= 0, C <= C_BS, Delta in [0, 1])
  3. Qualité des Greeks par autodifférentiation PyTorch (Delta, Vega, Gamma) vs Monte Carlo
  4. Benchmark honnête de performance (NN GPU vs MC GPU PyTorch vs MC CPU NumPy)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from generate_dataset import (
    FEATURE_COLUMNS,
    PARAM_BOUNDS,
    black_scholes_call,
    generate_dataset,
    monte_carlo_asian_call_cpu_numpy,
    monte_carlo_asian_call_gpu,
    sample_option_parameters,
    set_all_seeds,
)

# Style graphique cohérent
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["font.size"] = 11

SEED = 42
N_STEPS = 50
DATASET_PATH = Path("asian_options_dataset.csv")


class AsianPricingNet(nn.Module):
    """
    MLP de pricing d'options Asiatiques avec normalisation intégrée dans le graphe PyTorch.

    L'entrée `x_raw` est en unités physiques (S, K, T, r, sigma) et la sortie en € :
    ainsi `torch.autograd.grad` fournit directement Delta, Vega et Gamma en unités physiques exactes.
    """

    def __init__(
        self,
        x_mean: np.ndarray,
        x_std: np.ndarray,
        y_mean: float,
        y_std: float,
        hidden_sizes: Tuple[int, ...] = (128, 128, 128),
        activation: str = "silu",
        positive_output: bool = True,
        softplus_beta: float = 5.0,
    ) -> None:
        super().__init__()
        self.activation_name = activation.lower()
        self.positive_output = positive_output
        self.softplus_beta = softplus_beta

        act_cls = {
            "silu": nn.SiLU,
            "gelu": nn.GELU,
            "softplus": nn.Softplus,
            "relu": nn.ReLU,
        }.get(self.activation_name)
        if act_cls is None:
            raise ValueError(f"Activation non supportée : {activation}")

        layers: list[nn.Module] = []
        in_dim = len(x_mean)
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(act_cls())
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

        self.register_buffer("x_mean", torch.as_tensor(x_mean, dtype=torch.float32))
        self.register_buffer("x_std", torch.as_tensor(x_std, dtype=torch.float32))
        self.register_buffer("y_mean", torch.tensor(float(y_mean), dtype=torch.float32))
        self.register_buffer("y_std", torch.tensor(float(y_std), dtype=torch.float32))

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        x_norm = (x_raw - self.x_mean) / self.x_std
        out_norm = self.net(x_norm)
        price = out_norm * self.y_std + self.y_mean
        if self.positive_output:
            price = F.softplus(price, beta=self.softplus_beta)
        return price


def compute_autograd_greeks(
    model: nn.Module,
    x_raw_np: np.ndarray,
    device: torch.device,
    batch_size: int = 4096,
) -> Dict[str, np.ndarray]:
    """
    Calcule Prix, Delta (∂C/∂S), Vega (∂C/∂σ) et Gamma (∂²C/∂S²) via torch.autograd.grad
    directement en unités physiques (normalisation intégrée au graphe).
    """
    model.eval()
    n = x_raw_np.shape[0]
    prices = np.empty(n, dtype=np.float64)
    deltas = np.empty(n, dtype=np.float64)
    vegas = np.empty(n, dtype=np.float64)
    gammas = np.empty(n, dtype=np.float64)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x = torch.as_tensor(x_raw_np[start:end], dtype=torch.float32, device=device)
        x.requires_grad_(True)

        c = model(x).squeeze(-1)
        grad1 = torch.autograd.grad(
            outputs=c.sum(),
            inputs=x,
            create_graph=True,
            retain_graph=True,
        )[0]
        delta = grad1[:, 0]
        vega = grad1[:, 4]

        grad2 = torch.autograd.grad(
            outputs=delta.sum(),
            inputs=x,
            create_graph=False,
            retain_graph=False,
        )[0]
        gamma = grad2[:, 0]

        prices[start:end] = c.detach().cpu().numpy().astype(np.float64)
        deltas[start:end] = delta.detach().cpu().numpy().astype(np.float64)
        vegas[start:end] = vega.detach().cpu().numpy().astype(np.float64)
        gammas[start:end] = gamma.detach().cpu().numpy().astype(np.float64)

    return {"price": prices, "delta": deltas, "vega": vegas, "gamma": gammas}


def train_model(
    model: AsianPricingNet,
    X_train: np.ndarray,
    y_train: np.ndarray,
    bs_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    bs_val: np.ndarray,
    device: torch.device,
    epochs: int = 200,
    batch_size: int = 512,
    lr: float = 2e-3,
    weight_decay: float = 1e-5,
    lambda_bs: float = 10.0,
    seed: int = SEED,
    label: str = "SiLU",
) -> Dict[str, Any]:
    """Entraîne un modèle PyTorch avec CosineAnnealingLR et sélection du meilleur checkpoint sur val."""
    set_all_seeds(seed)
    model = model.to(device)

    X_tr_t = torch.as_tensor(X_train, dtype=torch.float32, device=device)
    y_tr_t = torch.as_tensor(y_train, dtype=torch.float32, device=device).unsqueeze(1)
    bs_tr_t = torch.as_tensor(bs_train, dtype=torch.float32, device=device).unsqueeze(1)

    X_va_t = torch.as_tensor(X_val, dtype=torch.float32, device=device)
    y_va_t = torch.as_tensor(y_val, dtype=torch.float32, device=device).unsqueeze(1)
    bs_va_t = torch.as_tensor(bs_val, dtype=torch.float32, device=device).unsqueeze(1)

    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(X_tr_t, y_tr_t, bs_tr_t),
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    y_std_sq = float(model.y_std.item() ** 2)

    train_losses: list[float] = []
    val_losses: list[float] = []
    lrs: list[float] = []

    best_val_loss = float("inf")
    best_state: Dict[str, torch.Tensor] = {}

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for xb, yb, bsb in train_loader:
            pred = model(xb)
            mse_norm = F.mse_loss(pred, yb) / y_std_sq
            loss = mse_norm
            if lambda_bs > 0.0:
                upper_viol = F.relu(pred - bsb)
                loss = loss + lambda_bs * (upper_viol.pow(2).mean() / y_std_sq)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            running_loss += float(mse_norm.item())
            n_batches += 1

        scheduler.step()
        avg_train = running_loss / n_batches
        train_losses.append(avg_train)
        lrs.append(float(optimizer.param_groups[0]["lr"]))

        model.eval()
        with torch.no_grad():
            val_pred = model(X_va_t)
            val_mse_norm = float((F.mse_loss(val_pred, y_va_t) / y_std_sq).item())
            if lambda_bs > 0.0:
                val_obj = val_mse_norm + lambda_bs * float(
                    (F.relu(val_pred - bs_va_t).pow(2).mean() / y_std_sq).item()
                )
            else:
                val_obj = val_mse_norm
        val_losses.append(val_mse_norm)

        if val_obj < best_val_loss:
            best_val_loss = val_obj
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 25 == 0 or epoch == 0:
            print(
                f"[{label}] Epoch [{epoch+1:3d}/{epochs}] | "
                f"Train MSE(norm): {avg_train:.7f} | "
                f"Val MSE(norm): {val_mse_norm:.7f} | "
                f"LR: {lrs[-1]:.2e}"
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time = time.perf_counter() - t0
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "lrs": lrs,
        "train_time_s": train_time,
        "best_val_mse_norm": float(min(val_losses)),
    }


def evaluate_pricing_and_no_arbitrage(
    model: AsianPricingNet,
    X_test: np.ndarray,
    y_test: np.ndarray,
    bs_test: np.ndarray,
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
        "delta_in_01_strict_pct": delta_in_01,
        "delta_in_01_tol_pct": delta_in_01_tol,
        "delta_min": float(np.min(deltas)),
        "delta_max": float(np.max(deltas)),
    }
    return metrics, greeks


def run_honest_benchmark(
    model: AsianPricingNet,
    device: torch.device,
    mc_paths_bench: int = 10_000,
    n_steps: int = N_STEPS,
    seed: int = SEED,
) -> Dict[str, Any]:
    """
    Benchmark honnête sur le même domaine que l'entraînement, après warm-up complet sur la
    taille réelle du batch, médiane sur plusieurs runs avec perf_counter() et cuda.synchronize().
    """
    model.eval()
    sizes = [10_000, 100_000, 1_000_000]
    bench_results: Dict[str, Any] = {
        "mc_paths_bench": mc_paths_bench,
        "n_steps": n_steps,
        "sizes": {},
    }

    # Mesure calibrée MC CPU NumPy (float64) sur 2 000 options (médiane sur 3 runs)
    cpu_cal_n = 2_000
    cpu_params = sample_option_parameters(cpu_cal_n, seed=seed + 999)
    _ = monte_carlo_asian_call_cpu_numpy(
        cpu_params[:200], n_paths=mc_paths_bench, n_steps=n_steps, chunk_size=200, seed=seed
    )
    cpu_times = []
    for run_idx in range(3):
        t0 = time.perf_counter()
        _ = monte_carlo_asian_call_cpu_numpy(
            cpu_params, n_paths=mc_paths_bench, n_steps=n_steps, chunk_size=200, seed=seed + run_idx
        )
        cpu_times.append(time.perf_counter() - t0)
    cpu_cal_s = float(np.median(cpu_times))
    cpu_ops_per_s = cpu_cal_n / cpu_cal_s
    bench_results["mc_cpu_calibrated_n"] = cpu_cal_n
    bench_results["mc_cpu_calibrated_s"] = cpu_cal_s
    bench_results["mc_cpu_ops_per_s"] = cpu_ops_per_s

    # Mesure directe MC CPU pour 10 000 options (1 run complet, pour comparaison non extrapolée à 10k)
    params_10k_cpu = sample_option_parameters(10_000, seed=seed + 1001)
    t0 = time.perf_counter()
    _ = monte_carlo_asian_call_cpu_numpy(
        params_10k_cpu, n_paths=mc_paths_bench, n_steps=n_steps, chunk_size=200, seed=seed
    )
    mc_cpu_10k_measured_s = time.perf_counter() - t0
    bench_results["mc_cpu_10k_measured_s"] = mc_cpu_10k_measured_s

    for n_opts in sizes:
        params = sample_option_parameters(n_opts, seed=seed + n_opts)
        x_gpu = torch.as_tensor(params, dtype=torch.float32, device=device)

        # Warm-up complet sur la taille réelle du batch
        with torch.no_grad():
            for _ in range(5):
                _ = model(x_gpu)
        if device.type == "cuda":
            torch.cuda.synchronize()

        n_runs_nn = 20 if n_opts <= 100_000 else 10
        # 1) NN GPU (pur, float32)
        t_nn_pure = []
        with torch.no_grad():
            for _ in range(n_runs_nn):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = model(x_gpu)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_nn_pure.append(time.perf_counter() - t0)
        med_nn_pure = float(np.median(t_nn_pure))

        # 2) NN GPU (+ copie .cpu().numpy())
        t_nn_copy = []
        with torch.no_grad():
            for _ in range(n_runs_nn):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = model(x_gpu).cpu().numpy()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_nn_copy.append(time.perf_counter() - t0)
        med_nn_copy = float(np.median(t_nn_copy))

        # 3) Monte Carlo GPU vectorisé (PyTorch, float32, 10k chemins antithétiques)
        mc_chunk = 2_000
        # Warm-up GPU MC
        _ = monte_carlo_asian_call_gpu(
            params[: min(mc_chunk, n_opts)],
            n_paths=mc_paths_bench,
            n_steps=n_steps,
            antithetic=True,
            compute_greeks=False,
            chunk_size=mc_chunk,
            device=device,
            seed=seed,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()

        n_runs_mc = 5 if n_opts == 10_000 else (3 if n_opts == 100_000 else 1)
        t_mc_gpu = []
        last_mc_se = None
        for r_idx in range(n_runs_mc):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            mc_out = monte_carlo_asian_call_gpu(
                params,
                n_paths=mc_paths_bench,
                n_steps=n_steps,
                antithetic=True,
                compute_greeks=False,
                chunk_size=mc_chunk,
                device=device,
                seed=seed + r_idx,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_mc_gpu.append(time.perf_counter() - t0)
            last_mc_se = float(np.mean(mc_out["price_se"]))
        med_mc_gpu = float(np.median(t_mc_gpu))

        # 4) Monte Carlo CPU (NumPy) : mesuré directement à 10k, extrapolé linéairement au-delà
        if n_opts == 10_000:
            mc_cpu_s = mc_cpu_10k_measured_s
            mc_cpu_extrap = False
        else:
            mc_cpu_s = n_opts / cpu_ops_per_s
            mc_cpu_extrap = True

        bench_results["sizes"][str(n_opts)] = {
            "nn_gpu_pure_ms": med_nn_pure * 1000.0,
            "nn_gpu_copy_ms": med_nn_copy * 1000.0,
            "mc_gpu_ms": med_mc_gpu * 1000.0,
            "mc_cpu_ms": mc_cpu_s * 1000.0,
            "mc_cpu_extrapolated": mc_cpu_extrap,
            "mc_gpu_mean_se": last_mc_se,
            "speedup_nn_pure_vs_mc_gpu": med_mc_gpu / med_nn_pure,
            "speedup_nn_copy_vs_mc_gpu": med_mc_gpu / med_nn_copy,
            "speedup_nn_pure_vs_mc_cpu": mc_cpu_s / med_nn_pure,
            "nn_gpu_pure_ops_s": n_opts / med_nn_pure,
            "mc_gpu_ops_s": n_opts / med_mc_gpu,
        }

    return bench_results


def plot_convergence(hist_silu: Dict[str, Any], hist_relu: Dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    epochs = np.arange(1, len(hist_silu["train_losses"]) + 1)

    # Linéaire (zoom post-warmup epoch >= 10)
    axes[0].plot(epochs, hist_silu["train_losses"], label="SiLU Train", linewidth=2.0, color="#1f77b4")
    axes[0].plot(epochs, hist_silu["val_losses"], label="SiLU Val", linewidth=2.0, linestyle="--", color="#0b3d91")
    axes[0].plot(epochs, hist_relu["train_losses"], label="ReLU Train", linewidth=1.8, color="#ff7f0e", alpha=0.85)
    axes[0].plot(epochs, hist_relu["val_losses"], label="ReLU Val", linewidth=1.8, linestyle="--", color="#b84a00", alpha=0.85)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE normalisée")
    axes[0].set_title("Convergence de l'entraînement (SiLU vs ReLU)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Logarithmique + LR
    axes[1].plot(epochs, hist_silu["train_losses"], label="SiLU Train", linewidth=2.0, color="#1f77b4")
    axes[1].plot(epochs, hist_silu["val_losses"], label="SiLU Val", linewidth=2.0, linestyle="--", color="#0b3d91")
    axes[1].plot(epochs, hist_relu["train_losses"], label="ReLU Train", linewidth=1.8, color="#ff7f0e", alpha=0.85)
    axes[1].plot(epochs, hist_relu["val_losses"], label="ReLU Val", linewidth=1.8, linestyle="--", color="#b84a00", alpha=0.85)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MSE normalisée (échelle log)")
    axes[1].set_title("Convergence (Échelle Log + CosineAnnealingLR)")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3, which="both")

    ax_lr = axes[1].twinx()
    ax_lr.plot(epochs, hist_silu["lrs"], color="gray", linestyle=":", linewidth=1.4, label="LR")
    ax_lr.set_ylabel("Learning Rate", color="gray")
    ax_lr.tick_params(axis="y", labelcolor="gray")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_predictions_vs_real(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    bs_test: np.ndarray,
    mc_se_test: np.ndarray,
    metrics: Dict[str, float],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

    # Sous-échantillon visuel si nécessaire pour lisibilité (tous les 15k points avec faible alpha)
    axes[0].scatter(y_test, y_pred, alpha=0.25, s=10, color="#1f77b4", label="NN SiLU (Asiatique)")
    lim_max = float(max(y_test.max(), y_pred.max()))
    axes[0].plot([0, lim_max], [0, lim_max], "r--", linewidth=2.0, label="Prédiction parfaite (y = x)")
    axes[0].set_xlabel("Prix réel Monte Carlo GPU (€)")
    axes[0].set_ylabel("Prix prédit Neural Network (€)")
    axes[0].set_title(
        f"Prix Prédits vs Vérité Terrain MC\n"
        f"R² = {metrics['r2']:.6f} | RMSE = {metrics['rmse']:.4f}€ | MAE = {metrics['mae']:.4f}€"
    )
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Distribution des résidus vs bruit Monte Carlo moyen
    residuals = y_pred - y_test
    clip_bound = float(np.percentile(np.abs(residuals), 99.5))
    axes[1].hist(
        residuals,
        bins=80,
        range=(-clip_bound, clip_bound),
        color="#1f77b4",
        alpha=0.75,
        edgecolor="white",
        density=True,
        label="Résidus NN (Prédiction − MC)",
    )
    mean_mc_se = float(np.mean(mc_se_test))
    axes[1].axvline(-1.96 * mean_mc_se, color="#d62728", linestyle="--", linewidth=1.8,
                    label=f"IC 95% MC moyen (±{1.96 * mean_mc_se:.4f}€)")
    axes[1].axvline(1.96 * mean_mc_se, color="#d62728", linestyle="--", linewidth=1.8)
    axes[1].axvline(0.0, color="black", linestyle="-", linewidth=1.2)
    axes[1].set_xlabel("Résidu (Prédiction NN − Prix MC) [€]")
    axes[1].set_ylabel("Densité")
    axes[1].set_title(
        f"Distribution des résidus (biais = {np.mean(residuals):+.4f}€)\n"
        f"Écart moyen BS − Asiatique = {np.mean(bs_test - y_test):.2f}€"
    )
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_error_heatmap(
    X_test: np.ndarray,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    out_path: Path,
) -> None:
    df_err = pd.DataFrame(
        {
            "Moneyness": X_test[:, 0] / X_test[:, 1],
            "T": X_test[:, 2],
            "Sigma": X_test[:, 4],
            "AbsError": np.abs(y_pred - y_test),
        }
    )

    m_bins = [0.33, 0.7, 0.85, 0.95, 1.05, 1.2, 1.5, 3.01]
    m_labels = ["<0.70", "0.70-0.85", "0.85-0.95", "0.95-1.05", "1.05-1.20", "1.20-1.50", ">1.50"]
    t_bins = [0.1, 0.4, 0.8, 1.2, 1.6, 2.01]
    t_labels = ["0.1-0.4", "0.4-0.8", "0.8-1.2", "1.2-1.6", "1.6-2.0"]
    s_bins = [0.10, 0.18, 0.26, 0.34, 0.42, 0.51]
    s_labels = ["10-18%", "18-26%", "26-34%", "34-42%", "42-50%"]

    df_err["M_bin"] = pd.cut(df_err["Moneyness"], bins=m_bins, labels=m_labels)
    df_err["T_bin"] = pd.cut(df_err["T"], bins=t_bins, labels=t_labels)
    df_err["S_bin"] = pd.cut(df_err["Sigma"], bins=s_bins, labels=s_labels)

    piv_mt = df_err.pivot_table(index="T_bin", columns="M_bin", values="AbsError", aggfunc="mean", observed=False)
    piv_ms = df_err.pivot_table(index="S_bin", columns="M_bin", values="AbsError", aggfunc="mean", observed=False)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
    sns.heatmap(
        piv_mt, annot=True, fmt=".4f", cmap="YlOrRd", ax=axes[0],
        cbar_kws={"label": "MAE (€)"}, linewidths=0.4
    )
    axes[0].set_title("MAE (€) selon Moneyness (S/K) et Maturité (T)")
    axes[0].set_xlabel("Moneyness (S / K)")
    axes[0].set_ylabel("Maturité T (années)")

    sns.heatmap(
        piv_ms, annot=True, fmt=".4f", cmap="YlOrRd", ax=axes[1],
        cbar_kws={"label": "MAE (€)"}, linewidths=0.4
    )
    axes[1].set_title("MAE (€) selon Moneyness (S/K) et Volatilité (σ)")
    axes[1].set_xlabel("Moneyness (S / K)")
    axes[1].set_ylabel("Volatilité σ")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_greeks_comparison(
    spot_grid: np.ndarray,
    mc_curve: Dict[str, np.ndarray],
    silu_curve: Dict[str, np.ndarray],
    relu_curve: Dict[str, np.ndarray],
    mc_sub: Dict[str, np.ndarray],
    silu_sub: Dict[str, np.ndarray],
    greek_metrics: Dict[str, Dict[str, float]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))

    configs = [
        ("delta", "Delta (∂C / ∂S)", "Delta"),
        ("vega", "Vega (∂C / ∂σ)", "Vega"),
        ("gamma", "Gamma (∂²C / ∂S²)", "Gamma"),
    ]

    for col, (key, title, ylabel) in enumerate(configs):
        # Ligne 1 : courbes 1D en fonction du Spot S (K=100, T=1, r=3%, sigma=25%)
        ax_top = axes[0, col]
        ax_top.plot(spot_grid, mc_curve[key], "k-", linewidth=2.4, label="Monte Carlo Réf. (400k)")
        ax_top.plot(spot_grid, silu_curve[key], "--", color="#1f77b4", linewidth=2.2, label="NN SiLU (autograd)")
        ax_top.plot(spot_grid, relu_curve[key], ":", color="#ff7f0e", linewidth=2.0, label="NN ReLU (autograd)")
        ax_top.axvline(100.0, color="gray", linestyle="-.", linewidth=1.0, alpha=0.6)
        ax_top.set_title(f"{title} vs Spot S (K=100, T=1, σ=25%)")
        ax_top.set_xlabel("Spot S (€)")
        ax_top.set_ylabel(ylabel)
        ax_top.legend(fontsize=9)
        ax_top.grid(alpha=0.3)

        # Ligne 2 : scatter out-of-sample (2 000 options test, MC 400k vs autograd SiLU)
        ax_bot = axes[1, col]
        y_ref = mc_sub[key]
        y_nn = silu_sub[key]
        ax_bot.scatter(y_ref, y_nn, alpha=0.35, s=14, color="#1f77b4")
        lo = float(min(y_ref.min(), y_nn.min()))
        hi = float(max(y_ref.max(), y_nn.max()))
        ax_bot.plot([lo, hi], [lo, hi], "r--", linewidth=1.8)
        m = greek_metrics["silu"][key]
        ax_bot.set_title(f"SiLU {ylabel} vs MC (2 000 tests)\nR² = {m['r2']:.5f} | MAE = {m['mae']:.5f}")
        ax_bot.set_xlabel(f"{ylabel} MC Référence")
        ax_bot.set_ylabel(f"{ylabel} NN SiLU (autograd)")
        ax_bot.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_benchmark(bench: Dict[str, Any], out_path: Path) -> None:
    sizes_int = [10_000, 100_000, 1_000_000]
    labels = ["10 000", "100 000", "1 000 000"]

    nn_pure = [bench["sizes"][str(n)]["nn_gpu_pure_ms"] for n in sizes_int]
    nn_copy = [bench["sizes"][str(n)]["nn_gpu_copy_ms"] for n in sizes_int]
    mc_gpu = [bench["sizes"][str(n)]["mc_gpu_ms"] for n in sizes_int]
    mc_cpu = [bench["sizes"][str(n)]["mc_cpu_ms"] for n in sizes_int]

    sp_gpu = [bench["sizes"][str(n)]["speedup_nn_pure_vs_mc_gpu"] for n in sizes_int]
    sp_copy = [bench["sizes"][str(n)]["speedup_nn_copy_vs_mc_gpu"] for n in sizes_int]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))

    x = np.arange(len(labels))
    width = 0.19
    b1 = axes[0].bar(x - 1.5 * width, nn_pure, width, label="NN GPU pur (float32)", color="#1f77b4")
    b2 = axes[0].bar(x - 0.5 * width, nn_copy, width, label="NN GPU + copie CPU", color="#5da5da")
    b3 = axes[0].bar(x + 0.5 * width, mc_gpu, width, label=f"MC GPU PyTorch ({bench['mc_paths_bench']:,} paths)", color="#ff7f0e")
    b4 = axes[0].bar(x + 1.5 * width, mc_cpu, width, label=f"MC CPU NumPy* ({bench['mc_paths_bench']:,} paths)", color="#d62728")

    axes[0].set_yscale("log")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_xlabel("Nombre d'options pricées")
    axes[0].set_ylabel("Temps d'exécution (ms, échelle log)")
    axes[0].set_title("Temps de pricing : Neural Network vs Monte Carlo")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.3, axis="y", which="both")

    for bars in (b1, b3, b4):
        for bar in bars:
            val = bar.get_height()
            txt = f"{val:.2f}ms" if val < 1000 else f"{val/1000:.1f}s"
            axes[0].text(
                bar.get_x() + bar.get_width() / 2.0,
                val * 1.15,
                txt,
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=0,
            )

    # Panel 2 : Speedup GPU vs GPU
    w2 = 0.32
    s1 = axes[1].bar(x - w2 / 2, sp_gpu, w2, label="NN GPU (pur) vs MC GPU", color="#2ca02c")
    s2 = axes[1].bar(x + w2 / 2, sp_copy, w2, label="NN GPU (+ copie CPU) vs MC GPU", color="#98df8a")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_xlabel("Nombre d'options pricées")
    axes[1].set_ylabel("Facteur d'accélération (×)")
    axes[1].set_title("Speedup réel GPU vs GPU (PyTorch NN vs PyTorch MC)")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.3, axis="y")

    for bars in (s1, s2):
        for bar in bars:
            val = bar.get_height()
            axes[1].text(
                bar.get_x() + bar.get_width() / 2.0,
                val + max(sp_gpu) * 0.02,
                f"×{val:,.0f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

    fig.text(
        0.5, -0.02,
        "* MC CPU NumPy mesuré directement à 10k options et extrapolé linéairement à 100k et 1M à partir du débit CPU mesuré.",
        ha="center", fontsize=9, color="#444444", style="italic",
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_full_pipeline(
    dataset_path: Path = DATASET_PATH,
    epochs: int = 200,
    batch_size: int = 512,
    save_dir: Path = Path("."),
) -> Dict[str, Any]:
    set_all_seeds(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 74)
    print("DEEP PRICING — OPTIONS CALL ASIATIQUES ARITHMÉTIQUES (MONTE CARLO -> NN)")
    print("=" * 74)
    print(f"PyTorch : {torch.__version__} | Device : {device} ({gpu_name})")

    # 1. Chargement ou génération du dataset
    if not dataset_path.exists():
        print(f"Dataset absent ({dataset_path}), génération en cours...")
        df = generate_dataset(output_path=dataset_path, seed=SEED, with_greeks=True) if False else generate_dataset(
            output_path=dataset_path, n_samples=100_000, n_paths=100_000, n_steps=N_STEPS, seed=SEED, compute_greeks=True
        )
    else:
        df = pd.read_csv(dataset_path)
    print(f"\n📊 Dataset chargé : {df.shape[0]:,} options × {df.shape[1]} colonnes")
    print(
        f"   Erreur Std MC (100k paths) : moyenne={df['MC_Std_Error'].mean():.5f}€ | "
        f"médiane={df['MC_Std_Error'].median():.5f}€ | P95={df['MC_Std_Error'].quantile(0.95):.5f}€"
    )
    print(
        f"   Prix Asiatique moyen = {df['Asian_Call_Price'].mean():.4f}€ vs "
        f"Call Européen BS moyen = {df['BS_Call_Price'].mean():.4f}€ "
        f"(décote moyenne = {(df['BS_Call_Price'] - df['Asian_Call_Price']).mean():.4f}€)"
    )

    # 2. Split Train / Val / Test (70% / 15% / 15%) sans fuite de données
    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y = df["Asian_Call_Price"].to_numpy(dtype=np.float64)
    bs_all = df["BS_Call_Price"].to_numpy(dtype=np.float64)
    se_all = df["MC_Std_Error"].to_numpy(dtype=np.float64)

    idx = np.arange(len(df))
    idx_train, idx_temp = train_test_split(idx, test_size=0.30, random_state=SEED)
    idx_val, idx_test = train_test_split(idx_temp, test_size=0.50, random_state=SEED)

    X_train, y_train, bs_train = X[idx_train], y[idx_train], bs_all[idx_train]
    X_val, y_val, bs_val = X[idx_val], y[idx_val], bs_all[idx_val]
    X_test, y_test, bs_test, se_test = X[idx_test], y[idx_test], bs_all[idx_test], se_all[idx_test]

    print(f"📂 Split : Train={len(idx_train):,} | Val={len(idx_val):,} | Test={len(idx_test):,}")

    # Paramètres de normalisation calculés strictement sur Train
    x_mean = X_train.mean(axis=0)
    x_std = X_train.std(axis=0)
    y_mean = float(y_train.mean())
    y_std = float(y_train.std())

    # 3. Entraînement des deux architectures : SiLU (lisse + non-arbitrage) vs ReLU (baseline)
    print("\n🚀 Entraînement du modèle principal : MLP SiLU (5->128->128->128->1) + Non-Arbitrage...")
    model_silu = AsianPricingNet(
        x_mean, x_std, y_mean, y_std,
        hidden_sizes=(128, 128, 128),
        activation="silu",
        positive_output=True,
        softplus_beta=5.0,
    )
    n_params = sum(p.numel() for p in model_silu.parameters())
    print(f"   Nombre de paramètres : {n_params:,}")

    hist_silu = train_model(
        model_silu, X_train, y_train, bs_train, X_val, y_val, bs_val,
        device=device, epochs=epochs, batch_size=batch_size, lr=2e-3,
        lambda_bs=10.0, seed=SEED, label="SiLU",
    )

    print("\n🚀 Entraînement de la baseline : MLP ReLU (5->128->128->128->1, sans contrainte)...")
    model_relu = AsianPricingNet(
        x_mean, x_std, y_mean, y_std,
        hidden_sizes=(128, 128, 128),
        activation="relu",
        positive_output=False,
    )
    hist_relu = train_model(
        model_relu, X_train, y_train, bs_train, X_val, y_val, bs_val,
        device=device, epochs=epochs, batch_size=batch_size, lr=2e-3,
        lambda_bs=0.0, seed=SEED, label="ReLU",
    )

    # 4. Évaluation rigoureuse (float64 sur y_test réel)
    metrics_silu, greeks_test_silu = evaluate_pricing_and_no_arbitrage(model_silu, X_test, y_test, bs_test, device)
    metrics_relu, greeks_test_relu = evaluate_pricing_and_no_arbitrage(model_relu, X_test, y_test, bs_test, device)

    print("\n" + "=" * 74)
    print("📈 ÉVALUATION SUR LE TEST SET (15 000 options, vérité terrain float64)")
    print("=" * 74)
    for name, m in [("SiLU (C∞ + Non-Arbitrage)", metrics_silu), ("ReLU (Baseline)", metrics_relu)]:
        print(f"\n--- {name} ---")
        print(f"  R² Score                     : {m['r2']:.6f}")
        print(f"  MSE / RMSE / MAE             : {m['mse']:.6f} / {m['rmse']:.4f}€ / {m['mae']:.4f}€")
        print(f"  Global (y>0) Médiane / MAPE  : {m['median_rel_err_global_pct']:.3f}% / {m['mape_global_pct']:.3f}% | <1%: {m['pct_lt_1pct_global']:.2f}%")
        print(f"  Call ≥ 1€    Médiane / MAPE  : {m['median_rel_err_ge1_pct']:.3f}% / {m['mape_ge1_pct']:.3f}% | <1%: {m['pct_lt_1pct_ge1']:.2f}%")
        print(f"  Call ≥ 5€    Médiane / MAPE  : {m['median_rel_err_ge5_pct']:.3f}% / {m['mape_ge5_pct']:.3f}% | <1%: {m['pct_lt_1pct_ge5']:.2f}%")
        print(f"  Non-arbitrage C < 0          : {m['viol_neg_strict_pct']:.2f}% strict | {m['viol_neg_001_pct']:.2f}% (>0.01€) | min={m['min_pred_price']:.5f}€")
        print(f"  Non-arbitrage C > C_BS       : {m['viol_above_bs_strict_pct']:.2f}% strict | {m['viol_above_bs_001_pct']:.2f}% (>0.01€) | max excès={m['max_bs_excess']:+.5f}€")
        print(f"  Delta ∈ [0, 1]               : {m['delta_in_01_strict_pct']:.2f}% strict | {m['delta_in_01_tol_pct']:.2f}% (±0.01) | [{m['delta_min']:.4f}, {m['delta_max']:.4f}]")

    # 5. Validation quantitative des Greeks (autograd vs MC haute précision 400k chemins)
    print("\n📐 Validation des Greeks par PyTorch autograd vs Monte Carlo (400 000 chemins)...")
    n_greek_eval = 2_000
    X_greek_sub = X_test[:n_greek_eval]
    mc_sub = monte_carlo_asian_call_gpu(
        X_greek_sub, n_paths=400_000, n_steps=N_STEPS, antithetic=True,
        compute_greeks=True, gamma_rel_bump=0.01, chunk_size=250, device=device, seed=SEED + 77,
    )
    silu_sub = compute_autograd_greeks(model_silu, X_greek_sub, device=device)
    relu_sub = compute_autograd_greeks(model_relu, X_greek_sub, device=device)

    greek_metrics: Dict[str, Dict[str, Dict[str, float]]] = {"silu": {}, "relu": {}}
    for m_key, pred_dict in [("silu", silu_sub), ("relu", relu_sub)]:
        for g_key in ("delta", "vega", "gamma"):
            greek_metrics[m_key][g_key] = {
                "r2": float(r2_score(mc_sub[g_key], pred_dict[g_key])),
                "mae": float(mean_absolute_error(mc_sub[g_key], pred_dict[g_key])),
                "rmse": float(np.sqrt(mean_squared_error(mc_sub[g_key], pred_dict[g_key]))),
                "mc_mean_se": float(np.mean(mc_sub[f"{g_key}_se"])),
            }

    for g_key in ("delta", "vega", "gamma"):
        ms = greek_metrics["silu"][g_key]
        mr = greek_metrics["relu"][g_key]
        print(
            f"  {g_key.upper():5s} | SiLU: R²={ms['r2']:.6f}, MAE={ms['mae']:.6f} | "
            f"ReLU: R²={mr['r2']:.6f}, MAE={mr['mae']:.6f} | (MC SE moyen={ms['mc_mean_se']:.6f})"
        )

    # Courbes 1D des Greeks vs Spot S (K=100, T=1.0, r=0.03, sigma=0.25)
    spot_grid = np.linspace(60.0, 140.0, 81)
    curve_params = np.column_stack(
        [
            spot_grid,
            np.full_like(spot_grid, 100.0),
            np.full_like(spot_grid, 1.0),
            np.full_like(spot_grid, 0.03),
            np.full_like(spot_grid, 0.25),
        ]
    )
    mc_curve = monte_carlo_asian_call_gpu(
        curve_params, n_paths=400_000, n_steps=N_STEPS, antithetic=True,
        compute_greeks=True, gamma_rel_bump=0.01, chunk_size=81, device=device, seed=SEED + 88,
    )
    silu_curve = compute_autograd_greeks(model_silu, curve_params, device=device)
    relu_curve = compute_autograd_greeks(model_relu, curve_params, device=device)

    # 6. Benchmark honnête GPU vs GPU vs CPU
    print("\n⚡ Exécution du benchmark honnête (10k / 100k / 1M options)...")
    bench = run_honest_benchmark(model_silu, device=device, mc_paths_bench=10_000, n_steps=N_STEPS, seed=SEED)
    print("\n" + "=" * 74)
    print(f"🏆 BENCHMARK DE PERFORMANCE (MC = {bench['mc_paths_bench']:,} chemins antithétiques, M = {N_STEPS})")
    print("=" * 74)
    for n_str, b in bench["sizes"].items():
        extrap_tag = " (extrap. linéaire)" if b["mc_cpu_extrapolated"] else " (mesuré)"
        print(f"\n--- {int(n_str):,} options ---")
        print(f"  NN GPU (pur, float32)    : {b['nn_gpu_pure_ms']:9.2f} ms ({b['nn_gpu_pure_ops_s']:>14,.0f} ops/s)")
        print(f"  NN GPU (+ copie CPU)     : {b['nn_gpu_copy_ms']:9.2f} ms")
        print(f"  MC GPU PyTorch (float32) : {b['mc_gpu_ms']:9.2f} ms ({b['mc_gpu_ops_s']:>14,.0f} ops/s) | SE MC={b['mc_gpu_mean_se']:.4f}€")
        print(f"  MC CPU NumPy (float64)   : {b['mc_cpu_ms']:9.2f} ms{extrap_tag}")
        print(f"  ⚡ Speedup NN GPU pur vs MC GPU  : ×{b['speedup_nn_pure_vs_mc_gpu']:,.1f}")
        print(f"  ⚡ Speedup NN GPU+CPU vs MC GPU  : ×{b['speedup_nn_copy_vs_mc_gpu']:,.1f}")
        print(f"  ⚡ Speedup NN GPU pur vs MC CPU  : ×{b['speedup_nn_pure_vs_mc_cpu']:,.1f}")

    # 7. Génération et sauvegarde des 5 graphiques
    save_dir = Path(save_dir)
    plot_convergence(hist_silu, hist_relu, save_dir / "convergence.png")
    plot_predictions_vs_real(y_test, greeks_test_silu["price"], bs_test, se_test, metrics_silu, save_dir / "predictions_vs_real.png")
    plot_error_heatmap(X_test, y_test, greeks_test_silu["price"], save_dir / "error_heatmap.png")
    plot_greeks_comparison(
        spot_grid, mc_curve, silu_curve, relu_curve, mc_sub, silu_sub, greek_metrics,
        save_dir / "greeks_autograd.png",
    )
    plot_benchmark(bench, save_dir / "benchmark.png")

    summary: Dict[str, Any] = {
        "hardware": {"gpu": gpu_name, "torch_version": torch.__version__},
        "dataset": {
            "n_samples": int(len(df)),
            "n_train": int(len(idx_train)),
            "n_val": int(len(idx_val)),
            "n_test": int(len(idx_test)),
            "n_paths_mc": 100_000,
            "n_steps": N_STEPS,
            "mc_se_mean": float(df["MC_Std_Error"].mean()),
            "mc_se_median": float(df["MC_Std_Error"].median()),
            "mc_se_p95": float(df["MC_Std_Error"].quantile(0.95)),
            "mc_se_max": float(df["MC_Std_Error"].max()),
            "mean_asian_price": float(df["Asian_Call_Price"].mean()),
            "mean_bs_price": float(df["BS_Call_Price"].mean()),
            "mean_geom_price": float(df["Geom_Asian_Price"].mean()),
            "mean_bs_minus_asian": float((df["BS_Call_Price"] - df["Asian_Call_Price"]).mean()),
        },
        "model": {
            "hidden_sizes": [128, 128, 128],
            "n_params": n_params,
            "epochs": epochs,
            "batch_size": batch_size,
            "train_time_silu_s": hist_silu["train_time_s"],
            "train_time_relu_s": hist_relu["train_time_s"],
        },
        "metrics_silu": metrics_silu,
        "metrics_relu": metrics_relu,
        "greeks_2000_test": greek_metrics,
        "benchmark": bench,
    }
    with open(save_dir / "results_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n✅ Pipeline terminé ! 5 graphiques et results_summary.json sauvegardés.")
    return summary


if __name__ == "__main__":
    run_full_pipeline()
