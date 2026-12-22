"""Graphiques du projet. Une couleur fixe par modèle, le noir pour la référence Monte Carlo."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, NullLocator
import numpy as np
import pandas as pd
import seaborn as sns

ANALYTIC = "#6a4ce2"
COLORS = {"silu": "#257de0", "silu_long": "#257de0", "relu": "#f47230", "silu_diff": "#00b894"}
LABELS = {"relu": "ReLU (prix)", "silu": "SiLU (prix)", "silu_long": "SiLU (prix), 2× plus long", "silu_diff": "SiLU différentiel (prix + Greeks)"}
INK, MUTED = "#191919", "#666666"
GREEKS = (("delta", "Delta"), ("vega", "Vega"), ("gamma", "Gamma"))

plt.rcParams.update(
    {
        "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb",
        "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.8, "axes.axisbelow": True,
        "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "legend.frameon": False, "lines.linewidth": 2.0,
    }
)


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_convergence(histories: Dict[str, Dict[str, Any]], path: Path) -> None:
    """Erreur de prix en validation pendant l'entraînement."""
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for kind, hist in histories.items():
        ax.plot(hist["steps"], hist["val_losses"], color=COLORS[kind], label=LABELS[kind], linewidth=1.6)
    ax.set_yscale("log")
    ax.set_xlabel("Mises à jour du réseau")
    ax.set_ylabel("MSE du prix en validation / variance (log)")
    ax.set_title("Convergence sur le prix")
    ax.legend()
    _save(fig, path)


def plot_predictions_vs_real(
    y_test: np.ndarray, y_pred: np.ndarray, se_test: np.ndarray, metrics: Dict[str, float], path: Path
) -> None:
    """Prix prédits contre Monte Carlo, et distribution des erreurs."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")
    color = COLORS["silu_diff"]
    axes[0].scatter(y_test, y_pred, s=10, alpha=0.25, color=color, linewidths=0, rasterized=True)
    top = float(max(y_test.max(), y_pred.max()))
    axes[0].plot([0, top], [0, top], color=INK, linewidth=1.0, linestyle="--", label="Prédiction parfaite")
    axes[0].set(xlabel="Prix Monte Carlo (€)", ylabel="Prix du réseau (€)")
    axes[0].set_title(f"SiLU différentiel : RMSE = {metrics['rmse']:.4f} €, MAE = {metrics['mae']:.4f} €")
    axes[0].legend(loc="upper left")

    residuals = y_pred - y_test
    bound = float(np.percentile(np.abs(residuals), 99.5))
    axes[1].hist(residuals, bins=80, range=(-bound, bound), color=color, edgecolor="white", linewidth=0.4)
    noise = 1.96 * float(se_test.mean())
    axes[1].axvspan(-noise, noise, color=MUTED, alpha=0.18, linewidth=0, label=f"Bruit moyen des labels (±{noise:.4f} €)")
    axes[1].set(xlabel="Prix du réseau − prix Monte Carlo (€)", ylabel="Nombre d'options de test")
    axes[1].set_title(f"Erreurs sur le test (biais = {residuals.mean():+.4f} €)")
    axes[1].set_ylim(top=1.18 * axes[1].get_ylim()[1])
    axes[1].legend(loc="upper left")
    _save(fig, path)


def plot_error_heatmap(X_test: np.ndarray, y_test: np.ndarray, y_pred: np.ndarray, path: Path) -> None:
    """Erreur absolue moyenne selon la moneyness, la maturité et la volatilité."""
    df = pd.DataFrame(
        {
            "m": pd.cut(
                X_test[:, 0] / X_test[:, 1], [0.33, 0.7, 0.85, 0.95, 1.05, 1.2, 1.5, 3.01],
                labels=["< 0,70", "0,70-0,85", "0,85-0,95", "0,95-1,05", "1,05-1,20", "1,20-1,50", "> 1,50"],
            ),
            "t": pd.cut(
                X_test[:, 2], [0.1, 0.4, 0.8, 1.2, 1.6, 2.01],
                labels=["0,1-0,4", "0,4-0,8", "0,8-1,2", "1,2-1,6", "1,6-2,0"],
            ),
            "s": pd.cut(
                X_test[:, 4], [0.10, 0.18, 0.26, 0.34, 0.42, 0.51],
                labels=["10-18 %", "18-26 %", "26-34 %", "34-42 %", "42-50 %"],
            ),
            "err": np.abs(y_pred - y_test),
        }
    )
    tables = [df.pivot_table(index=row, columns="m", values="err", observed=False) for row in ("t", "s")]
    vmax = max(float(np.nanmax(t.to_numpy())) for t in tables)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), layout="constrained")
    for ax, table, name in zip(axes, tables, ("Maturité (années)", "Volatilité")):
        sns.heatmap(
            table, annot=True, fmt=".4f", cmap="Blues", vmin=0.0, vmax=vmax, ax=ax, linewidths=2, linecolor="white",
            cbar=ax is axes[1], cbar_kws={"label": "Erreur absolue moyenne (€)"}, annot_kws={"fontsize": 9.5},
        )
        ax.grid(False)
        ax.set(xlabel="Moneyness S / K", ylabel=name)
        ax.set_title(f"Erreur de prix par moneyness et {name.split(' (')[0].lower()}")
        ax.tick_params(axis="x", rotation=30)
        ax.tick_params(axis="y", rotation=0)
    _save(fig, path)


def plot_greeks(
    spot: np.ndarray, reference: Dict[str, np.ndarray], curves: Dict[str, Dict[str, np.ndarray]], path: Path
) -> None:
    """Greeks selon le spot (haut) et écart avec la référence Monte Carlo (bas)."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, layout="constrained")
    for col, (key, name) in enumerate(GREEKS):
        top, bottom = axes[0, col], axes[1, col]
        top.plot(spot, reference[key], color=INK, linewidth=3.2, alpha=0.85, label="Monte Carlo")
        bottom.axhline(0.0, color=INK, linewidth=1.0)
        for kind, curve in curves.items():
            top.plot(spot, curve[key], color=COLORS[kind], linewidth=1.6, label=LABELS[kind])
            if kind != "relu":
                bottom.plot(spot, curve[key] - reference[key], color=COLORS[kind], linewidth=1.6)
        top.set_title(name + (" (jamais appris)" if key == "gamma" else ""))
        bottom.set_title(f"Erreur sur {name}")
        bottom.set_xlabel("Spot S (€)")
    axes[0, 0].set_ylabel("Valeur")
    axes[1, 0].set_ylabel("Réseau − Monte Carlo")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=4)
    fig.supxlabel(
        "K = 100, T = 1 an, r = 3 %, σ = 25 %. En bas, le ReLU est omis : son erreur, bien plus grande, écraserait les deux autres.",
        fontsize=9.5, color=MUTED,
    )
    _save(fig, path)


def plot_learning_curve(points: List[Dict[str, Any]], path: Path) -> None:
    """Erreur de test selon la taille du jeu d'entraînement (moyenne et min-max sur les graines)."""
    df = pd.DataFrame(points)
    panels = (("rmse_price", "Prix (€)"), ("rmse_delta", "Delta"), ("rmse_vega", "Vega"), ("rmse_gamma", "Gamma (jamais appris)"))
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), layout="constrained")
    for ax, (key, name) in zip(axes, panels):
        for kind, style in (("silu", "o:"), ("silu_long", "s-"), ("silu_diff", "o-")):
            g = df[df["kind"] == kind].groupby("size")[key]
            mean = g.mean()
            ax.fill_between(mean.index, g.min(), g.max(), color=COLORS[kind], alpha=0.18, linewidth=0)
            ax.plot(mean.index, mean, style, color=COLORS[kind], markersize=7, label=LABELS[kind])
        ax.set(xscale="log", yscale="log", xlabel="Options d'entraînement")
        ax.set_title(name)
        sizes = sorted(df["size"].unique())
        ax.set_xticks(sizes, [f"{s:,}".replace(",", " ") for s in sizes])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.4g}".replace(".", ",")))
        ax.yaxis.set_minor_formatter(NullFormatter())
    axes[0].set_ylabel("RMSE sur le test (log)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3)
    _save(fig, path)


def plot_benchmark(bench: Dict[str, Any], path: Path) -> None:
    """Précision du Monte Carlo selon le nombre de chemins, puis temps de calcul des trois méthodes."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), layout="constrained")
    price = bench["comparisons"]["price"]
    for curve, style, label in (
        (price["curve_without_control"], ":", "Monte Carlo antithétique"),
        (price["curve"], "-", "Monte Carlo + variable de contrôle"),
    ):
        axes[0].plot([c["n_paths"] for c in curve], [c["price"] for c in curve], style, color=INK, marker="o",
                     markersize=6, label=label)
    axes[0].axhline(bench["nn_rmse"]["price"], color=COLORS["silu_diff"], label=LABELS["silu_diff"])
    axes[0].axhline(bench["analytic_rmse"]["price"], color=ANALYTIC, linestyle="--", label="Approximation analytique")
    axes[0].set(xscale="log", yscale="log", xlabel="Chemins par option", ylabel="RMSE du prix (€, log)")
    axes[0].set_title("Combien de chemins pour égaler le réseau ?")
    axes[0].legend(loc="upper right")

    rows = []
    for key, name in (("price", "Prix seul"), ("price_and_greeks", "Prix + Greeks")):
        entry = bench["comparisons"][key]
        rows.append((f"{name}\nréseau", entry["nn_us_per_option"], COLORS["silu_diff"], ""))
        rows.append((f"{name}\nanalytique", entry["analytic_us_per_option"], ANALYTIC, ""))
        if entry["mc_us_per_option"] is not None:
            speedup = f"  (×{entry['speedup']:,.0f})".replace(",", " ")
            rows.append((f"{name}\nMonte Carlo", entry["mc_us_per_option"], INK, speedup))
    values = [r[1] for r in rows]
    axes[1].barh(range(len(rows)), values, color=[r[2] for r in rows], height=0.6)
    for y, (_, value, _, note) in enumerate(rows):
        axes[1].text(value * 1.15, y, f"{value:.3g} µs{note}".replace(".", ","), va="center")
    axes[1].set_yticks(range(len(rows)), [r[0] for r in rows])
    axes[1].invert_yaxis()
    axes[1].set_xscale("log")
    axes[1].set_xlim(min(values) / 3, max(values) * 60)
    axes[1].grid(axis="y", visible=False)
    axes[1].set_xlabel("Temps par option (µs, log)")
    axes[1].set_title("Temps par option (Monte Carlo : à la précision du réseau)")
    _save(fig, path)
