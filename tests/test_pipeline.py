"""Test de bout en bout du pipeline réduit et du chargement du dataset."""

from __future__ import annotations

import json

import pandas as pd
import pytest
import torch

import Deep_Pricing_Asian_Options as pipeline
from generate_dataset import FEATURE_COLUMNS

FIGURES = ("convergence", "predictions_vs_real", "error_heatmap", "greeks_autograd", "learning_curve", "benchmark")


def test_load_dataset_names_missing_columns(tmp_path):
    path = tmp_path / "sans_greeks.csv"
    pd.DataFrame([[1.0] * 7], columns=FEATURE_COLUMNS + ["Asian_Call_Price", "BS_Call_Price"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="MC_Delta"):
        pipeline.load_dataset(path)


def test_quick_pipeline_runs_on_cpu(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        pipeline,
        "QUICK",
        pipeline.PipelineConfig(
            n_samples=200, n_paths=500, n_updates=20, seeds=(42,), curve_sizes=(50, 140), lambda_grid=(1.0,),
            n_greek_options=20, n_greek_paths=500, n_ref_options=20, n_ref_paths=2_000, bench_sizes=(100,),
        ),
    )
    pipeline.run_full_pipeline(dataset_path=tmp_path / "d.csv", save_dir=tmp_path, quick=True)

    summary = json.loads((tmp_path / "results_summary.json").read_text(encoding="utf-8"))
    assert set(summary["models"]) == {"relu", "silu", "silu_diff"}
    assert {(p["size"], p["kind"]) for p in summary["learning_curve"]} == {
        (50, "silu"), (50, "silu_diff"), (140, "silu"), (140, "silu_diff")
    }
    for name in FIGURES:
        assert (tmp_path / f"{name}.png").exists(), name
