"""
Réseau de pricing, Greeks par autodifférentiation et entraînement (prix seul ou différentiel).

L'entraînement différentiel ajoute à la perte l'erreur sur Delta et Vega, obtenus en dérivant le réseau.
Gamma n'est jamais appris : il sert de test indépendant de la qualité des dérivées.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SPOT, SIGMA = 0, 4  # colonnes de S et sigma dans les entrées


@dataclass
class TrainingData:
    """Paramètres (S, K, T, r, sigma) et labels Monte Carlo, en unités physiques."""

    X: np.ndarray
    price: np.ndarray
    bs: np.ndarray
    delta: np.ndarray
    vega: np.ndarray

    def subset(self, n: int) -> "TrainingData":
        """Les n premières options."""
        return TrainingData(**{f.name: getattr(self, f.name)[:n] for f in fields(self)})

    def tensors(self, device: torch.device) -> Dict[str, torch.Tensor]:
        return {
            f.name: torch.tensor(getattr(self, f.name), dtype=torch.float32, device=device) for f in fields(self)
        }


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
        x = torch.tensor(np.asarray(x_raw_np[start:end]), dtype=torch.float32, device=device)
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


def build_model(kind: str, train: TrainingData, seed: int = 42) -> AsianPricingNet:
    """
    Construit un des trois modèles comparés, normalisé sur le jeu d'entraînement :
    `relu` (baseline sans contrainte), `silu` et `silu_diff` (même réseau, seule la perte change).
    """
    if kind not in ("relu", "silu", "silu_diff"):
        raise ValueError(f"Modèle inconnu : {kind}")
    smooth = kind != "relu"
    torch.manual_seed(seed)
    return AsianPricingNet(
        train.X.mean(axis=0),
        train.X.std(axis=0),
        float(train.price.mean()),
        float(train.price.std()),
        activation="silu" if smooth else "relu",
        positive_output=smooth,
    )


def _price_and_first_greeks(
    model: nn.Module, x: torch.Tensor, create_graph: bool
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = x.detach().requires_grad_(True)
    price = model(x).squeeze(-1)
    grad = torch.autograd.grad(price.sum(), x, create_graph=create_graph)[0]
    return price, grad[:, SPOT], grad[:, SIGMA]


def train_model(
    model: AsianPricingNet,
    train: TrainingData,
    val: TrainingData,
    device: torch.device,
    n_updates: int = 27_400,
    eval_every: int = 137,
    batch_size: int = 512,
    lr: float = 2e-3,
    weight_decay: float = 1e-5,
    lambda_bs: float = 0.0,
    lambda_delta: float = 0.0,
    lambda_vega: float = 0.0,
    seed: int = 42,
    label: str = "",
) -> Dict[str, Any]:
    """
    Entraîne le modèle et garde le checkpoint dont l'erreur de prix en validation est la plus faible.

    Perte = MSE(prix)/Var + lambda_delta * MSE(Delta)/Var + lambda_vega * MSE(Vega)/Var
            + lambda_bs * pénalité sur C > C_BS.
    La durée se compte en mises à jour, pour comparer à budget égal des jeux de tailles différentes.
    """
    model = model.to(device)
    tr, va = train.tensors(device), val.tensors(device)
    n = len(train.X)
    batch_size = min(batch_size, n)
    differential = lambda_delta > 0.0 or lambda_vega > 0.0
    var = {key: max(float(getattr(train, key).var()), 1e-12) for key in ("price", "delta", "vega")}

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_updates, eta_min=1e-5)
    gen = torch.Generator(device=device).manual_seed(seed)

    history: Dict[str, Any] = {"steps": [], "train_losses": [], "val_losses": []}
    best_val = float("inf")
    best_state: Dict[str, torch.Tensor] = {}
    running = torch.zeros((), device=device)
    n_running = 0
    perm, cursor = torch.randperm(n, generator=gen, device=device), 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    model.train()
    for step in range(1, n_updates + 1):
        if cursor + batch_size > n:
            perm, cursor = torch.randperm(n, generator=gen, device=device), 0
        idx = perm[cursor : cursor + batch_size]
        cursor += batch_size

        if differential:
            pred, delta, vega = _price_and_first_greeks(model, tr["X"][idx], create_graph=True)
        else:
            pred = model(tr["X"][idx]).squeeze(-1)
        price_loss = F.mse_loss(pred, tr["price"][idx]) / var["price"]
        loss = price_loss
        if differential:
            loss = loss + lambda_delta * F.mse_loss(delta, tr["delta"][idx]) / var["delta"]
            loss = loss + lambda_vega * F.mse_loss(vega, tr["vega"][idx]) / var["vega"]
        if lambda_bs > 0.0:
            loss = loss + lambda_bs * F.relu(pred - tr["bs"][idx]).pow(2).mean() / var["price"]

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        running += price_loss.detach()
        n_running += 1

        if step % eval_every == 0 or step == n_updates:
            with torch.no_grad():
                val_loss = float(F.mse_loss(model(va["X"]).squeeze(-1), va["price"])) / var["price"]
            history["steps"].append(step)
            history["train_losses"].append(float(running) / n_running)
            history["val_losses"].append(val_loss)
            running.zero_()
            n_running = 0
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if device.type == "cuda":
        torch.cuda.synchronize()
    history["train_time_s"] = time.perf_counter() - t0

    model.load_state_dict(best_state)
    model.eval()
    _, delta, vega = _price_and_first_greeks(model, va["X"], create_graph=False)
    history["best_val_mse_norm"] = best_val
    history["val_greeks_norm"] = {
        "delta": float(F.mse_loss(delta, va["delta"])) / var["delta"],
        "vega": float(F.mse_loss(vega, va["vega"])) / var["vega"],
    }
    if label:
        print(f"[{label}] {n_updates:,} mises à jour en {history['train_time_s']:.0f} s | MSE val (norm.) {best_val:.2e}")
    return history


@dataclass(frozen=True)
class TrainingJob:
    """Un entraînement : modèle, graine, taille du jeu d'entraînement et poids de la perte différentielle."""

    kind: str
    seed: int
    size: int
    n_updates: int
    lambda_delta: float = 0.0
    lambda_vega: float = 0.0


def run_job(
    job: TrainingJob, train: TrainingData, val: TrainingData, device: torch.device
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Exécute un entraînement et renvoie (poids du réseau, historique)."""
    data = train.subset(job.size)
    model = build_model(job.kind, data, seed=job.seed)
    history = train_model(
        model, data, val, device,
        n_updates=job.n_updates,
        lambda_bs=0.0 if job.kind == "relu" else 10.0,
        lambda_delta=job.lambda_delta,
        lambda_vega=job.lambda_vega,
        seed=job.seed,
        label=f"{job.kind}, graine {job.seed}, {job.size:,} options",
    )
    return {k: v.cpu().numpy() for k, v in model.state_dict().items()}, history


_worker: Dict[str, Any] = {}


def _init_worker(train: TrainingData, val: TrainingData, devices: "mp.Queue[str]") -> None:
    _worker.update(train=train, val=val, device=torch.device(devices.get()))


def _run_job_in_worker(job: TrainingJob) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    return run_job(job, _worker["train"], _worker["val"], _worker["device"])


def run_jobs(
    jobs: Sequence[TrainingJob], train: TrainingData, val: TrainingData, workers_per_gpu: int = 2
) -> List[Tuple[Dict[str, np.ndarray], Dict[str, Any]]]:
    """Répartit les entraînements sur tous les GPU disponibles (en série sur CPU). Conserve l'ordre de `jobs`."""
    if not torch.cuda.is_available():
        return [run_job(job, train, val, torch.device("cpu")) for job in jobs]
    names = [f"cuda:{i}" for i in range(torch.cuda.device_count())] * workers_per_gpu
    ctx = mp.get_context("spawn")
    devices = ctx.Queue()
    for name in names:
        devices.put(name)
    with ctx.Pool(len(names), initializer=_init_worker, initargs=(train, val, devices)) as pool:
        return pool.map(_run_job_in_worker, jobs, chunksize=1)


def restore_model(
    job: TrainingJob, state: Dict[str, np.ndarray], train: TrainingData, device: torch.device
) -> AsianPricingNet:
    """Reconstruit un réseau entraîné à partir de ses poids."""
    model = build_model(job.kind, train.subset(job.size), seed=job.seed)
    model.load_state_dict({k: torch.as_tensor(v) for k, v in state.items()})
    return model.to(device).eval()
