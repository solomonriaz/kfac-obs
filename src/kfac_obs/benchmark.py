"""Reproducible benchmark suite for kfac-obs: Hessian ESD, sparsity Pareto, OBS ablation, and correlated-input test."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kfac_obs.curvature import collect_linear_layer_stats, lanczos_slq
from kfac_obs.pruning import prune_model


class DenseMLP(nn.Module):
    def __init__(self, in_dim: int = 100, hidden: int = 64, num_classes: int = 10) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.fc1(x))
        h = F.gelu(self.fc2(h))
        return self.fc3(h)


def make_correlated_dataset(
    n_train: int = 3500,
    n_test: int = 1000,
    in_dim: int = 80,
    correlation: float = 0.85,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Nonlinear 10-class dataset with tunable AR(1) feature correlation (exposes diagonal-Fisher failure!)."""
    rng = np.random.default_rng(seed)
    # Build AR(1) Toeplitz covariance matrix Sigma_{ij} = rho^{|i-j|}
    idx = np.arange(in_dim)
    cov = correlation ** np.abs(idx[:, None] - idx[None, :])
    L = np.linalg.cholesky(cov + 1e-6 * np.eye(in_dim))

    # Clean 10-class nonlinear cluster mixture embedded in AR(1)-correlated feature space (dense ~95%!).
    centers = rng.normal(0.0, 0.9, size=(10, in_dim)) @ L.T
    # Normalize cluster radii so overlap stays realistic yet strongly learnable.
    centers = centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-6) * np.sqrt(in_dim) * 0.45

    def _gen(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        ys = np.arange(n, dtype=np.int64) % 10
        rng.shuffle(ys)
        z = rng.normal(0.0, 0.85, size=(n, in_dim))
        x = centers[ys] + z @ L.T
        # Mild nonlinear warp so a linear classifier isn't optimal.
        x[:, ::4] += 0.25 * np.tanh(x[:, 1::4])
        return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(ys)

    x_tr, y_tr = _gen(n_train)
    x_te, y_te = _gen(n_test)
    return x_tr, y_tr, x_te, y_te


def _train(x_tr: torch.Tensor, y_tr: torch.Tensor, epochs: int = 65, seed: int = 42) -> DenseMLP:
    torch.manual_seed(seed)
    m = DenseMLP(in_dim=x_tr.shape[1], hidden=96, num_classes=10)
    opt = torch.optim.AdamW(m.parameters(), lr=5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = x_tr.shape[0]
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(n)
        for s in range(0, n, 128):
            idx = perm[s : s + 128]
            loss = F.cross_entropy(m(x_tr[idx]), y_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    m.eval()
    return m


@torch.no_grad()
def _eval(m: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    logits = m(x)
    return float(F.cross_entropy(logits, y).item()), float((logits.argmax(dim=-1) == y).float().mean().item())


def run_full_benchmark(out_json: str | Path = "results/benchmark.json", seed: int = 42) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[kfac-obs] 1/4 training dense baseline on correlated dataset (rho=0.85)...")
    x_tr, y_tr, x_te, y_te = make_correlated_dataset(n_train=5000, n_test=1200, in_dim=64, correlation=0.88, seed=seed)
    base = _train(x_tr, y_tr, epochs=65, seed=seed)
    b_loss, b_acc = _eval(base, x_te, y_te)
    print(f"  dense baseline: acc={b_acc:.4f}, loss={b_loss:.4f}, params={sum(p.numel() for p in base.parameters())}")

    x_cal, y_cal = x_tr[:512], y_tr[:512]
    print("[kfac-obs] 2/4 computing exact Lanczos SLQ Hessian eigenspectrum (dense & pruned)...")
    esd_dense = lanczos_slq(base, x_cal[:256], y_cal[:256], n_iter=35, n_probes=6, seed=seed)
    print(f"  dense Hessian: lambda_max={esd_dense['lambda_max']:.2f}, trace={esd_dense['trace_est']:.1f}")

    stats = collect_linear_layer_stats(base, x_cal, y_cal, damping=5e-3)
    methods = ("magnitude", "taylor_1", "wanda", "diag_obs", "woodfisher_obs", "obc_obs", "kfac_obs")
    sparsities = (0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95)

    print("[kfac-obs] 3/4 sweeping one-shot pruning across sparsities 0% -> 95%...")
    curves: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    comp_ablation: dict[str, dict[str, float]] = {}

    for m_name in methods:
        for sp in sparsities:
            if sp == 0.0:
                curves[m_name].append({"sparsity": 0.0, "acc": b_acc, "loss": b_loss, "time_ms": 0.0})
                continue
            tp = time.perf_counter()
            pm, info = prune_model(base, m_name, sp, x_cal, y_cal, compensate=True, damping=5e-2, stats_cache=stats)
            dt = (time.perf_counter() - tp) * 1000.0
            lo, ac = _eval(pm, x_te, y_te)
            curves[m_name].append({"sparsity": info["actual_sparsity"], "acc": ac, "loss": lo, "time_ms": dt})
        s90 = curves[m_name][-2]
        s95 = curves[m_name][-1]
        print(f"  {m_name:15s}: @90% acc={s90['acc']:.3f} (loss {s90['loss']:.3f}) | @95% acc={s95['acc']:.3f} ({s90['time_ms']:.0f} ms)")

    # Honest compensation ablation at 90% sparsity (saliency only vs saliency + OBS weight update!)
    for m_name in ("obc_obs", "kfac_obs", "woodfisher_obs"):
        p_no, _ = prune_model(base, m_name, 0.90, x_cal, y_cal, compensate=False, damping=5e-2, stats_cache=stats)
        p_yes, _ = prune_model(base, m_name, 0.90, x_cal, y_cal, compensate=True, damping=5e-2, stats_cache=stats)
        l_no, a_no = _eval(p_no, x_te, y_te)
        l_yes, a_yes = _eval(p_yes, x_te, y_te)
        comp_ablation[m_name] = {"acc_no_comp": a_no, "loss_no_comp": l_no, "acc_with_comp": a_yes, "loss_with_comp": l_yes}
        print(f"  ablation @90% {m_name:14s}: no_comp={a_no:.3f} -> with_comp={a_yes:.3f} (+{(a_yes-a_no)*100:.1f} pts)")

    # Compare Hessian sharpness drift @ 80% sparsity: Magnitude vs K-FAC OBS
    pm_mag, _ = prune_model(base, "magnitude", 0.80, x_cal, y_cal, compensate=True, stats_cache=stats)
    pm_kfac, _ = prune_model(base, "kfac_obs", 0.80, x_cal, y_cal, compensate=True, damping=5e-2, stats_cache=stats)
    esd_mag = lanczos_slq(pm_mag, x_cal[:256], y_cal[:256], n_iter=30, n_probes=4, seed=seed)
    esd_kfac = lanczos_slq(pm_kfac, x_cal[:256], y_cal[:256], n_iter=30, n_probes=4, seed=seed)

    print("[kfac-obs] 4/4 testing correlation sweep (rho=0.0 vs 0.93 -> why diagonal Fisher breaks)...")
    corr_audit = []
    for rho in (0.0, 0.6, 0.85, 0.93):
        xc_tr, yc_tr, xc_te, yc_te = make_correlated_dataset(n_train=5000, n_test=1200, in_dim=64, correlation=rho, seed=seed + 10)
        mc = _train(xc_tr, yc_tr, epochs=60, seed=seed + 10)
        _, ac_base = _eval(mc, xc_te, yc_te)
        sc = collect_linear_layer_stats(mc, xc_tr[:512], yc_tr[:512], damping=5e-3)
        row = {"rho": rho, "dense_acc": ac_base}
        for mn in ("magnitude", "diag_obs", "kfac_obs", "obc_obs"):
            pm_c, _ = prune_model(mc, mn, 0.90, xc_tr[:512], yc_tr[:512], compensate=True, damping=5e-2, stats_cache=sc)
            _, ac_c = _eval(pm_c, xc_te, yc_te)
            row[f"{mn}_acc"] = ac_c
        corr_audit.append(row)
        print(f"  rho={rho:.2f}: dense={ac_base:.3f} | mag={row['magnitude_acc']:.3f} | diag={row['diag_obs_acc']:.3f} | kfac={row['kfac_obs_acc']:.3f} | obc={row['obc_obs_acc']:.3f}")

    report = {
        "meta": {"seed": seed, "elapsed_seconds": time.perf_counter() - t0, "dense_acc": b_acc, "dense_loss": b_loss, "n_params": esd_dense["n_params"]},
        "curves": curves,
        "comp_ablation_90": comp_ablation,
        "hessian_esd": {"dense": esd_dense, "magnitude_80": esd_mag, "kfac_obs_80": esd_kfac},
        "correlation_audit_90": corr_audit,
    }
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[kfac-obs] saved benchmark -> {out_p} ({report['meta']['elapsed_seconds']:.1f}s)")
    return report
