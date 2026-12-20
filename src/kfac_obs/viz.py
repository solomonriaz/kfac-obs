"""Dark-slate publication figures for kfac-obs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BG = "#0d1117"
PANEL = "#161b22"
GRID_C = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
CYAN = "#58a6ff"
TEAL = "#3fb950"
AMBER = "#f0883e"
CORAL = "#f778ba"
PURPLE = "#bc8cff"
GOLD = "#d29922"

M_STYLE = {
    "magnitude": ("Magnitude", MUTED, "s", "--"),
    "taylor_1": ("Taylor-1 (|w*g|)", "#79c0ff", "x", "--"),
    "wanda": ("Wanda (|w|*||X||)", GOLD, "^", "-"),
    "diag_obs": ("Diag Fisher (OBD)", CORAL, "v", "--"),
    "woodfisher_obs": ("WoodFisher (block)", AMBER, "P", "-"),
    "obc_obs": ("OBC (input-H OBS)", CYAN, "o", "-"),
    "kfac_obs": ("K-FAC OBS (ours)", TEAL, "D", "-"),
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": GRID_C,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": TEXT,
            "grid.color": GRID_C,
            "grid.alpha": 0.45,
            "legend.facecolor": PANEL,
            "legend.edgecolor": GRID_C,
            "font.size": 10,
            "savefig.facecolor": BG,
            "savefig.dpi": 160,
        }
    )


def _esd_kde(evals: list[float], weights: list[float], grid: np.ndarray, sigma: float) -> np.ndarray:
    e = np.asarray(evals, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    diff = (grid[:, None] - e[None, :]) / sigma
    dens = np.exp(-0.5 * diff * diff) / (sigma * np.sqrt(2.0 * np.pi))
    return dens @ w


def plot_sparsity_and_compensation(report: dict[str, Any], out_path: str | Path) -> None:
    """2-panel hero: Accuracy vs sparsity (0%->95%) and saliency-only vs OBS weight compensation @90%."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0))

    for m, (lbl, col, mk, ls) in M_STYLE.items():
        rows = report["curves"][m]
        xs = [r["sparsity"] * 100.0 for r in rows]
        ys = [r["acc"] * 100.0 for r in rows]
        axes[0].plot(xs, ys, label=lbl, color=col, marker=mk, ls=ls, lw=2.2, markersize=5.5)
    axes[0].set_title("One-Shot Pruning Accuracy (Correlated Features, rho=0.88)", fontweight="bold")
    axes[0].set_xlabel("Global Weight Sparsity (%)")
    axes[0].set_ylabel("Test Accuracy (%)")
    axes[0].set_ylim(0, 102)
    axes[0].grid(True, alpha=0.35)
    axes[0].legend(fontsize=7.7, loc="lower left")

    # Right: Saliency-only vs OBS weight compensation @90% sparsity
    ab = report["comp_ablation_90"]
    keys = [("woodfisher_obs", "WoodFisher\n(block F)"), ("obc_obs", "OBC\n(input-H)"), ("kfac_obs", "K-FAC OBS\n(A^-1 x G^-1)")]
    x = np.arange(len(keys))
    w = 0.34
    no_c = [ab[k]["acc_no_comp"] * 100.0 for k, _ in keys]
    yes_c = [ab[k]["acc_with_comp"] * 100.0 for k, _ in keys]
    axes[1].bar(x - w / 2, no_c, w, color=AMBER, label="Mask only (no compensation)")
    b2 = axes[1].bar(x + w / 2, yes_c, w, color=TEAL, label="+ Exact OBS weight update")
    for bar, nc, yc in zip(b2, no_c, yes_c, strict=True):
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 1.5, f"{yc - nc:+.1f} pp", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=TEAL if yc >= nc else CORAL)
    axes[1].axhline(report["meta"]["dense_acc"] * 100.0, color=CYAN, ls="--", lw=1.4, label=f"Dense ({report['meta']['dense_acc']*100:.1f}%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl for _, lbl in keys], fontsize=9.2)
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Test Accuracy @ 90% Sparsity (%)")
    axes[1].set_title("Isolating Second-Order Weight Compensation (@90%)", fontweight="bold")
    axes[1].legend(fontsize=8.0, loc="lower right")
    axes[1].grid(True, axis="y", alpha=0.35)

    fig.suptitle("kfac-obs: Exact Second-Order Neural Compression (No Fine-Tuning)", fontsize=13.0, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_hessian_and_correlation(report: dict[str, Any], out_path: str | Path) -> None:
    """2-panel: Lanczos SLQ Hessian eigenspectrum (bulk + spikes) & input-correlation stress test."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9))

    # Left: Log-density Hessian ESD (dense vs Magnitude@80% vs K-FAC OBS@80%)
    esd = report["hessian_esd"]
    max_e = max(esd["dense"]["lambda_max"], esd["magnitude_80"]["lambda_max"], esd["kfac_obs_80"]["lambda_max"])
    min_e = min(min(esd["dense"]["evals"]), -1.0)
    grid = np.linspace(max(min_e, -5.0), max_e * 1.04, 400)
    sigma = max(0.02 * (grid[-1] - grid[0]), 0.12)
    for key, lbl, col, ls in [
        ("dense", f"Dense (lam_max={esd['dense']['lambda_max']:.1f}, Tr={esd['dense']['trace_est']:.0f})", CYAN, "-"),
        ("magnitude_80", f"Magnitude 80% (lam_max={esd['magnitude_80']['lambda_max']:.1f}, Tr={esd['magnitude_80']['trace_est']:.0f})", CORAL, "--"),
        ("kfac_obs_80", f"K-FAC OBS 80% (lam_max={esd['kfac_obs_80']['lambda_max']:.1f}, Tr={esd['kfac_obs_80']['trace_est']:.0f})", TEAL, "-"),
    ]:
        dens = _esd_kde(esd[key]["evals"], esd[key]["weights"], grid, sigma)
        axes[0].semilogy(grid, np.maximum(dens, 1e-6), color=col, ls=ls, lw=2.1, label=lbl)
    axes[0].set_title("Hessian Spectral Density (Lanczos SLQ)", fontweight="bold")
    axes[0].set_xlabel("Eigenvalue lambda")
    axes[0].set_ylabel("Spectral Density (log)")
    axes[0].legend(fontsize=7.6, loc="upper right")
    axes[0].grid(True, alpha=0.35)

    # Right: Feature correlation audit @ 90% sparsity
    ca = report["correlation_audit_90"]
    rhos = [r["rho"] for r in ca]
    axes[1].plot(rhos, [r["dense_acc"] * 100.0 for r in ca], "o:", color=TEXT, lw=1.8, label="Dense")
    axes[1].plot(rhos, [r["magnitude_acc"] * 100.0 for r in ca], "s--", color=MUTED, lw=2.1, label="Magnitude")
    axes[1].plot(rhos, [r["diag_obs_acc"] * 100.0 for r in ca], "v--", color=CORAL, lw=2.1, label="Diag Fisher (OBD)")
    axes[1].plot(rhos, [r["obc_obs_acc"] * 100.0 for r in ca], "o-", color=CYAN, lw=2.2, label="OBC (input-H)")
    axes[1].plot(rhos, [r["kfac_obs_acc"] * 100.0 for r in ca], "D-", color=TEAL, lw=2.3, label="K-FAC OBS (ours)")
    axes[1].set_title("Correlation Stress Test @ 90% Sparsity", fontweight="bold")
    axes[1].set_xlabel("AR(1) Input Feature Correlation rho")
    axes[1].set_ylabel("Test Accuracy (%)")
    axes[1].set_xticks(rhos)
    axes[1].set_ylim(0, 105)
    axes[1].legend(fontsize=8.0, loc="lower left")
    axes[1].grid(True, alpha=0.35)

    fig.suptitle("Curvature Geometry: Sharpness Drift & Why Diagonal Approximations Break Under Correlation", fontsize=12.4, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_all_assets(report_json: str | Path = "results/benchmark.json", assets_dir: str | Path = "assets") -> None:
    out = Path(assets_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads(Path(report_json).read_text())
    plot_sparsity_and_compensation(report, out / "sparsity_and_compensation.png")
    plot_hessian_and_correlation(report, out / "hessian_and_correlation.png")
    print(f"[viz] saved all kfac-obs assets -> {out}")
