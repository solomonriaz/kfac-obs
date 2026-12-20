"""Exact mathematical verification tests for Pearlmutter HVP, Lanczos SLQ, WoodFisher, and OBS."""

from __future__ import annotations

import torch
import torch.nn as nn

from kfac_obs.curvature import (
    dense_hessian,
    lanczos_slq,
    pearlmutter_hvp,
    woodfisher_inverse,
    woodfisher_sherman_morrison,
)
from kfac_obs.pruning import _exact_group_obs_row_update


def test_pearlmutter_hvp_matches_dense_hessian() -> None:
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(4, 5), nn.Tanh(), nn.Linear(5, 3))
    x = torch.randn(10, 4)
    y = torch.randint(0, 3, (10,))
    H = dense_hessian(m, x, y)
    v = torch.randn(H.shape[0])
    hv = pearlmutter_hvp(m, x, y, v).double()
    ref = H @ v.double()
    assert torch.allclose(hv, ref, atol=1e-4, rtol=1e-4)


def test_lanczos_slq_matches_exact_lambda_max_and_trace() -> None:
    torch.manual_seed(1)
    m = nn.Sequential(nn.Linear(4, 5), nn.Tanh(), nn.Linear(5, 3))
    x = torch.randn(12, 4)
    y = torch.randint(0, 3, (12,))
    H = dense_hessian(m, x, y)
    exact_eigs = torch.linalg.eigvalsh(H)
    esd = lanczos_slq(m, x, y, n_iter=30, n_probes=48, seed=0)
    assert abs(esd["lambda_max"] - float(exact_eigs.max().item())) < 1e-2
    exact_tr = float(torch.trace(H).item())
    assert abs(esd["trace_est"] - exact_tr) / max(abs(exact_tr), 1.0) < 0.25


def test_woodfisher_matches_sherman_morrison_and_dense() -> None:
    torch.manual_seed(2)
    g = torch.randn(12, 20)
    lam = 0.05
    inv_wb = woodfisher_inverse(g, damping=lam)
    inv_sm = woodfisher_sherman_morrison(g, damping=lam)
    dense = lam * torch.eye(20, dtype=torch.float64) + (g.double().T @ g.double()) / 12.0
    inv_ref = torch.linalg.inv(dense)
    assert torch.allclose(inv_wb, inv_ref, atol=1e-8, rtol=1e-8)
    assert torch.allclose(inv_sm, inv_ref, atol=1e-8, rtol=1e-8)


def test_exact_group_obs_row_update_minimizes_quadratic() -> None:
    torch.manual_seed(3)
    d = 10
    A = torch.randn(16, d, dtype=torch.float64)
    H = (A.T @ A) / 16.0 + 0.1 * torch.eye(d, dtype=torch.float64)
    H_inv = torch.linalg.inv(H)
    w = torch.randn(d, dtype=torch.float64)
    keep = torch.tensor([True, False, True, False, True, True, False, True, True, False])
    w_obs = _exact_group_obs_row_update(w, keep, H_inv)
    # Zeroed entries exact; quadratic loss strictly smaller than zeroing without update!
    assert torch.all(w_obs[~keep] == 0.0)
    w_naive = torch.where(keep, w, torch.zeros_like(w))
    loss_obs = float((w_obs - w) @ H @ (w_obs - w))
    loss_naive = float((w_naive - w) @ H @ (w_naive - w))
    assert loss_obs < loss_naive
