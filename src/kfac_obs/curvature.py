"""Exact Hessian-vector products, Lanczos SLQ spectral density, WoodFisher, and K-FAC factors."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _flatten_grads(grads: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat([g.reshape(-1) for g in grads])


def _unflatten_like(vec: torch.Tensor, params: list[torch.Tensor]) -> list[torch.Tensor]:
    out = []
    off = 0
    for p in params:
        n = p.numel()
        out.append(vec[off : off + n].view_as(p))
        off += n
    return out


def pearlmutter_hvp(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    vec: torch.Tensor,
    params: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    """Exact Hessian-vector product Hv via Pearlmutter's double-autograd trick."""
    plist = params if params is not None else [p for p in model.parameters() if p.requires_grad]
    model.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x), y)
    grads = list(torch.autograd.grad(loss, plist, create_graph=True))
    flat_g = _flatten_grads(grads)
    dot = torch.dot(flat_g, vec)
    hv = list(torch.autograd.grad(dot, plist, retain_graph=False))
    return _flatten_grads([h.detach() for h in hv])


def dense_hessian(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    """Exact dense Hessian matrix (small models only, used for unit-test verification)."""
    params = [p for p in model.parameters() if p.requires_grad]
    n_p = sum(p.numel() for p in params)
    H = torch.zeros((n_p, n_p), dtype=torch.float64)
    for i in range(n_p):
        e = torch.zeros(n_p, dtype=torch.float32)
        e[i] = 1.0
        H[:, i] = pearlmutter_hvp(model, x, y, e, params=params).double()
    return 0.5 * (H + H.T)


def lanczos_slq(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    n_iter: int = 35,
    n_probes: int = 6,
    seed: int = 0,
) -> dict[str, object]:
    """Stochastic Lanczos Quadrature (full reorthogonalization) for Hessian spectral density.

    Returns estimated eigenvalues/weights across probes, top eigenvalue lambda_max, and trace.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    n_p = sum(p.numel() for p in params)
    m = min(n_iter, n_p)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    all_eigs: list[float] = []
    all_wts: list[float] = []
    top_eigs: list[float] = []
    traces: list[float] = []

    for _ in range(n_probes):
        v0 = (torch.randint(0, 2, (n_p,), generator=gen).float() * 2.0 - 1.0)
        v0 = v0 / v0.norm()
        Q = [v0]
        alphas = np.zeros(m, dtype=np.float64)
        betas = np.zeros(max(m - 1, 1), dtype=np.float64)
        w_prev = None
        actual_m = m

        for j in range(m):
            w = pearlmutter_hvp(model, x, y, Q[j], params=params).double()
            if j > 0 and w_prev is not None:
                w = w - betas[j - 1] * Q[j - 1].double()
            a = float(torch.dot(Q[j].double(), w).item())
            alphas[j] = a
            w = w - a * Q[j].double()
            # Full reorthogonalization prevents ghost eigenvalues from finite-precision drift.
            for qk in Q:
                w = w - torch.dot(qk.double(), w) * qk.double()
            w_prev = w
            if j < m - 1:
                b = float(w.norm().item())
                if b < 1e-8:
                    actual_m = j + 1
                    break
                betas[j] = b
                Q.append((w / b).float())

        T = np.diag(alphas[:actual_m])
        if actual_m > 1:
            off = betas[: actual_m - 1]
            T += np.diag(off, 1) + np.diag(off, -1)
        evals, evecs = np.linalg.eigh(T)
        wts = (evecs[0, :] ** 2) / n_probes
        all_eigs.extend(evals.tolist())
        all_wts.extend(wts.tolist())
        top_eigs.append(float(evals.max()))
        traces.append(float(n_p * np.sum((evecs[0, :] ** 2) * evals)))

    return {
        "evals": all_eigs,
        "weights": all_wts,
        "lambda_max": float(max(top_eigs)),
        "trace_est": float(np.mean(traces)),
        "n_params": int(n_p),
    }


def woodfisher_inverse(
    grads: torch.Tensor,
    damping: float = 1e-3,
) -> torch.Tensor:
    """Exact Sherman-Morrison Woodbury inverse Empirical Fisher: (damping*I + (1/m) G^T G)^{-1}.

    Args:
        grads: (m, d) per-sample gradients for a parameter block.
        damping: isotropic Tikhonov damping lambda > 0.

    Uses the rank-m Woodbury dual identity when m < d for O(m^2 d + m^3) exact inversion!
    """
    m, d = grads.shape
    g = grads.double()
    if m < d:
        # (lam I + (1/m) G^T G)^{-1} = (1/lam) [I - G^T (m*lam*I_m + G G^T)^{-1} G]
        gram = (g @ g.T) + (m * damping) * torch.eye(m, dtype=torch.float64)
        sol = torch.linalg.solve(gram, g)  # (m, d)
        return (torch.eye(d, dtype=torch.float64) - g.T @ sol) / damping
    # Direct exact solve when m >= d
    fisher = (g.T @ g) / m + damping * torch.eye(d, dtype=torch.float64)
    return torch.linalg.inv(fisher)


def woodfisher_sherman_morrison(
    grads: torch.Tensor,
    damping: float = 1e-3,
) -> torch.Tensor:
    """Iterative rank-1 Sherman-Morrison WoodFisher recursion (Singh & Alistarh 2020).

    Useful directly in unit tests to verify equivalence against exact Woodbury/dense inverse.
    """
    m, d = grads.shape
    inv_f = torch.eye(d, dtype=torch.float64) / damping
    scale = 1.0 / math.sqrt(m)
    for i in range(m):
        u = grads[i].double() * scale
        v = inv_f @ u
        denom = 1.0 + float(torch.dot(u, v).item())
        inv_f = inv_f - torch.outer(v, v) / denom
    return inv_f


def collect_linear_layer_stats(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    damping: float = 1e-3,
) -> dict[str, dict[str, torch.Tensor]]:
    """Collect exact per-layer input stats, K-FAC Kronecker factors (A, G), and per-sample grads."""
    linear_layers = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    acts_in: dict[str, torch.Tensor] = {}
    grads_out: dict[str, torch.Tensor] = {}
    handles = []

    for name, mod in linear_layers:
        def _fwd_hook(_m, inp, _out, name=name):
            acts_in[name] = inp[0].detach()

        def _bwd_hook(_m, _gi, go, name=name):
            grads_out[name] = go[0].detach()

        handles.append(mod.register_forward_hook(_fwd_hook))
        handles.append(mod.register_full_backward_hook(_bwd_hook))

    model.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x), y, reduction="sum")
    loss.backward()
    for h in handles:
        h.remove()

    n = x.shape[0]
    stats: dict[str, dict[str, torch.Tensor]] = {}
    for name, mod in linear_layers:
        a = acts_in[name].double()  # (N, d_in)
        g_o = grads_out[name].double()  # (N, d_out), already per-sample because reduction='sum'!
        d_in = a.shape[1]
        d_out = g_o.shape[1]
        # Empirical covariances (Martens & Grosse 2015)
        A = (a.T @ a) / n
        G = (g_o.T @ g_o) / n
        # Trace-balanced pi damping factor: pi = sqrt((tr(A)/d_in) / (tr(G)/d_out))
        tr_a = max(float(torch.trace(A).item()) / max(d_in, 1), 1e-8)
        tr_g = max(float(torch.trace(G).item()) / max(d_out, 1), 1e-8)
        pi = math.sqrt(tr_a / tr_g)
        sd = math.sqrt(damping)
        A_d = A + (pi * sd) * torch.eye(d_in, dtype=torch.float64)
        G_d = G + (sd / pi) * torch.eye(d_out, dtype=torch.float64)
        A_inv = torch.linalg.inv(A_d)
        G_inv = torch.linalg.inv(G_d)

        # Diagonal empirical Fisher for W: E[(g_o^2)^T (a^2)] / N  -> (d_out, d_in)
        diag_f = ((g_o * g_o).T @ (a * a)) / n
        # Input activation norm squared for Wanda: ||X_j||_2
        act_norm = torch.sqrt((a * a).sum(dim=0).clamp_min(1e-12))

        stats[name] = {
            "A": A,
            "G": G,
            "A_inv": A_inv,
            "G_inv": G_inv,
            "diag_fisher": diag_f,
            "act_norm": act_norm,
            "mean_grad": mod.weight.grad.detach().double() / n,
            "a_samples": a,
            "g_samples": g_o,
            "weight_shape": torch.tensor(list(mod.weight.shape)),
        }
    return stats
