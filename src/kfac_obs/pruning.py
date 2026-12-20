"""One-shot pruning & second-order Optimal Brain Surgeon weight compensation algorithms.

Compares:
  - magnitude:      |w_ij|
  - taylor_1:       |w_ij * grad_ij|
  - wanda:          |w_ij| * ||X_j||_2  (Sun et al. 2023)
  - diag_obs:       0.5 * F_ii * w_ij^2  (diagonal Fisher / OBD, no off-diag update)
  - obc_obs:        Exact row-wise input-Hessian Optimal Brain Compression (Frantar & Alistarh 2022)
  - woodfisher_obs: Block-wise Sherman-Morrison Woodbury Empirical Fisher + group-OBS update
  - kfac_obs:       Kronecker-Factored Approximate Curvature (A^-1 kron G^-1) saliency + input-H compensation
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from kfac_obs.curvature import collect_linear_layer_stats, woodfisher_inverse


def _mask_from_scores(scores: torch.Tensor, sparsity: float) -> torch.Tensor:
    """Return bool mask (True = KEEP) pruning the bottom `sparsity` fraction."""
    if sparsity <= 0.0:
        return torch.ones_like(scores, dtype=torch.bool)
    flat = scores.ravel()
    k_prune = int(round(sparsity * flat.numel()))
    if k_prune <= 0:
        return torch.ones_like(scores, dtype=torch.bool)
    if k_prune >= flat.numel():
        return torch.zeros_like(scores, dtype=torch.bool)
    thresh = torch.kthvalue(flat, k_prune).values
    keep = scores > thresh
    # Resolve exact ties deterministically if needed.
    n_keep_tgt = flat.numel() - k_prune
    if int(keep.sum().item()) < n_keep_tgt:
        tied = torch.nonzero((scores == thresh).ravel(), as_tuple=False).squeeze(-1)
        need = n_keep_tgt - int(keep.sum().item())
        flat_k = keep.ravel()
        flat_k[tied[:need]] = True
        keep = flat_k.view_as(scores)
    return keep


def _exact_group_obs_row_update(
    w_row: torch.Tensor,
    keep_row: torch.Tensor,
    h_inv: torch.Tensor,
) -> torch.Tensor:
    """Exact constrained Optimal Brain Surgeon update for one output row under H = X^T X / N + lam I.

    Minimizes 0.5 * dw^T H dw  s.t.  w_pruned + dw_pruned = 0:
        dw = -H^{-1}_{:, S} (H^{-1}_{S, S})^{-1} w_S
    """
    pruned = ~keep_row
    if not torch.any(pruned) or not torch.any(keep_row):
        return torch.where(keep_row, w_row, torch.zeros_like(w_row))
    s_idx = torch.nonzero(keep_row.logical_not(), as_tuple=False).squeeze(-1)
    h_ss = h_inv[s_idx][:, s_idx]
    h_ss = 0.5 * (h_ss + h_ss.T) + 1e-10 * torch.eye(s_idx.numel(), dtype=torch.float64)
    try:
        alpha = torch.linalg.solve(h_ss, w_row[s_idx])
    except torch.linalg.LinAlgError:
        alpha = torch.linalg.lstsq(h_ss, w_row[s_idx]).solution
    dw = -(h_inv[:, s_idx] @ alpha)
    w_new = w_row + dw
    w_new[s_idx] = 0.0
    return w_new


@torch.no_grad()
def _obc_layer_solve(
    w: torch.Tensor,
    keep: torch.Tensor,
    a_cov: torch.Tensor,
    damping: float = 1e-2,
) -> torch.Tensor:
    """Apply exact constrained OBS weight compensation per output row using damped input Hessian."""
    d_in = w.shape[1]
    tr = max(float(torch.trace(a_cov).item()) / max(d_in, 1), 1e-8)
    h_mat = a_cov + (damping * tr) * torch.eye(d_in, dtype=torch.float64)
    h_inv = torch.linalg.inv(h_mat)
    w_out = torch.empty_like(w)
    for r in range(w.shape[0]):
        w_out[r] = _exact_group_obs_row_update(w[r], keep[r], h_inv)
    return w_out


@torch.no_grad()
def _block_woodfisher_layer_update(
    w: torch.Tensor,
    keep: torch.Tensor,
    a_samples: torch.Tensor,
    g_samples: torch.Tensor,
    damping: float = 1e-3,
    block_rows: int = 8,
    compensate: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-wise WoodFisher inverse Empirical Fisher across output-row blocks.

    Returns (new_weight, saliency_scores).
    """
    d_out, d_in = w.shape
    n = a_samples.shape[0]
    w_new = w.clone()
    saliency = torch.zeros_like(w)

    for r0 in range(0, d_out, block_rows):
        r1 = min(d_out, r0 + block_rows)
        # Per-sample flattened gradients for this row block: (N, (r1-r0)*d_in)
        gb = torch.einsum("ni,nj->nij", g_samples[:, r0:r1], a_samples).reshape(n, -1)
        # Scale damping relative to block mean diagonal empirical Fisher so inverse stays well-conditioned!
        mean_diag = max(float((gb * gb).mean().item()), 1e-10)
        eff_damping = max(damping * mean_diag, 1e-8)
        f_inv = woodfisher_inverse(gb, damping=eff_damping)
        diag_inv = torch.diag(f_inv).clamp_min(1e-12).view(r1 - r0, d_in)
        wb = w[r0:r1]
        saliency[r0:r1] = 0.5 * (wb * wb) / diag_inv
        if compensate and keep is not None:
            kb = keep[r0:r1].reshape(-1)
            wf = wb.reshape(-1)
            w_upd = _exact_group_obs_row_update(wf, kb, f_inv)
            w_new[r0:r1] = w_upd.view(r1 - r0, d_in)
        elif keep is not None:
            w_new[r0:r1] = torch.where(keep[r0:r1], wb, torch.zeros_like(wb))

    return w_new, saliency


def prune_model(
    model: nn.Module,
    method: str,
    sparsity: float,
    x_calib: torch.Tensor,
    y_calib: torch.Tensor,
    compensate: bool = True,
    damping: float = 1e-2,
    stats_cache: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[nn.Module, dict[str, float]]:
    """Return a pruned copy of `model` and metadata dict (global sparsity achieved)."""
    stats = stats_cache if stats_cache is not None else collect_linear_layer_stats(model, x_calib, y_calib, damping=1e-3)
    out = copy.deepcopy(model)
    total_w = 0
    total_zero = 0

    with torch.no_grad():
        for name, mod in out.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            st = stats[name]
            w = mod.weight.detach().double()
            a_cov = st["A"]
            a_inv = st["A_inv"]
            g_inv = st["G_inv"]

            if method == "magnitude":
                scores = w.abs()
                keep = _mask_from_scores(scores, sparsity)
                w_new = torch.where(keep, w, torch.zeros_like(w))
            elif method == "taylor_1":
                scores = (w * st["mean_grad"]).abs()
                keep = _mask_from_scores(scores, sparsity)
                w_new = torch.where(keep, w, torch.zeros_like(w))
            elif method == "wanda":
                scores = w.abs() * st["act_norm"][None, :]
                # Row-wise Wanda pruning (exact formulation of Sun et al. 2023).
                keep = torch.stack([_mask_from_scores(scores[r], sparsity) for r in range(w.shape[0])], dim=0)
                w_new = torch.where(keep, w, torch.zeros_like(w))
            elif method == "diag_obs":
                scores = 0.5 * st["diag_fisher"] * (w * w)
                keep = _mask_from_scores(scores, sparsity)
                w_new = torch.where(keep, w, torch.zeros_like(w))
            elif method == "obc_obs":
                # Exact row-wise input-Hessian OBS (Frantar & Alistarh 2022).
                d_in = w.shape[1]
                tr = max(float(torch.trace(a_cov).item()) / max(d_in, 1), 1e-8)
                h_inv = torch.linalg.inv(a_cov + (damping * tr) * torch.eye(d_in, dtype=torch.float64))
                h_diag = torch.diag(h_inv).clamp_min(1e-12)
                scores = 0.5 * (w * w) / h_diag[None, :]
                keep = _mask_from_scores(scores, sparsity)
                w_new = _obc_layer_solve(w, keep, a_cov, damping=damping) if compensate else torch.where(keep, w, torch.zeros_like(w))
            elif method == "kfac_obs":
                # Kronecker-factored OBS saliency: [F^{-1}]_{ij,ij} = [G^{-1}]_{ii} * [A^{-1}]_{jj}!
                kfac_diag_inv = torch.outer(torch.diag(g_inv), torch.diag(a_inv)).clamp_min(1e-12)
                scores = 0.5 * (w * w) / kfac_diag_inv
                keep = _mask_from_scores(scores, sparsity)
                # Compensation solves per-row optimal update with exact A Hessian (Kronecker G cancels within single row!).
                w_new = _obc_layer_solve(w, keep, a_cov, damping=damping) if compensate else torch.where(keep, w, torch.zeros_like(w))
            elif method == "woodfisher_obs":
                # First compute block-wise WoodFisher saliency using modest blocks for exact off-diag Fisher!
                _, scores = _block_woodfisher_layer_update(
                    w, keep=None, a_samples=st["a_samples"][:128], g_samples=st["g_samples"][:128],
                    damping=damping, block_rows=4, compensate=False,
                )
                keep = _mask_from_scores(scores, sparsity)
                if compensate:
                    w_new, _ = _block_woodfisher_layer_update(
                        w, keep=keep, a_samples=st["a_samples"][:128], g_samples=st["g_samples"][:128],
                        damping=damping, block_rows=4, compensate=True,
                    )
                else:
                    w_new = torch.where(keep, w, torch.zeros_like(w))
            else:
                raise ValueError(f"Unknown pruning method: {method!r}")

            mod.weight.copy_(w_new.float())
            total_w += w.numel()
            total_zero += int((w_new == 0.0).sum().item())

    return out, {"actual_sparsity": total_zero / max(total_w, 1)}
