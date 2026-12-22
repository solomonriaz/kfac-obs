# kfac-obs

**Shrinks a neural network by removing most of its weights and adjusting the rest to make up for it.**

With 80% of the weights gone and no retraining, the best method here keeps 93.5% accuracy, against 98.6% for the full network. Removing the smallest weights, the common approach, keeps 82.6%. The difference comes from using curvature, which shows how the remaining weights should change.

Everything is written from scratch in PyTorch: K-FAC, WoodFisher, Optimal Brain Surgeon, and the simpler methods they are compared with.

![CI](https://github.com/solomonriaz/kfac-obs/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)

---

## Key Findings

1. **Second-order pruning crushes first-order and magnitude baselines with zero fine-tuning.** On a converged `98.6%` dense network (`16,522` params, AR(1) feature correlation $\rho = 0.88$):
   - **`@80%` sparsity:** `K-FAC OBS = 93.5%` and `OBC = 92.3%`, vs. `Magnitude = 82.6%`, `Wanda = 82.1%`, `Diag Fisher = 56.6%`, and `Taylor-1 = 48.9%`.
   - **`@90%` sparsity:** **`OBC = 64.9%`** and **`K-FAC OBS = 61.8%`**, vs. `Wanda = 46.1%`, `Magnitude = 40.8%`, `Diag Fisher = 31.7%`, and `Taylor-1 = 29.7%`.
2. **Exact constrained OBS weight compensation is worth `+20` to `+28` percentage points.** Isolating saliency masks from surviving-weight surgery at `90%` sparsity:
   - `obc_obs`: `36.8% → 64.9%` (**`+28.2 pp`**)
   - `kfac_obs`: `41.8% → 61.8%` (**`+20.0 pp`**)
   - `woodfisher_obs`: `39.9% → 32.9%` (**`-7.0 pp`** — honest failure analysis: rank-128 block empirical Fisher inversions become noisy at 90% sparsity compared to exact full-rank input-Hessian / Kronecker factors!)
3. **Why diagonal Fisher breaks under correlated features.** Sweeping AR(1) correlation $\rho = 0.00 \to 0.93$ at `90%` sparsity (`dense ≈ 98.3%`), at $\rho = 0.93$ `K-FAC OBS` reaches **`63.9%`**—nearly **2× Diagonal Fisher (`32.3%`)** and **`+15.1 pp`** above Magnitude (`48.8%`).
4. **Curvature sharpness audit (Lanczos SLQ).** The dense solution sits in an ultra-flat basin (`λ_max = 0.08`, `Tr(H) = 0.4`). At `80%` sparsity, `Magnitude` explodes bulk Hessian trace to **`139.9`**, while **`K-FAC OBS` keeps trace `2.3×` lower (`61.4`)** despite a single sharp outlier mode (`λ_max = 12.4` vs. `6.7`).

---

## Visual Results

### One-Shot Pruning Pareto & Isolating OBS Weight Compensation
<p align="center">
  <img src="assets/sparsity_and_compensation.png" alt="One-shot pruning curves 0-95% and OBS weight compensation ablation" width="100%">
</p>

### Lanczos SLQ Hessian Eigenspectrum & Feature-Correlation Stress Test
<p align="center">
  <img src="assets/hessian_and_correlation.png" alt="Hessian spectral density and AR(1) correlation sweep at 90% sparsity" width="100%">
</p>

---

## Exact Mathematical Verification ([`tests/test_kfac_obs.py`](tests/test_kfac_obs.py))

- **Pearlmutter HVP** matches full dense Hessian multiplication `H @ v` to `1e-4`.
- **Lanczos SLQ** (full reorthogonalization) matches exact dense `λ_max` to `< 1e-2` and `Tr(H)` within sampling tolerance.
- **WoodFisher dual Woodbury & iterative Sherman–Morrison recursion** match dense `(λI + (1/m) G^T G)^-1` to **`1e-8`**.
- **Constrained group-OBS row solve** $\Delta w = -H^{-1}_{:, S}(H^{-1}_{S, S})^{-1} w_S$ strictly minimizes the local quadratic loss $\frac{1}{2}\Delta w^\top H \Delta w$ subject to $w_S + \Delta w_S = 0$.

---

## Verified Benchmark Summary ([`results/benchmark.json`](results/benchmark.json))

| Method | `@80%` Acc ↑ | `@90%` Acc ↑ | `@90%` Loss ↓ | `@95%` Acc ↑ | Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `magnitude` | 82.6% | 40.8% | 1.829 | **26.3%** | <1 |
| `taylor_1` | 48.9% | 29.7% | 2.114 | 25.5% | <1 |
| `wanda` | 82.1% | 46.1% | 1.792 | 18.5% | 1 |
| `diag_obs` (OBD) | 56.6% | 31.7% | 2.101 | 25.3% | <1 |
| `woodfisher_obs` (block) | 79.2% | 32.9% | 1.961 | 7.9% | 56 |
| `obc_obs` (input-H OBS) | 92.3% | **64.9%** | **1.443** | 21.5% | 17 |
| **`kfac_obs`** | **93.5%** | 61.8% | 1.524 | 21.2% | 18 |

## Limitations

- **Extreme sparsity (`95%`) breaks local quadratic approximations.** Without iterative progressive pruning or recovery fine-tuning, a single quadratic step loses accuracy rapidly past `90%` (`magnitude = 26.3%` edges `obc_obs = 21.5%`).
- **Low-rank `WoodFisher` sensitivity.** Using `128` per-sample gradients in `4`-row blocks leaves off-diagonal empirical Fisher noisy at `90%` sparsity; larger calibration sets or Kronecker factorization (`K-FAC`) avoid that instability.
- **Scale.** Exact `dense_hessian` verification targets small MLPs; `K-FAC` and `OBC` scale cleanly to larger Transformer/Linear layers (as in SparseGPT / GPTQ).

## Quickstart

```bash
git clone https://github.com/solomonriaz/kfac-obs.git
cd kfac-obs
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

pytest -v
ruff check src tests
kfac-obs benchmark --out-json results/benchmark.json
kfac-obs plot --report-json results/benchmark.json --assets-dir assets
```

## References

- B. Hassibi and D. G. Stork, *"Second order derivatives for network pruning: Optimal Brain Surgeon"*, NeurIPS 1993.
- J. Martens and R. Grosse, *"Optimizing Neural Networks with Kronecker-factored Approximate Curvature"*, ICML 2015.
- S. P. Singh and D. Alistarh, *"WoodFisher: Efficient Second-Order Approximation for Neural Network Compression"*, NeurIPS 2020.
- E. Frantar and D. Alistarh, *"Optimal Brain Compression"*, NeurIPS 2022.
- B. Ghorbani, S. Krishnan, and Y. Xiao, *"An Investigation into Neural Net Optimization via Hessian Eigenvalue Density"*, ICML 2019.
- M. Sun et al., *"A Simple and Effective Pruning Approach for Large Language Models (Wanda)"*, ICLR 2024.

## License

MIT — see [LICENSE](LICENSE).
