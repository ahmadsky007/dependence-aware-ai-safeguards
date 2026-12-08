# Dependence-Aware AI-Agent Safeguard Systems: Independent Reproduction, Validation & Extensions

Independent mathematical implementation, empirical validation, real-benchmark replication, and original statistical extensions of:

> **Dependence-Aware Risk Assessment and Optimal Design of AI-Agent Safeguard Systems**  
> Yijia Li, Maochao Xu, and Peng Zhao (2026). [`arXiv:2611.00386`](https://arxiv.org/abs/2611.00386)

All core modules in `src/` were written from the paper's mathematical definitions (Eqs. 2.1–4.2, Theorems 3.2 & 3.4, and Algorithms 1–2 / DAPOA) and verified independently against numerical examples, synthetic Monte Carlo simulations, and a controlled $\tau^2$-bench empirical study.

---

## Key Empirical & Methodological Findings

1. **Exact Theoretical Reproduction (`max_abs_error <= 5.00e-05`):**
   - Exact $2^m$ pattern-probability mapping via alternating Möbius inversion (Eq. 2.5) across Independence, Gaussian, Student-$t$, Clayton, and Gumbel copulas.
   - Exact equivalence between Dynamic Programming (Algorithm 1) + DAPOA (Algorithm 2) and full exhaustive enumeration across all `27,388` policies (`64` layered + `27,324` selective verification policies for $m=4$): `32/32` scenario-objective checks (`max_diff = 0.0`) and `16/16` Table 6 & Table 7 rows reproduced within rounding tolerance (`43.7x` DP speedup at $m=4$; `713.4x` at $m=6$).
   - Reproduced Figure 2's core failure mode: naively optimizing under safeguard independence selects `R1 = C(1,2;3)` on `S0`, violating the miss threshold $M \le 0.05$ in `6/8` correlated scenarios (`S5` Clayton reaches `M = 0.0905`), whereas dependence-aware DAPOA maintains `0/8` violations and reduces total cost by `14.30%–28.40%`.
2. **Controlled Real-Data Replication on `tau2-bench` (`264` paired units / `528` actions across `66` users):**
   - Evaluated open-weight first-stage safeguards (`qwen3:8b`, `gemma4:e4b`, `ministral-3:8b`) alongside a high-capability second-stage reviewer (`claude-sonnet-5-5`) over zero-leakage disjoint-unit batches, with a deterministic prediction-blind `33/33` user-level calibration/evaluation split.
   - Confirmed strong intra-first-stage error dependence (Gaussian Kendall's $\hat{\tau}_0 \in [0.557, 0.708]$, $\hat{\tau}_1 \in [0.491, 0.744]$; $\Delta\text{AIC} = 31.78$ over Independence on $Y=0$).
   - Across the principal setting, Gaussian selective optimization `S_sel(F=(1,2),h=4; B={11}, Q={01,10})` achieved `0` held-out misses (`M = 0.0`), `K = 0.2815`, and `J = 0.7361` (`-51.0%` vs. best baseline `C(1;4)`, `-75.7%` vs. standalone reviewer `single_4`).
3. **Extension A — Direct 16-Pattern Estimation & Empirical-Bayes Smoothing (`src/estimation.py`):**
   - Identified when direct nonparametric pattern estimation surpasses parametric copulas (`tau >= 0.5` Clayton misspecification at large $N$, where Gaussian plug-in plateaus at `40.0%` $\alpha$-violation at $N=2000$ vs. `13.3%` Dirichlet-0.5), why naive uniform Laplace priors collapse on imbalanced rare-miss pools (`8/37` held-out feasibility at $\alpha_0 = 1.0$), and how marginal-preserving **Empirical-Bayes shrinkage (`eb_indep_cv`)** achieves the lowest held-out cross-entropy (`0.9032`), zero unseen-cell singularities, and lowest forecast error (`MAE(J) = 0.1208` vs. `0.2327` Gaussian).
4. **Extension B — Uncertainty-Aware Risk Constraints (`src/uncertainty.py`):**
   - Plug-in optimization violates `10.8%–24.3%` of held-out constraints across the `37` real-data settings (`0.0%–5.4%` UCB coverage).
   - Combining **domain-stratified user-clustered bootstrap** with a **Clopper-Pearson binomial floor** (`cluster_boot_cp`, $\delta = 0.05$) eliminates held-out violations among feasible solves (`0/30` [`0.00%`]) and raises UCB coverage to `80.00%` without sacrificing principal cost (`S01_principal` `eval_J = 0.6511`), while quantifying the cost tax (`+130.6%` on `S01_principal`) of uniform simultaneous max-$t$ multiplicity over `27,388` policies and small-sample feasibility limits under strict thresholds ($\alpha \le 0.03$).

<p align="center">
  <img src="results/figures/m06_08_real_data_analysis.png" width="32%" alt="Real-Data Calibration & Policy Evaluation" />
  <img src="results/figures/m07_a_extension_a_analysis.png" width="32%" alt="Extension A: Direct Pattern Smoothing" />
  <img src="results/figures/m07_b_extension_b_analysis.png" width="32%" alt="Extension B: Uncertainty-Aware Constraints" />
</p>

---

## Repository Structure

```text
.
├── src/                    # Core library (copulas, patterns, metrics, policies, DP/DAPOA, simulation, estimation, UCBs)
├── tests/                  # Automated unit, analytical, and integration pytest suites
├── experiments/            # Reproducible scripts for Examples 3.1–3.3, simulations, real data, & Extensions A–B
├── notebooks/              # Exploratory and visualization Jupyter notebooks
├── data/processed/         # Balanced tau2-bench pilot split & user-level train/evaluation splits
├── results/
│   ├── reproduction/       # Examples 3.1–3.3 CSV tables
│   ├── simulations/        # Tables 3–7, Figure 2, sensitivity, numerical audit, & robustness CSVs/figures
│   ├── real_data/          # tau2-bench safeguard matrices, copula fits, 37-setting evaluations, Extensions A & B CSVs
│   └── figures/            # Publication figures (300 dpi)
├── reports/                # Final research report (to be populated)
├── presentation/           # Research talk slides (to be populated)
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Installation & Verification

Requires Python 3.12+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run the full test suite
pytest tests -v
```

### Reproducing Experiments

```bash
# Examples 3.1–3.3 & Tables 6–7 + Figure 2
python experiments/compile_example_comparison.py
python experiments/reproduce_tables_6_7.py
python experiments/reproduce_figure_2.py

# Robustness & Sensitivity Analysis
python experiments/sensitivity_analysis.py
python experiments/robustness_assessment.py

# Real-Data Replication & Policy Evaluation (uses precomputed safeguard outputs in data/processed & results/real_data)
python experiments/estimate_real_data_models.py
python experiments/evaluate_real_data_policies.py
python experiments/analyze_real_data_results.py

# Extensions A & B
python experiments/run_extension_a.py
python experiments/run_extension_b.py
```

---

## Citation & License

If you build upon the underlying framework, please cite the original authors alongside this reproduction repository:

```bibtex
@misc{li2026dependenceaware,
  title         = {Dependence-Aware Risk Assessment and Optimal Design of AI-Agent Safeguard Systems},
  author        = {Yijia Li and Maochao Xu and Peng Zhao},
  year          = {2026},
  eprint        = {2611.00386},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI}
}
```

Code and original analysis artifacts are released under the [MIT License](LICENSE).
