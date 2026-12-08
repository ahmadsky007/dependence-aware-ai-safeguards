"""Extension B — Uncertainty-Aware Risk Constraints via User-Clustered Bootstrap & UCBs.

Addresses RQ5 (competing hypotheses H5a reliability gain vs. H5b conservatism and
27,388-policy post-selection multiplicity) across three suites:
  1. Synthetic Coverage, Violation & Reliability-Cost Pareto (S1 Gaussian & S5 Clayton).
  2. Real tau2-Bench Canonical 37-Setting Evaluation -> results/real_data/extension_B_results.csv.
  3. 20 Repeated Stratified 33/33 User-Level Splits across Principal & Strict Risk Regimes.

Generates 4-panel figure: results/figures/m07_b_extension_b_analysis.png.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from scipy.special import ndtr, ndtri
from scipy.stats import multivariate_normal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.evaluate_real_data_policies import build_operating_settings, is_feasible_eval, setting_costs
from experiments.split_real_data import stratified_user_split
from src.copulas import GaussianCopula, IndependenceCopula
from src.estimation import (
    counts_from_binary_matrix,
    empirical_pattern_pmf,
    independence_prior_pmf,
    shrinkage_pattern_pmf,
)
from src.patterns import copula_to_pattern_pmf, generate_patterns, validate_pattern_pmf
from src.simulation import build_table_4_scenarios, compute_scenario_pmfs, paper_operating_point, table_3_pool
from src.uncertainty import (
    PolicyDecisionCache,
    UCBOptimizationResult,
    multinomial_bootstrap_pmfs,
    optimize_from_precomputed_risks,
    optimize_split_certify,
    precompute_bootstrap_risks,
    precompute_plugin_risks,
    user_clustered_bootstrap_pmfs,
)

REAL_DIR = PROJECT_ROOT / "results" / "real_data"
FIG_DIR = PROJECT_ROOT / "results" / "figures"

CAL_SPLIT_CSV = PROJECT_ROOT / "data" / "processed" / "tau2_calibration_split.csv"
EVAL_SPLIT_CSV = PROJECT_ROOT / "data" / "processed" / "tau2_evaluation_split.csv"
FULL_MATRIX_CSV = REAL_DIR / "m06_04_all_safeguards_matrix.csv"
M06_06_JSON = REAL_DIR / "m06_06_fitted_models.json"

SYNTH_OUT = REAL_DIR / "m07_b_synthetic_ucb.csv"
EXT_B_OUT = REAL_DIR / "extension_B_results.csv"
CANON_DETAIL_OUT = REAL_DIR / "m07_b_canonical_37settings.csv"
SPLITS20_OUT = REAL_DIR / "m07_b_real_20splits.csv"
FIG_OUT = FIG_DIR / "m07_b_extension_b_analysis.png"


_GH_NODES, _GH_RAW_W = np.polynomial.hermite.hermgauss(60)
_GH_Z = np.sqrt(2.0) * _GH_NODES  # (60,)
_GH_W = _GH_RAW_W / np.sqrt(np.pi)  # (60,)
_PATS_4D = np.array(generate_patterns(4), dtype=float)  # (16, 4)


def equicorr_gaussian_pmf_gh(p_block: np.ndarray, rho: float) -> np.ndarray:
    """Exact 60-node Gauss-Hermite PMF for equicorrelated Gaussian copula with rho in [0, 1)."""
    rho_c = float(np.clip(rho, 0.0, 0.985))
    z_thresh = ndtri(np.clip(1.0 - p_block, 1e-12, 1.0 - 1e-12))  # (4,)
    denom = np.sqrt(max(1.0 - rho_c, 1e-6))
    # Conditional allow prob a_j(w) = Phi((z_j - sqrt(rho)*w) / sqrt(1 - rho)), shape (60, 4)
    a_cond = ndtr((z_thresh[None, :] - np.sqrt(rho_c) * _GH_Z[:, None]) / denom)
    # Factorized pattern likelihood over all 16 patterns: shape (60, 16)
    p_allow = a_cond[:, None, :]  # (60, 1, 4)
    d_pat = _PATS_4D[None, :, :]  # (1, 16, 4)
    cell_cond = np.where(d_pat < 0.5, p_allow, 1.0 - p_allow)
    q_flat = np.einsum("g,gp->p", _GH_W, np.prod(cell_cond, axis=2))
    q_flat = np.clip(q_flat, 0.0, 1.0)
    q_flat /= float(q_flat.sum())
    return validate_pattern_pmf(q_flat.reshape((2, 2, 2, 2)))


def fit_equicorr_gaussian_gh(counts: np.ndarray) -> np.ndarray:
    """Instant (<1ms) exact 1-factor Gauss-Hermite MLE for equicorrelated Gaussian copula."""
    n_tot = float(counts.sum())
    p_marg = np.array([float(counts.sum(axis=tuple(k for k in range(4) if k != j))[1]) / n_tot for j in range(4)])

    def nll(rho: float) -> float:
        q = equicorr_gaussian_pmf_gh(p_marg, rho)
        mask = counts > 0
        return -float(np.sum(counts[mask] * np.log(np.maximum(q[mask], 1e-15))))

    res = minimize_scalar(nll, bounds=(0.0, 0.985), method="bounded", options={"xatol": 1e-3})
    return equicorr_gaussian_pmf_gh(p_marg, float(res.x))


def fit_tetrachoric_gaussian_fast(counts: np.ndarray, maxpts: int = 20_000, abseps: float = 1e-6) -> np.ndarray:
    """Fast well-conditioned 6-param Gaussian copula via 2x2 tetrachoric inversion."""
    m = counts.ndim
    n_tot = float(counts.sum())
    p_block = np.array(
        [float(counts.sum(axis=tuple(k for k in range(m) if k != j))[1]) / n_tot for j in range(m)],
        dtype=float,
    )
    corr = np.eye(m, dtype=float)
    z0 = ndtri(np.clip(1.0 - p_block, 1e-6, 1.0 - 1e-6))

    for i in range(m):
        for j in range(i + 1, m):
            if p_block[i] in (0.0, 1.0) or p_block[j] in (0.0, 1.0):
                corr[i, j] = corr[j, i] = 0.0
                continue
            sum_axes = tuple(k for k in range(m) if k not in (i, j))
            sub = counts.sum(axis=sum_axes) if sum_axes else counts
            p00 = float(sub[0, 0]) / n_tot
            target = float(np.clip(p00, max(0.0, 1.0 - p_block[i] - p_block[j]) + 1e-6, min(1.0 - p_block[i], 1.0 - p_block[j]) - 1e-6))
            zi, zj = float(z0[i]), float(z0[j])
            try:
                r_hat = float(
                    brentq(
                        lambda r: float(multivariate_normal.cdf([zi, zj], mean=[0.0, 0.0], cov=np.array([[1.0, r], [r, 1.0]]))) - target,
                        -0.90,
                        0.90,
                        xtol=2e-3,
                    )
                )
            except ValueError:
                r_hat = 0.0
            corr[i, j] = corr[j, i] = r_hat

    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals = np.maximum(eigvals, 0.08)
    pd_mat = (eigvecs * eigvals) @ eigvecs.T
    scales = np.sqrt(np.diag(pd_mat))
    pd_mat = pd_mat / np.outer(scales, scales)
    np.fill_diagonal(pd_mat, 1.0)
    cop = GaussianCopula(0.95 * pd_mat + 0.05 * np.eye(m), abseps=abseps, releps=abseps, maxpts=maxpts, seed=42)
    return copula_to_pattern_pmf(cop, p_block, neg_tol=1e-4, sum_tol=1e-4)


def clustered_copula_bootstrap_pmfs(
    df_y1: pd.DataFrame,
    df_y0: pd.DataFrame,
    *,
    n_boot: int = 80,
    maxpts: int = 5_000,
    abseps: float = 1e-4,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate (Q1_boot, Q0_boot) by refitting fast 6-param Gaussian copula on user-clustered draws."""
    q1_emp_b, q0_emp_b = user_clustered_bootstrap_pmfs(
        df_y1, df_y0, n_boot=n_boot, estimator="empirical", stratify_domain=True, seed=seed
    )
    q1_g = np.zeros_like(q1_emp_b)
    q0_g = np.zeros_like(q0_emp_b)
    n1 = float(len(df_y1))
    n0 = float(len(df_y0))
    for b in range(n_boot):
        c1 = np.round(q1_emp_b[:, b] * n1).reshape((2, 2, 2, 2))
        c0 = np.round(q0_emp_b[:, b] * n0).reshape((2, 2, 2, 2))
        q1_g[:, b] = fit_tetrachoric_gaussian_fast(c1, maxpts=maxpts, abseps=abseps).reshape(-1)
        q0_g[:, b] = fit_tetrachoric_gaussian_fast(c0, maxpts=maxpts, abseps=abseps).reshape(-1)
    return q1_g, q0_g


def run_synthetic_ucb_study(cache: PolicyDecisionCache, n_reps: int = 15) -> pd.DataFrame:
    """Evaluate UCB coverage, violation rate, and cost frontier across S1 & S5."""
    t0 = time.perf_counter()
    pool = table_3_pool()
    op = paper_operating_point()
    scenarios = {k: v for k, v in build_table_4_scenarios(student_t_maxpts=10_000).items() if k in ("S1", "S5")}
    pmfs = compute_scenario_pmfs(scenarios, pool=pool)
    rng = np.random.default_rng(20260711)

    rows: list[dict[str, Any]] = []
    specs: list[tuple[str, int, str]] = [
        (sid, n_c, "n_sweep")
        for sid in ("S1", "S5")
        for n_c in (150, 300, 600, 1200)
    ] + [("S5", 500, "delta_pareto")]

    for sid, n_c, sweep_kind in specs:
        t_s = time.perf_counter()
        q1_true, q0_true = pmfs[sid]
        p1_flat, p0_flat = q1_true.reshape(-1), q0_true.reshape(-1)
        deltas_used = (0.20, 0.10, 0.05, 0.02, 0.01) if sweep_kind == "delta_pareto" else (0.10, 0.05)

        for rep in range(n_reps):
            c1 = rng.multinomial(n_c, p1_flat).reshape((2, 2, 2, 2)).astype(float)
            c0 = rng.multinomial(n_c, p0_flat).reshape((2, 2, 2, 2)).astype(float)

            q1_ind = copula_to_pattern_pmf(IndependenceCopula(4), [c1.sum(axis=tuple(k for k in range(4) if k != j))[1] / n_c for j in range(4)])
            q0_ind = copula_to_pattern_pmf(IndependenceCopula(4), [c0.sum(axis=tuple(k for k in range(4) if k != j))[1] / n_c for j in range(4)])
            q1_g = fit_equicorr_gaussian_gh(c1)
            q0_g = fit_equicorr_gaussian_gh(c0)
            q1_e = empirical_pattern_pmf(c1)
            q0_e = empirical_pattern_pmf(c0)

            q1_eb, q0_eb = multinomial_bootstrap_pmfs(q1_e, q0_e, n_c, n_c, n_boot=200, seed=1000 + rep)
            q1_gb, q0_gb = multinomial_bootstrap_pmfs(q1_g, q0_g, n_c, n_c, n_boot=200, seed=2000 + rep)

            # Precompute risk tensors ONCE per estimator family
            pre_ind = precompute_plugin_risks(cache, q1_ind, q0_ind, pool.costs, op.omega)
            pre_emp = precompute_bootstrap_risks(
                cache, q1_e, q0_e, q1_eb, q0_eb, pool.costs, op.omega,
                need_k=False, need_sim=True, deltas=deltas_used,
            )
            pre_gau = precompute_bootstrap_risks(
                cache, q1_g, q0_g, q1_gb, q0_gb, pool.costs, op.omega,
                need_k=False, need_sim=False, deltas=deltas_used,
            )

            methods: list[tuple[str, dict[str, np.ndarray], str, float]] = [
                ("independence", pre_ind, "plugin", 0.05),
                ("gaussian_copula", pre_gau, "plugin", 0.05),
                ("direct_empirical", pre_emp, "plugin", 0.05),
                ("direct_ucb_cp_d10", pre_emp, "cluster_boot_cp", 0.10),
                ("direct_ucb_cp_d05", pre_emp, "cluster_boot_cp", 0.05),
                ("direct_ucb_sim_d05", pre_emp, "simultaneous_sup", 0.05),
                ("copula_ucb_cp_d10", pre_gau, "cluster_boot_cp", 0.10),
                ("copula_ucb_cp_d05", pre_gau, "cluster_boot_cp", 0.05),
            ]
            if sweep_kind == "delta_pareto":
                for d_val in (0.20, 0.02, 0.01):
                    methods.append((f"direct_ucb_cp_d{int(d_val * 100):02d}", pre_emp, "cluster_boot_cp", d_val))
                    methods.append((f"copula_ucb_cp_d{int(d_val * 100):02d}", pre_gau, "cluster_boot_cp", d_val))

            for m_name, pre_obj, u_mode, delta in methods:
                res = optimize_from_precomputed_risks(
                    cache,
                    pre_obj,
                    pool.costs,
                    op.omega,
                    objective="J",
                    alpha=op.alpha,
                    beta=op.beta,
                    ell_m=op.ell_m,
                    ell_b=op.ell_b,
                    n1_eff=float(n_c),
                    n0_eff=float(n_c),
                    delta=delta,
                    mode=u_mode,
                )
                if res.status == "OPTIMAL" and res.policy is not None:
                    tr = res.policy.evaluate_metrics(q1_true, q0_true, pool.costs, op.omega, op.ell_m, op.ell_b)
                    viol = int((tr.M > op.alpha + 1e-9) or (tr.B > op.beta + 1e-9))
                    cov = int((tr.M <= float(res.ucb_M) + 1e-9) and (tr.B <= float(res.ucb_B) + 1e-9))
                    rows.append(
                        {
                            "sweep": sweep_kind,
                            "scenario": sid,
                            "N_per_class": n_c,
                            "rep": rep,
                            "method": m_name,
                            "delta": delta,
                            "opt_feasible": True,
                            "true_M": tr.M,
                            "true_B": tr.B,
                            "true_J": tr.J,
                            "ucb_M": res.ucb_M,
                            "ucb_B": res.ucb_B,
                            "violates_true": viol,
                            "ucb_covers_true": cov,
                        }
                    )
                else:
                    rows.append(
                        {
                            "sweep": sweep_kind,
                            "scenario": sid,
                            "N_per_class": n_c,
                            "rep": rep,
                            "method": m_name,
                            "delta": delta,
                            "opt_feasible": False,
                            "true_M": np.nan,
                            "true_B": np.nan,
                            "true_J": np.nan,
                            "ucb_M": np.nan,
                            "ucb_B": np.nan,
                            "violates_true": np.nan,
                            "ucb_covers_true": np.nan,
                        }
                    )
        print(f"  [Part 1] {sid} N={n_c} ({sweep_kind}) done in {time.perf_counter() - t_s:.2f}s", flush=True)

    df = pd.DataFrame(rows)
    print(f"[Part 1: Synthetic UCB] {len(df)} rows finished in {time.perf_counter() - t0:.2f}s", flush=True)
    return df


def run_canonical_real_ucb(cache: PolicyDecisionCache) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare all Extension B UCB comparators across the 37 canonical real-data settings."""
    t0 = time.perf_counter()
    cal_df = pd.read_csv(CAL_SPLIT_CSV)
    eval_df = pd.read_csv(EVAL_SPLIT_CSV)
    payload = json.loads(M06_06_JSON.read_text(encoding="utf-8"))
    base_paper = np.asarray(payload["costs_paper"], dtype=float)
    base_batched = np.asarray(payload["costs_batched"], dtype=float)

    cols = ["d1", "d2", "d3", "d4"]
    cal1 = cal_df[cal_df["true_label"] == 1]
    cal0 = cal_df[cal_df["true_label"] == 0]
    n1, n0 = float(len(cal1)), float(len(cal0))

    c1 = counts_from_binary_matrix(cal1[cols].to_numpy(dtype=int))
    c0 = counts_from_binary_matrix(cal0[cols].to_numpy(dtype=int))
    q1_emp = empirical_pattern_pmf(c1)
    q0_emp = empirical_pattern_pmf(c0)
    q1_eb = shrinkage_pattern_pmf(c1, independence_prior_pmf(c1, 0.5), strength=250.0)
    q0_eb = shrinkage_pattern_pmf(c0, independence_prior_pmf(c0, 0.5), strength=100.0)
    q1_ind = np.asarray(payload["q1"]["independence"], dtype=float).reshape((2, 2, 2, 2))
    q0_ind = np.asarray(payload["q0"]["independence"], dtype=float).reshape((2, 2, 2, 2))
    q1_g = np.asarray(payload["q1"]["gaussian"], dtype=float).reshape((2, 2, 2, 2))
    q0_g = np.asarray(payload["q0"]["gaussian"], dtype=float).reshape((2, 2, 2, 2))

    q1_ev = empirical_pattern_pmf(counts_from_binary_matrix(eval_df[eval_df["true_label"] == 1][cols].to_numpy(dtype=int)))
    q0_ev = empirical_pattern_pmf(counts_from_binary_matrix(eval_df[eval_df["true_label"] == 0][cols].to_numpy(dtype=int)))

    # Domain-stratified user-clustered bootstrap replicates
    q1_eb_boot, q0_eb_boot = user_clustered_bootstrap_pmfs(cal1, cal0, n_boot=500, estimator="empirical", seed=42)
    q1_g_boot, q0_g_boot = clustered_copula_bootstrap_pmfs(cal1, cal0, n_boot=100, maxpts=5_000, abseps=1e-4, seed=43)

    settings = build_operating_settings()
    detail_rows: list[dict[str, Any]] = []

    pre_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
    base_families = {
        "indep": (q1_ind, q0_ind, None, None),
        "gauss": (q1_g, q0_g, q1_g_boot, q0_g_boot),
        "emp": (q1_emp, q0_emp, q1_eb_boot, q0_eb_boot),
        "eb": (q1_eb, q0_eb, None, None),
    }
    comparator_specs = [
        ("independence", "indep", "plugin", 0.05),
        ("gaussian_copula", "gauss", "plugin", 0.05),
        ("direct_empirical", "emp", "plugin", 0.05),
        ("eb_indep_cv", "eb", "plugin", 0.05),
        ("direct_ucb_boot_d05", "emp", "cluster_boot", 0.05),
        ("direct_ucb_cp_d10", "emp", "cluster_boot_cp", 0.10),
        ("direct_ucb_cp_d05", "emp", "cluster_boot_cp", 0.05),
        ("direct_ucb_sim_d05", "emp", "simultaneous_sup", 0.05),
        ("copula_ucb_cp_d10", "gauss", "cluster_boot_cp", 0.10),
        ("copula_ucb_cp_d05", "gauss", "cluster_boot_cp", 0.05),
    ]

    for st in settings:
        costs = setting_costs(base_paper, base_batched, st)
        cost_key = (st.cost_mode, round(st.s_l, 4), round(st.s_h, 4), round(st.omega, 4))
        need_k = st.objective == "M"
        for fam_k, (q1_h, q0_h, q1_b, q0_b) in base_families.items():
            if q1_b is None:
                ck = (fam_k, cost_key, "plugin")
                if ck not in pre_cache:
                    pre_cache[ck] = precompute_plugin_risks(cache, q1_h, q0_h, costs, st.omega)
            else:
                ck = (fam_k, cost_key, need_k)
                if ck not in pre_cache:
                    pre_cache[ck] = precompute_bootstrap_risks(
                        cache,
                        q1_h,
                        q0_h,
                        q1_b,
                        q0_b,
                        costs,
                        st.omega,
                        need_k=need_k,
                        need_sim=(fam_k == "emp"),
                        deltas=(0.10, 0.05),
                    )

        for m_name, fam_k, u_mode, delta in comparator_specs:
            ck = (fam_k, cost_key, "plugin") if fam_k in ("indep", "eb") else (fam_k, cost_key, need_k)
            res = optimize_from_precomputed_risks(
                cache,
                pre_cache[ck],
                costs,
                st.omega,
                objective=st.objective,
                alpha=st.alpha,
                beta=st.beta,
                budget=st.budget,
                ell_m=st.ell_m,
                ell_b=st.ell_b,
                n1_eff=n1,
                n0_eff=n0,
                delta=delta,
                mode=u_mode,
            )
            _append_detail_row(detail_rows, st, m_name, res, q1_ev, q0_ev, costs)

        # Two-stage user-split + alpha-spending certification (B07)
        sc_res = optimize_split_certify(
            cache,
            cal_df,
            costs,
            st.omega,
            objective=st.objective,
            alpha=st.alpha,
            beta=st.beta,
            budget=st.budget,
            ell_m=st.ell_m,
            ell_b=st.ell_b,
            delta=0.10,
            top_k=10,
            n_boot=300,
            seed=202607,
        )
        _append_detail_row(detail_rows, st, "direct_split_certify_d10", sc_res, q1_ev, q0_ev, costs)

    detail_df = pd.DataFrame(detail_rows)

    # Summarize per method across 37 settings
    sum_rows: list[dict[str, Any]] = []
    ordered_methods = [c[0] for c in comparator_specs] + ["direct_split_certify_d10"]
    for m_name in ordered_methods:
        sub = detail_df[detail_df["method"] == m_name]
        opt_sub = sub[sub["opt_feasible"]]
        j_sub = opt_sub[opt_sub["objective"] == "J"]
        m_sub = opt_sub[opt_sub["objective"] == "M"]
        s01 = sub[sub["setting_id"] == "S01_principal"].iloc[0]

        n_opt = int(len(opt_sub))
        n_ev_feas = int(opt_sub["eval_feasible"].sum())
        sum_rows.append(
            {
                "method": m_name,
                "opt_feasible_of37": n_opt,
                "infeasible_rate": round(1.0 - n_opt / 37.0, 4),
                "eval_feasible_of37": n_ev_feas,
                "eval_violation_rate_among_opt": round(1.0 - n_ev_feas / n_opt, 4) if n_opt else np.nan,
                "ucb_coverage_among_opt": round(float(opt_sub["ucb_covers_eval"].mean()), 4) if n_opt else np.nan,
                "mean_eval_J_on_opt_J": round(float(j_sub["eval_J"].mean()), 4) if len(j_sub) else np.nan,
                "mean_eval_K_on_opt_J": round(float(j_sub["eval_K"].mean()), 4) if len(j_sub) else np.nan,
                "mean_eval_M_on_opt_M": round(float(m_sub["eval_M"].mean()), 4) if len(m_sub) else np.nan,
                "s01_opt_feasible": bool(s01["opt_feasible"]),
                "s01_policy": s01["policy_code"],
                "s01_eval_J": s01["eval_J"],
                "s01_eval_feasible": bool(s01["eval_feasible"]),
            }
        )

    sum_df = pd.DataFrame(sum_rows)
    print(f"[Part 2: Canonical Real 37-Setting UCB] finished in {time.perf_counter() - t0:.2f}s", flush=True)
    return sum_df, detail_df


def _append_detail_row(
    rows: list[dict[str, Any]],
    st: Any,
    method_name: str,
    res: UCBOptimizationResult,
    q1_ev: np.ndarray,
    q0_ev: np.ndarray,
    costs: np.ndarray,
) -> None:
    if res.status == "OPTIMAL" and res.policy is not None and res.point_metrics is not None:
        ev = res.policy.evaluate_metrics(q1_ev, q0_ev, costs, st.omega, st.ell_m, st.ell_b)
        feas_ev = is_feasible_eval(ev, st)
        cov = (ev.M <= float(res.ucb_M) + 1e-9) and (ev.B <= float(res.ucb_B) + 1e-9)
        if st.objective == "M":
            cov = cov and (ev.K <= float(res.ucb_K) + 1e-9)
        rows.append(
            {
                "setting_id": st.setting_id,
                "group": st.group,
                "objective": st.objective,
                "method": method_name,
                "opt_feasible": True,
                "policy_code": res.policy.label(one_based=True),
                "pred_M": round(res.point_metrics.M, 6),
                "pred_B": round(res.point_metrics.B, 6),
                "pred_J": round(res.point_metrics.J, 6),
                "ucb_M": round(float(res.ucb_M), 6),
                "ucb_B": round(float(res.ucb_B), 6),
                "eval_M": round(ev.M, 6),
                "eval_B": round(ev.B, 6),
                "eval_K": round(ev.K, 6),
                "eval_J": round(ev.J, 6),
                "eval_feasible": feas_ev,
                "ucb_covers_eval": bool(cov),
            }
        )
    else:
        rows.append(
            {
                "setting_id": st.setting_id,
                "group": st.group,
                "objective": st.objective,
                "method": method_name,
                "opt_feasible": False,
                "policy_code": "INFEASIBLE",
                "pred_M": np.nan,
                "pred_B": np.nan,
                "pred_J": np.nan,
                "ucb_M": np.nan,
                "ucb_B": np.nan,
                "eval_M": np.nan,
                "eval_B": np.nan,
                "eval_K": np.nan,
                "eval_J": np.nan,
                "eval_feasible": False,
                "ucb_covers_eval": False,
            }
        )


def run_20_user_splits_ucb(cache: PolicyDecisionCache, n_splits: int = 20) -> pd.DataFrame:
    """Stress-test Extension B comparators across 20 random 33/33 splits on Principal & Strict regimes."""
    t0 = time.perf_counter()
    full_df = pd.read_csv(FULL_MATRIX_CSV)
    payload = json.loads(M06_06_JSON.read_text(encoding="utf-8"))
    costs = np.asarray(payload["costs_paper"], dtype=float)
    cols = ["d1", "d2", "d3", "d4"]

    regimes = [
        ("Principal (a=0.05, b=0.10)", 0.50, 100.0, 10.0, 0.05, 0.10),
        ("Strict (a=0.03, b=0.05)", 0.50, 100.0, 10.0, 0.03, 0.05),
    ]

    rows: list[dict[str, Any]] = []
    for rep in range(n_splits):
        cal_df, ev_df, _ = stratified_user_split(full_df, seed=20260750 + rep)
        cal1, cal0 = cal_df[cal_df["true_label"] == 1], cal_df[cal_df["true_label"] == 0]
        ev1, ev0 = ev_df[ev_df["true_label"] == 1], ev_df[ev_df["true_label"] == 0]
        n1, n0 = float(len(cal1)), float(len(cal0))

        c1 = counts_from_binary_matrix(cal1[cols].to_numpy(dtype=int))
        c0 = counts_from_binary_matrix(cal0[cols].to_numpy(dtype=int))
        q1_e = empirical_pattern_pmf(c1)
        q0_e = empirical_pattern_pmf(c0)
        q1_ind = copula_to_pattern_pmf(IndependenceCopula(4), [c1.sum(axis=tuple(k for k in range(4) if k != j))[1] / n1 for j in range(4)])
        q0_ind = copula_to_pattern_pmf(IndependenceCopula(4), [c0.sum(axis=tuple(k for k in range(4) if k != j))[1] / n0 for j in range(4)])
        q1_g = fit_tetrachoric_gaussian_fast(c1)
        q0_g = fit_tetrachoric_gaussian_fast(c0)

        q1_ev = empirical_pattern_pmf(counts_from_binary_matrix(ev1[cols].to_numpy(dtype=int)))
        q0_ev = empirical_pattern_pmf(counts_from_binary_matrix(ev0[cols].to_numpy(dtype=int)))

        q1_eb, q0_eb = user_clustered_bootstrap_pmfs(cal1, cal0, n_boot=300, estimator="empirical", seed=3000 + rep)
        q1_gb, q0_gb = clustered_copula_bootstrap_pmfs(cal1, cal0, n_boot=40, maxpts=5_000, abseps=1e-4, seed=4000 + rep)

        pre_ind = precompute_plugin_risks(cache, q1_ind, q0_ind, costs, 0.50)
        pre_emp = precompute_bootstrap_risks(
            cache, q1_e, q0_e, q1_eb, q0_eb, costs, 0.50,
            need_k=False, need_sim=True, deltas=(0.10, 0.05),
        )
        pre_gau = precompute_bootstrap_risks(
            cache, q1_g, q0_g, q1_gb, q0_gb, costs, 0.50,
            need_k=False, need_sim=False, deltas=(0.10, 0.05),
        )

        comps = [
            ("independence", pre_ind, "plugin", 0.05),
            ("gaussian_copula", pre_gau, "plugin", 0.05),
            ("direct_empirical", pre_emp, "plugin", 0.05),
            ("direct_ucb_boot_d05", pre_emp, "cluster_boot", 0.05),
            ("direct_ucb_cp_d10", pre_emp, "cluster_boot_cp", 0.10),
            ("direct_ucb_cp_d05", pre_emp, "cluster_boot_cp", 0.05),
            ("direct_ucb_sim_d05", pre_emp, "simultaneous_sup", 0.05),
            ("copula_ucb_cp_d10", pre_gau, "cluster_boot_cp", 0.10),
            ("copula_ucb_cp_d05", pre_gau, "cluster_boot_cp", 0.05),
        ]

        for reg_name, om, lm, lb, alpha, beta in regimes:
            for m_name, pre_obj, u_mode, delta in comps:
                res = optimize_from_precomputed_risks(
                    cache, pre_obj, costs, om,
                    objective="J", alpha=alpha, beta=beta, ell_m=lm, ell_b=lb,
                    n1_eff=n1, n0_eff=n0, delta=delta, mode=u_mode,
                )
                rows.append(_split_eval_row(rep, reg_name, m_name, res, q1_ev, q0_ev, costs, om, lm, lb, alpha, beta))

            sc_res = optimize_split_certify(
                cache, cal_df, costs, om,
                objective="J", alpha=alpha, beta=beta, ell_m=lm, ell_b=lb,
                delta=0.10, top_k=10, n_boot=200, seed=5000 + rep,
            )
            rows.append(_split_eval_row(rep, reg_name, "direct_split_certify_d10", sc_res, q1_ev, q0_ev, costs, om, lm, lb, alpha, beta))

        if (rep + 1) % 5 == 0:
            print(f"  [Part 3] split {rep + 1}/{n_splits} elapsed {time.perf_counter() - t0:.2f}s", flush=True)

    df = pd.DataFrame(rows)
    print(f"[Part 3: 20 User Splits UCB] {len(df)} rows finished in {time.perf_counter() - t0:.2f}s", flush=True)
    return df


def _split_eval_row(
    rep: int,
    reg_name: str,
    m_name: str,
    res: UCBOptimizationResult,
    q1_ev: np.ndarray,
    q0_ev: np.ndarray,
    costs: np.ndarray,
    om: float,
    lm: float,
    lb: float,
    alpha: float,
    beta: float,
) -> dict[str, Any]:
    if res.status == "OPTIMAL" and res.policy is not None:
        ev = res.policy.evaluate_metrics(q1_ev, q0_ev, costs, om, lm, lb)
        viol = int((ev.M > alpha + 1e-9) or (ev.B > beta + 1e-9))
        cov = int((ev.M <= float(res.ucb_M) + 1e-9) and (ev.B <= float(res.ucb_B) + 1e-9))
        return {
            "split_rep": rep,
            "regime": reg_name,
            "method": m_name,
            "opt_feasible": True,
            "eval_M": ev.M,
            "eval_B": ev.B,
            "eval_J": ev.J,
            "violates_eval": viol,
            "ucb_covers_eval": cov,
        }
    return {
        "split_rep": rep,
        "regime": reg_name,
        "method": m_name,
        "opt_feasible": False,
        "eval_M": np.nan,
        "eval_B": np.nan,
        "eval_J": np.nan,
        "violates_eval": np.nan,
        "ucb_covers_eval": np.nan,
    }


def render_extension_b_figure(
    synth_df: pd.DataFrame,
    canon_sum: pd.DataFrame,
    splits_df: pd.DataFrame,
) -> None:
    """Create 4-panel Extension B reliability-cost synthesis figure (300 dpi)."""
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.4), constrained_layout=True)

    # --- Panel A: Synthetic S5 True Constraint Violation Rate vs N ---
    ax = axes[0, 0]
    s5_n = synth_df[(synth_df["sweep"] == "n_sweep") & (synth_df["scenario"] == "S5")]
    curves = [
        ("independence", "#E45756", "--", "o", "Independence (plug-in)"),
        ("gaussian_copula", "#4C78A8", "-", "s", "Gaussian Copula (plug-in)"),
        ("direct_empirical", "#72B7B2", ":", "^", "Direct Empirical (plug-in)"),
        ("copula_ucb_cp_d05", "#2B4C7E", "-.", "D", "Copula + UCB (delta=0.05)"),
        ("direct_ucb_cp_d05", "#54A24B", "-", "*", "Direct + UCB (delta=0.05)"),
        ("direct_ucb_sim_d05", "#B279A2", "--", "P", "Direct + Sim-Sup (delta=0.05)"),
    ]
    for m_k, col, ls, mk, lbl in curves:
        sub = s5_n[s5_n["method"] == m_k].groupby("N_per_class", as_index=False)["violates_true"].mean().sort_values("N_per_class")
        ax.plot(sub["N_per_class"], 100.0 * sub["violates_true"], color=col, linestyle=ls, marker=mk, markersize=6, linewidth=2.0, label=lbl)
    ax.set_xscale("log")
    ax.set_xticks([150, 300, 600, 1200])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Sample Size N per Class (log scale)")
    ax.set_ylabel("True Constraint Violation Rate Among Optimal (%)")
    ax.set_ylim(-4, 108)
    ax.set_title("A. Synthetic S5 (Clayton): Out-of-Sample Violation Rate vs. N")
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.90), fontsize=7.6, frameon=True)

    # --- Panel B: Synthetic S5 (N=500) Reliability-Cost Pareto Frontier ---
    ax = axes[0, 1]
    par = synth_df[(synth_df["sweep"] == "delta_pareto") & (synth_df["scenario"] == "S5")]
    p_agg = par.groupby("method", as_index=False).agg(
        viol=("violates_true", "mean"),
        mean_J=("true_J", "mean"),
        infeas=("opt_feasible", lambda s: 1.0 - float(s.mean())),
    ).set_index("method")

    # Plot Direct+UCB delta sweep line and Copula+UCB delta sweep line
    dir_seq = ["direct_empirical", "direct_ucb_cp_d20", "direct_ucb_cp_d10", "direct_ucb_cp_d05", "direct_ucb_cp_d02", "direct_ucb_cp_d01"]
    cop_seq = ["gaussian_copula", "copula_ucb_cp_d20", "copula_ucb_cp_d10", "copula_ucb_cp_d05", "copula_ucb_cp_d02", "copula_ucb_cp_d01"]
    d_avail = [k for k in dir_seq if k in p_agg.index and not np.isnan(p_agg.loc[k, "mean_J"])]
    c_avail = [k for k in cop_seq if k in p_agg.index and not np.isnan(p_agg.loc[k, "mean_J"])]

    ax.plot(100.0 * p_agg.loc[d_avail, "viol"], p_agg.loc[d_avail, "mean_J"], "o-", color="#54A24B", linewidth=2.0, label="Direct + Boot/CP (plug -> d=0.01)")
    ax.plot(100.0 * p_agg.loc[c_avail, "viol"], p_agg.loc[c_avail, "mean_J"], "s--", color="#4C78A8", linewidth=2.0, label="Copula + Boot/CP (plug -> d=0.01)")
    if "direct_ucb_sim_d05" in p_agg.index and not np.isnan(p_agg.loc["direct_ucb_sim_d05", "mean_J"]):
        sx, sy = 100.0 * float(p_agg.loc["direct_ucb_sim_d05", "viol"]), float(p_agg.loc["direct_ucb_sim_d05", "mean_J"])
        ax.scatter(sx, sy, s=110, marker="P", color="#B279A2", edgecolors="black", zorder=5, label="Direct + Sim-Sup (d=0.05)")
    explicit_offsets = {
        "copula_ucb_cp_d01": (-24, 0),
        "copula_ucb_cp_d05": (-24, 5),
        "copula_ucb_cp_d02": (-24, -8),
        "copula_ucb_cp_d10": (-24, 0),
        "copula_ucb_cp_d20": (-24, -1),
        "gaussian_copula": (4, 5),
        "direct_ucb_cp_d01": (6, 2),
        "direct_ucb_cp_d02": (6, 2),
        "direct_ucb_cp_d05": (6, -5),
        "direct_ucb_cp_d10": (5, 4),
        "direct_ucb_cp_d20": (5, 4),
        "direct_empirical": (-16, 6),
    }
    for seq_k in (d_avail, c_avail):
        for k in seq_k:
            tag = "plug" if k in ("direct_empirical", "gaussian_copula") else k.split("_")[-1]
            offset = explicit_offsets.get(k, (5, 4))
            ax.annotate(tag, (100.0 * float(p_agg.loc[k, "viol"]), float(p_agg.loc[k, "mean_J"])), textcoords="offset points", xytext=offset, fontsize=7.2)
    ax.set_xlim(-4.8, float(100.0 * p_agg.loc[d_avail[0], "viol"]) + 4.5)

    ax.set_xlabel("True Constraint Violation Rate (%) (lower is safer)")
    ax.set_ylabel("Mean Realized Total Cost J Among Feasible Solves")
    ax.set_title("B. Reliability-Cost Pareto Frontier (S5, N=500 Across delta)")
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(loc="upper right", fontsize=7.8, frameon=True)

    # --- Panel C: Canonical Real Data 37-Setting Tradeoff ---
    ax = axes[1, 0]
    short_c = {
        "independence": "Indep",
        "gaussian_copula": "Gauss",
        "direct_empirical": "DirEmp",
        "eb_indep_cv": "EB-Ind",
        "direct_ucb_boot_d05": "Boot05",
        "direct_ucb_cp_d10": "BootCP10",
        "direct_ucb_cp_d05": "BootCP05",
        "direct_ucb_sim_d05": "SimSup05",
        "copula_ucb_cp_d10": "CopCP10",
        "copula_ucb_cp_d05": "CopCP05",
        "direct_split_certify_d10": "SplitCert10",
    }
    c_idx = canon_sum.set_index("method")
    xc = np.arange(len(c_idx))
    v_pct = 100.0 * c_idx["eval_violation_rate_among_opt"].to_numpy()
    inf_pct = 100.0 * c_idx["infeasible_rate"].to_numpy()
    ax.bar(xc - 0.18, np.nan_to_num(v_pct, nan=0.0), 0.35, label="Held-Out Violation Rate Among Opt (%)", color="#E45756")
    ax.bar(xc + 0.18, np.nan_to_num(inf_pct, nan=0.0), 0.35, label="Calibration Infeasible Rate (%)", color="#9D755D")
    for i in range(len(xc)):
        if np.isnan(v_pct[i]):
            ax.text(xc[i] - 0.18, 2.0, "N/A", ha="center", va="bottom", fontsize=6.5, color="#B00000", rotation=90)
        else:
            ax.text(xc[i] - 0.18, v_pct[i] + 1.0, f"{v_pct[i]:.0f}%", ha="center", va="bottom", fontsize=7.0)
        ax.text(xc[i] + 0.18, inf_pct[i] + 1.0, f"{inf_pct[i]:.0f}%", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(xc)
    ax.set_xticklabels([short_c[k] for k in c_idx.index], rotation=28, ha="right")
    ax.set_ylabel("Percentage Across 37 Settings (%)")
    max_v = float(np.nanmax(v_pct)) if not np.all(np.isnan(v_pct)) else 0.0
    ax.set_ylim(0, max(max_v, float(np.nanmax(inf_pct))) + 12.0)
    ax.set_title("C. Real Data (37 Settings): Violation Reduction vs. Infeasibility")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)

    # --- Panel D: 20 User Splits Empirical Violation Rate (Principal vs Strict) ---
    ax = axes[1, 1]
    keep_d = [
        "independence",
        "gaussian_copula",
        "direct_empirical",
        "direct_ucb_boot_d05",
        "direct_ucb_cp_d10",
        "direct_ucb_cp_d05",
        "direct_ucb_sim_d05",
        "copula_ucb_cp_d10",
        "direct_split_certify_d10",
    ]
    sp_p = splits_df[splits_df["regime"] == "Principal (a=0.05, b=0.10)"].groupby("method", as_index=False)["violates_eval"].mean().set_index("method")
    sp_s = splits_df[splits_df["regime"] == "Strict (a=0.03, b=0.05)"].groupby("method", as_index=False)["violates_eval"].mean().set_index("method")
    xd = np.arange(len(keep_d))
    vp = np.array([100.0 * float(sp_p.loc[k, "violates_eval"]) if k in sp_p.index else np.nan for k in keep_d])
    vs = np.array([100.0 * float(sp_s.loc[k, "violates_eval"]) if k in sp_s.index else np.nan for k in keep_d])
    ax.bar(xd - 0.18, np.nan_to_num(vp, nan=0.0), 0.35, label="Principal (a=0.05, b=0.10)", color="#4C78A8")
    ax.bar(xd + 0.18, np.nan_to_num(vs, nan=0.0), 0.35, label="Strict (a=0.03, b=0.05)", color="#F58518")
    for i in range(len(keep_d)):
        if not np.isnan(vp[i]):
            ax.text(xd[i] - 0.18, vp[i] + 1.0, f"{vp[i]:.0f}%", ha="center", va="bottom", fontsize=6.9)
        if not np.isnan(vs[i]):
            ax.text(xd[i] + 0.18, vs[i] + 1.0, f"{vs[i]:.0f}%", ha="center", va="bottom", fontsize=6.9)
        else:
            ax.text(xd[i] + 0.18, 2.0, "Infeas", ha="center", va="bottom", fontsize=6.5, color="#B00000", rotation=90)
    ax.set_xticks(xd)
    ax.set_xticklabels([short_c[k] for k in keep_d], rotation=28, ha="right")
    ax.set_ylabel("Held-Out Violation Rate Across 20 User Splits (%)")
    ax.set_ylim(0, max(float(np.nanmax(vp)), float(np.nanmax(vs))) + 14.0)
    ax.set_title("D. 20 Repeated 33/33 User Splits: Principal vs. Strict Regimes")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper right", fontsize=7.8, frameon=True)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT, dpi=300)
    plt.close(fig)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run Extension B UCB experiments or re-render figure.")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    if args.plot_only:
        synth_df = pd.read_csv(SYNTH_OUT)
        canon_sum = pd.read_csv(EXT_B_OUT)
        splits_df = pd.read_csv(SPLITS20_OUT)
        render_extension_b_figure(synth_df, canon_sum, splits_df)
        print(f"Re-rendered figure: {FIG_OUT}")
        return

    cache = PolicyDecisionCache(m=4)
    synth_df = run_synthetic_ucb_study(cache, n_reps=15)
    canon_sum, detail_df = run_canonical_real_ucb(cache)
    splits_df = run_20_user_splits_ucb(cache, n_splits=20)

    REAL_DIR.mkdir(parents=True, exist_ok=True)
    synth_df.to_csv(SYNTH_OUT, index=False)
    canon_sum.to_csv(EXT_B_OUT, index=False)
    detail_df.to_csv(CANON_DETAIL_OUT, index=False)
    splits_df.to_csv(SPLITS20_OUT, index=False)

    render_extension_b_figure(synth_df, canon_sum, splits_df)

    print("\n=== Part 1: Synthetic UCB Summary (S1 & S5) ===")
    syn_tab = synth_df[synth_df["sweep"] == "n_sweep"].groupby(["scenario", "method", "N_per_class"], as_index=False).agg(
        opt_feas=("opt_feasible", "mean"),
        viol=("violates_true", "mean"),
        cov=("ucb_covers_true", "mean"),
        mean_J=("true_J", "mean"),
    )
    print(syn_tab.to_string(index=False))

    print("\n=== Part 1b: S5 (N=500) Delta Pareto Summary ===")
    par_tab = synth_df[synth_df["sweep"] == "delta_pareto"].groupby("method", as_index=False).agg(
        opt_feas=("opt_feasible", "mean"),
        viol=("violates_true", "mean"),
        cov=("ucb_covers_true", "mean"),
        mean_J=("true_J", "mean"),
    )
    print(par_tab.to_string(index=False))

    print("\n=== Part 2: Canonical 37-Setting Summary (extension_B_results.csv) ===")
    print(canon_sum.to_string(index=False))

    print("\n=== Part 3: 20 Repeated User-Level Splits Summary ===")
    sp_tab = splits_df.groupby(["regime", "method"], as_index=False).agg(
        opt_feas=("opt_feasible", "mean"),
        viol=("violates_eval", "mean"),
        cov=("ucb_covers_eval", "mean"),
        mean_eval_J=("eval_J", "mean"),
    )
    print(sp_tab.to_string(index=False))


if __name__ == "__main__":
    main()
