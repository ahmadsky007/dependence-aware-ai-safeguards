"""Extension A — Direct 16-Pattern Estimation & Dirichlet/Empirical-Bayes Smoothing.

Addresses RQ4 (competing hypotheses H4a vs. H4b) across three complementary suites:
  1. Synthetic Bias-Variance Crossover (S1 Gaussian, S5 Clayton, S7 Gaussian factor)
     over N in {100, 250, 500, 1000, 2000} per class (20 replicates each).
  2. Real tau2-Bench Canonical 37-Setting Evaluation (using user-clustered 5-fold CV
     strictly within the 33 calibration users) -> results/real_data/extension_A_results.csv.
  3. 20 Repeated Stratified 33/33 User-Level Splits on tau2-Bench to measure sampling
     stability of distribution scores and S01_principal policy decisions.

Generates 4-panel figure: results/figures/m07_a_extension_a_analysis.png.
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
from scipy.stats import multivariate_normal, norm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.evaluate_real_data_policies import (
    build_operating_settings,
    is_feasible_eval,
    setting_costs,
)
from experiments.split_real_data import stratified_user_split
from src.copulas import GaussianCopula, IndependenceCopula, equicorrelation_matrix, tau_to_elliptical_rho
from src.estimation import (
    counts_from_binary_matrix,
    dirichlet_pattern_pmf,
    empirical_pattern_pmf,
    independence_prior_pmf,
    score_pattern_pmf,
    select_smoothing_cv,
    shrinkage_pattern_pmf,
)
from src.optimization import dapoa_solve_full, exhaustive_search_full
from src.patterns import copula_to_pattern_pmf, generate_patterns, validate_pattern_pmf
from src.simulation import build_table_4_scenarios, compute_scenario_pmfs, paper_operating_point, table_3_pool

REAL_DIR = PROJECT_ROOT / "results" / "real_data"
FIG_DIR = PROJECT_ROOT / "results" / "figures"

CAL_SPLIT_CSV = PROJECT_ROOT / "data" / "processed" / "tau2_calibration_split.csv"
EVAL_SPLIT_CSV = PROJECT_ROOT / "data" / "processed" / "tau2_evaluation_split.csv"
FULL_MATRIX_CSV = REAL_DIR / "m06_04_all_safeguards_matrix.csv"
M06_06_JSON = REAL_DIR / "m06_06_fitted_models.json"

SYNTH_CSV = REAL_DIR / "m07_a_synthetic_crossover.csv"
EXT_A_CSV = REAL_DIR / "extension_A_results.csv"
SPLITS20_CSV = REAL_DIR / "m07_a_real_20splits.csv"
FIG_OUT = FIG_DIR / "m07_a_extension_a_analysis.png"

DIR_GRID = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
EB_GRID = (0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0)


def _compute_loglik(counts: np.ndarray, q: np.ndarray, floor: float = 1e-15) -> float:
    mask = counts > 0
    return float(np.sum(counts[mask] * np.log(np.maximum(q[mask], floor))))


def fit_equicorr_gaussian_fast(counts: np.ndarray) -> np.ndarray:
    """Fast scalar MLE for equicorrelated 4D Gaussian copula on smoothed/raw counts."""
    n_tot = float(counts.sum())
    p_marg = np.array(
        [float(counts.sum(axis=tuple(k for k in range(4) if k != j))[1]) / n_tot for j in range(4)],
        dtype=float,
    )
    # Clip extreme 0/1 marginals strictly into (0,1) only if needed? Keep exact when interior;
    # GaussianCopula handles boundary 0/1 natively via _reduce_boundaries.
    def nll(tau: float) -> float:
        try:
            rho = tau_to_elliptical_rho(float(np.clip(tau, -0.20, 0.78)))
            cop = GaussianCopula(equicorrelation_matrix(4, rho), abseps=1e-7, releps=1e-7, maxpts=40_000, seed=42)
            q = copula_to_pattern_pmf(cop, p_marg, neg_tol=1e-5, sum_tol=1e-4)
            return -_compute_loglik(counts, q)
        except Exception:
            return 1e9

    res = minimize_scalar(nll, bounds=(-0.15, 0.78), method="bounded", options={"xatol": 5e-3})
    rho_hat = tau_to_elliptical_rho(float(res.x))
    cop_f = GaussianCopula(equicorrelation_matrix(4, rho_hat), abseps=1e-9, releps=1e-9, maxpts=300_000, seed=42)
    return copula_to_pattern_pmf(cop_f, p_marg, neg_tol=1e-5, sum_tol=1e-4)


def fit_tetrachoric_gaussian_fast(counts: np.ndarray) -> np.ndarray:
    """Fast 6-parameter unstructured Gaussian copula via exact 2x2 tetrachoric root-finding + PD projection."""
    m = counts.ndim
    n_tot = float(counts.sum())
    p_block = np.array(
        [float(counts.sum(axis=tuple(k for k in range(m) if k != j))[1]) / n_tot for j in range(m)],
        dtype=float,
    )
    corr = np.eye(m, dtype=float)
    z0 = np.array([norm.ppf(np.clip(1.0 - pj, 1e-6, 1.0 - 1e-6)) for pj in p_block], dtype=float)

    for i in range(m):
        for j in range(i + 1, m):
            if p_block[i] in (0.0, 1.0) or p_block[j] in (0.0, 1.0):
                corr[i, j] = corr[j, i] = 0.0
                continue
            sum_axes = tuple(k for k in range(m) if k not in (i, j))
            sub = counts.sum(axis=sum_axes) if sum_axes else counts
            # Empirical P(D_i = 0, D_j = 0) regularized slightly only when degenerate
            p00 = float(sub[0, 0]) / n_tot
            target = float(np.clip(p00, max(0.0, 1.0 - p_block[i] - p_block[j]) + 1e-6, min(1.0 - p_block[i], 1.0 - p_block[j]) - 1e-6))
            zi, zj = float(z0[i]), float(z0[j])

            def f(r: float) -> float:
                cov = np.array([[1.0, r], [r, 1.0]], dtype=float)
                return float(multivariate_normal.cdf([zi, zj], mean=[0.0, 0.0], cov=cov)) - target

            try:
                r_hat = float(brentq(f, -0.90, 0.90, xtol=1e-3))
            except ValueError:
                r_hat = 0.0
            corr[i, j] = corr[j, i] = r_hat

    # Nearest positive-definite correlation matrix projection (well-conditioned floor 0.08)
    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals = np.maximum(eigvals, 0.08)
    pd_mat = (eigvecs * eigvals) @ eigvecs.T
    scales = np.sqrt(np.diag(pd_mat))
    pd_mat = pd_mat / np.outer(scales, scales)
    np.fill_diagonal(pd_mat, 1.0)
    cop = GaussianCopula(0.95 * pd_mat + 0.05 * np.eye(m), abseps=1e-9, releps=1e-9, maxpts=400_000, seed=42)
    return copula_to_pattern_pmf(cop, p_block, neg_tol=1e-5, sum_tol=1e-4)


def run_synthetic_crossover(n_reps: int = 15) -> pd.DataFrame:
    """Compare estimators across N in [100, 2000] on S1 (Gaussian), S5 (Clayton), S7 (Factor)."""
    t0 = time.perf_counter()
    pool = table_3_pool()
    op = paper_operating_point()
    scenarios = build_table_4_scenarios()
    pmfs = compute_scenario_pmfs(scenarios, pool=pool)
    patterns_16 = np.array(generate_patterns(4), dtype=int)

    true_opt: dict[str, dict[str, Any]] = {}
    for sid in ("S1", "S5", "S7"):
        q1_t, q0_t = pmfs[sid]
        res_t = dapoa_solve_full(
            q1=q1_t,
            q0=q0_t,
            costs=pool.costs,
            omega=op.omega,
            objective="J",
            alpha=op.alpha,
            beta=op.beta,
            ell_m=op.ell_m,
            ell_b=op.ell_b,
        )
        assert res_t.policy is not None and res_t.metrics is not None
        true_opt[sid] = {"q1": q1_t, "q0": q0_t, "j_star": float(res_t.metrics.J)}

    rng = np.random.default_rng(20260701)
    sample_sizes = (100, 250, 500, 1000, 2000)
    rows: list[dict[str, Any]] = []

    for sid in ("S1", "S5", "S7"):
        q1_true = true_opt[sid]["q1"]
        q0_true = true_opt[sid]["q0"]
        j_star = true_opt[sid]["j_star"]
        p1_flat = q1_true.reshape(-1)
        p0_flat = q0_true.reshape(-1)

        for n_per_class in sample_sizes:
            for rep in range(n_reps):
                c1_vec = rng.multinomial(n_per_class, p1_flat)
                c0_vec = rng.multinomial(n_per_class, p0_flat)
                c1 = c1_vec.reshape((2, 2, 2, 2)).astype(float)
                c0 = c0_vec.reshape((2, 2, 2, 2)).astype(float)
                d1_mat = np.repeat(patterns_16, c1_vec, axis=0)
                d0_mat = np.repeat(patterns_16, c0_vec, axis=0)

                # Fit all competing estimators
                est_pmfs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                # 1. Independence
                est_pmfs["independence"] = (
                    copula_to_pattern_pmf(IndependenceCopula(4), np.array([c1.sum(axis=tuple(k for k in range(4) if k != j))[1] / n_per_class for j in range(4)])),
                    copula_to_pattern_pmf(IndependenceCopula(4), np.array([c0.sum(axis=tuple(k for k in range(4) if k != j))[1] / n_per_class for j in range(4)])),
                )
                # 2. Gaussian Copula
                if sid in ("S1", "S5"):
                    est_pmfs["gaussian_copula"] = (fit_equicorr_gaussian_fast(c1), fit_equicorr_gaussian_fast(c0))
                else:
                    est_pmfs["gaussian_copula"] = (fit_tetrachoric_gaussian_fast(c1), fit_tetrachoric_gaussian_fast(c0))
                # 3. Direct empirical & fixed Dirichlet
                est_pmfs["direct_empirical"] = (empirical_pattern_pmf(c1), empirical_pattern_pmf(c0))
                est_pmfs["dirichlet_0.1"] = (dirichlet_pattern_pmf(c1, 0.1), dirichlet_pattern_pmf(c0, 0.1))
                est_pmfs["dirichlet_0.5"] = (dirichlet_pattern_pmf(c1, 0.5), dirichlet_pattern_pmf(c0, 0.5))
                est_pmfs["dirichlet_1.0"] = (dirichlet_pattern_pmf(c1, 1.0), dirichlet_pattern_pmf(c0, 1.0))
                # 4. CV Dirichlet
                a1_cv, _ = select_smoothing_cv(d1_mat, None, "dirichlet", DIR_GRID, n_folds=5, seed=100 + rep)
                a0_cv, _ = select_smoothing_cv(d0_mat, None, "dirichlet", DIR_GRID, n_folds=5, seed=200 + rep)
                est_pmfs["dirichlet_cv"] = (dirichlet_pattern_pmf(c1, a1_cv), dirichlet_pattern_pmf(c0, a0_cv))
                # 5. CV Empirical-Bayes toward Independence prior
                l1_cv, _ = select_smoothing_cv(d1_mat, None, "eb_indep", EB_GRID, n_folds=5, seed=300 + rep)
                l0_cv, _ = select_smoothing_cv(d0_mat, None, "eb_indep", EB_GRID, n_folds=5, seed=400 + rep)
                est_pmfs["eb_indep_cv"] = (
                    shrinkage_pattern_pmf(c1, independence_prior_pmf(c1), l1_cv),
                    shrinkage_pattern_pmf(c0, independence_prior_pmf(c0), l0_cv),
                )

                for est_name, (q1_hat, q0_hat) in est_pmfs.items():
                    s1 = score_pattern_pmf(q1_hat, q1_true)
                    s0 = score_pattern_pmf(q0_hat, q0_true)
                    sol = exhaustive_search_full(
                        q1=q1_hat,
                        q0=q0_hat,
                        costs=pool.costs,
                        omega=op.omega,
                        objective="J",
                        alpha=op.alpha,
                        beta=op.beta,
                        ell_m=op.ell_m,
                        ell_b=op.ell_b,
                    )
                    if sol.status == "OPTIMAL" and sol.policy is not None:
                        m_tr = sol.policy.evaluate_metrics(q1_true, q0_true, pool.costs, op.omega, op.ell_m, op.ell_b)
                        regret = float(m_tr.J - j_star)
                        viol_m = int(m_tr.M > op.alpha + 1e-9)
                        viol_any = int((m_tr.M > op.alpha + 1e-9) or (m_tr.B > op.beta + 1e-9))
                        feas_solve = True
                    else:
                        regret = np.nan
                        viol_m = 1
                        viol_any = 1
                        feas_solve = False

                    rows.append(
                        {
                            "scenario": sid,
                            "N_per_class": n_per_class,
                            "rep": rep,
                            "estimator": est_name,
                            "mean_kl": 0.5 * (s1["kl_div"] + s0["kl_div"]),
                            "mean_tv": 0.5 * (s1["tv_distance"] + s0["tv_distance"]),
                            "mean_brier": 0.5 * (s1["brier_score"] + s0["brier_score"]),
                            "kl_y1": s1["kl_div"],
                            "tv_y1": s1["tv_distance"],
                            "solve_feasible": feas_solve,
                            "true_regret_J": regret,
                            "true_violates_alpha": viol_m,
                            "true_violates_any": viol_any,
                        }
                    )

    df = pd.DataFrame(rows)
    print(f"[Part 1: Synthetic Crossover] {len(df)} rows finished in {time.perf_counter() - t0:.2f}s", flush=True)
    return df


def _fit_real_estimators(cal_df: pd.DataFrame, m06_06_payload: dict[str, Any] | None = None) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Fit all Extension A + comparator PMFs strictly on calibration split (user-clustered CV)."""
    cal_y0 = cal_df[cal_df["true_label"] == 0]
    cal_y1 = cal_df[cal_df["true_label"] == 1]
    d0 = cal_y0[["d1", "d2", "d3", "d4"]].to_numpy(dtype=int)
    d1 = cal_y1[["d1", "d2", "d3", "d4"]].to_numpy(dtype=int)
    u0 = cal_y0["user_id"].astype(str).tolist()
    u1 = cal_y1["user_id"].astype(str).tolist()

    c0 = counts_from_binary_matrix(d0)
    c1 = counts_from_binary_matrix(d1)

    p0 = np.mean(d0, axis=0)
    p1 = np.mean(d1, axis=0)
    q0_ind = copula_to_pattern_pmf(IndependenceCopula(4), p0)
    q1_ind = copula_to_pattern_pmf(IndependenceCopula(4), p1)

    cv_params: dict[str, Any] = {}
    est: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    est["independence"] = (q1_ind, q0_ind)

    if m06_06_payload is not None:
        for k in ("gaussian", "student_t", "clayton"):
            est[k] = (
                np.asarray(m06_06_payload["q1"][k], dtype=float).reshape((2, 2, 2, 2)),
                np.asarray(m06_06_payload["q0"][k], dtype=float).reshape((2, 2, 2, 2)),
            )
    else:
        est["gaussian_tetrachoric"] = (fit_tetrachoric_gaussian_fast(c1), fit_tetrachoric_gaussian_fast(c0))

    est["direct_empirical"] = (empirical_pattern_pmf(c1), empirical_pattern_pmf(c0))
    for a in (0.05, 0.1, 0.5, 1.0):
        est[f"dirichlet_{a:g}"] = (dirichlet_pattern_pmf(c1, a), dirichlet_pattern_pmf(c0, a))

    # User-clustered 5-fold CV for uniform Dirichlet
    a1_cv, _ = select_smoothing_cv(d1, u1, "dirichlet", DIR_GRID, n_folds=5, seed=42)
    a0_cv, _ = select_smoothing_cv(d0, u0, "dirichlet", DIR_GRID, n_folds=5, seed=43)
    est["dirichlet_cv"] = (dirichlet_pattern_pmf(c1, a1_cv), dirichlet_pattern_pmf(c0, a0_cv))
    cv_params["dirichlet_cv"] = {"alpha_y1": a1_cv, "alpha_y0": a0_cv}

    # User-clustered 5-fold CV for Empirical-Bayes toward Independence prior
    l1_ind, _ = select_smoothing_cv(d1, u1, "eb_indep", EB_GRID, n_folds=5, seed=44)
    l0_ind, _ = select_smoothing_cv(d0, u0, "eb_indep", EB_GRID, n_folds=5, seed=45)
    est["eb_indep_cv"] = (
        shrinkage_pattern_pmf(c1, independence_prior_pmf(c1, marginal_eps=0.5), l1_ind),
        shrinkage_pattern_pmf(c0, independence_prior_pmf(c0, marginal_eps=0.5), l0_ind),
    )
    cv_params["eb_indep_cv"] = {"lambda_y1": l1_ind, "lambda_y0": l0_ind}

    if m06_06_payload is not None:
        # User-clustered 5-fold CV for Empirical-Bayes toward Gaussian prior (fast tetrachoric in fold, exact Gaussian final)
        def _gauss_prior_fn(tr_c: np.ndarray) -> np.ndarray:
            q_g = fit_tetrachoric_gaussian_fast(tr_c)
            # Tiny 1e-4 mixing with positive ind-prior eliminates unseen Y=1 D4=0 zero singularity
            return validate_pattern_pmf(0.999 * q_g + 0.001 * independence_prior_pmf(tr_c, 0.5))

        l1_g, _ = select_smoothing_cv(d1, u1, "eb_custom", EB_GRID, n_folds=5, prior_pmf_fn=_gauss_prior_fn, seed=46)
        l0_g, _ = select_smoothing_cv(d0, u0, "eb_custom", EB_GRID, n_folds=5, prior_pmf_fn=_gauss_prior_fn, seed=47)
        q1_gauss_full = np.asarray(m06_06_payload["q1"]["gaussian"], dtype=float).reshape((2, 2, 2, 2))
        q0_gauss_full = np.asarray(m06_06_payload["q0"]["gaussian"], dtype=float).reshape((2, 2, 2, 2))
        pr1_full = validate_pattern_pmf(0.999 * q1_gauss_full + 0.001 * independence_prior_pmf(c1, 0.5))
        pr0_full = validate_pattern_pmf(0.999 * q0_gauss_full + 0.001 * independence_prior_pmf(c0, 0.5))
        est["eb_gauss_cv"] = (
            shrinkage_pattern_pmf(c1, pr1_full, l1_g),
            shrinkage_pattern_pmf(c0, pr0_full, l0_g),
        )
        cv_params["eb_gauss_cv"] = {"lambda_y1": l1_g, "lambda_y0": l0_g}

    return est, cv_params


def run_canonical_real_eval() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run full scoring + 37-setting DAPOA evaluation on canonical calibration/eval splits."""
    t0 = time.perf_counter()
    cal_df = pd.read_csv(CAL_SPLIT_CSV)
    eval_df = pd.read_csv(EVAL_SPLIT_CSV)
    payload = json.loads(M06_06_JSON.read_text(encoding="utf-8"))
    base_paper = np.asarray(payload["costs_paper"], dtype=float)
    base_batched = np.asarray(payload["costs_batched"], dtype=float)

    ev_c0 = counts_from_binary_matrix(eval_df[eval_df["true_label"] == 0][["d1", "d2", "d3", "d4"]].to_numpy(dtype=int))
    ev_c1 = counts_from_binary_matrix(eval_df[eval_df["true_label"] == 1][["d1", "d2", "d3", "d4"]].to_numpy(dtype=int))
    q0_eval = ev_c0 / float(ev_c0.sum())
    q1_eval = ev_c1 / float(ev_c1.sum())

    est_models, cv_params = _fit_real_estimators(cal_df, m06_06_payload=payload)
    settings = build_operating_settings()

    rows: list[dict[str, Any]] = []
    for name, (q1_m, q0_m) in est_models.items():
        s0 = score_pattern_pmf(q0_m, ev_c0)
        s1 = score_pattern_pmf(q1_m, ev_c1)

        pred_j_vals: list[float] = []
        eval_j_vals: list[float] = []
        opt_feas = 0
        eval_feas = 0
        s01_info: dict[str, Any] = {}

        for st in settings:
            costs = setting_costs(base_paper, base_batched, st)
            sol = dapoa_solve_full(
                q1=q1_m,
                q0=q0_m,
                costs=costs,
                omega=st.omega,
                objective=st.objective,
                alpha=st.alpha,
                beta=st.beta,
                budget=st.budget,
                ell_m=st.ell_m,
                ell_b=st.ell_b,
            )
            assert sol.status != "UNRESOLVED"
            if sol.status == "OPTIMAL" and sol.policy is not None and sol.metrics is not None:
                opt_feas += 1
                ev_met = sol.policy.evaluate_metrics(q1_eval, q0_eval, costs, st.omega, st.ell_m, st.ell_b)
                feas_ev = is_feasible_eval(ev_met, st)
                eval_feas += int(feas_ev)
                if st.objective == "J":
                    pred_j_vals.append(float(sol.metrics.J))
                    eval_j_vals.append(float(ev_met.J))
                if st.setting_id == "S01_principal":
                    s01_info = {
                        "s01_policy": sol.policy.label(one_based=True),
                        "s01_eval_M": round(float(ev_met.M), 6),
                        "s01_eval_B": round(float(ev_met.B), 6),
                        "s01_eval_K": round(float(ev_met.K), 6),
                        "s01_eval_J": round(float(ev_met.J), 6),
                        "s01_feasible": feas_ev,
                    }

        p_arr = np.asarray(pred_j_vals)
        e_arr = np.asarray(eval_j_vals)
        rows.append(
            {
                "estimator": name,
                "logloss_y0": round(s0["log_loss"], 4),
                "logloss_y1": round(s1["log_loss"], 4),
                "mean_logloss": round(0.5 * (s0["log_loss"] + s1["log_loss"]), 4),
                "brier_y0": round(s0["brier_score"], 5),
                "brier_y1": round(s1["brier_score"], 5),
                "mean_brier": round(0.5 * (s0["brier_score"] + s1["brier_score"]), 5),
                "tv_y0": round(s0["tv_distance"], 4),
                "tv_y1": round(s1["tv_distance"], 4),
                "unseen_zeros_total": int(s0["unseen_zero_events"] + s1["unseen_zero_events"]),
                "opt_feasible_of37": opt_feas,
                "eval_feasible_of37": eval_feas,
                "mean_pred_J_29": round(float(p_arr.mean()), 4),
                "mean_eval_J_29": round(float(e_arr.mean()), 4),
                "bias_J_29": round(float((e_arr - p_arr).mean()), 4),
                "mae_J_29": round(float(np.abs(e_arr - p_arr).mean()), 4),
                **s01_info,
            }
        )

    out_df = pd.DataFrame(rows)
    print(f"[Part 2: Canonical Real Eval] finished in {time.perf_counter() - t0:.2f}s | CV={cv_params}", flush=True)
    return out_df, cv_params


def run_20_user_splits(n_splits: int = 20) -> pd.DataFrame:
    """Stress-test Extension A estimators across 20 random 50/50 user-level splits."""
    t0 = time.perf_counter()
    full_df = pd.read_csv(FULL_MATRIX_CSV)
    payload = json.loads(M06_06_JSON.read_text(encoding="utf-8"))
    costs = np.asarray(payload["costs_paper"], dtype=float)
    st_p = build_operating_settings()[0]  # S01_principal

    rows: list[dict[str, Any]] = []
    for rep in range(n_splits):
        cal_df, ev_df, _ = stratified_user_split(full_df, seed=20260700 + rep)
        ev_c0 = counts_from_binary_matrix(ev_df[ev_df["true_label"] == 0][["d1", "d2", "d3", "d4"]].to_numpy(dtype=int))
        ev_c1 = counts_from_binary_matrix(ev_df[ev_df["true_label"] == 1][["d1", "d2", "d3", "d4"]].to_numpy(dtype=int))
        q0_ev = ev_c0 / float(ev_c0.sum())
        q1_ev = ev_c1 / float(ev_c1.sum())

        est_models, _ = _fit_real_estimators(cal_df, m06_06_payload=None)
        for name, (q1_m, q0_m) in est_models.items():
            s0 = score_pattern_pmf(q0_m, ev_c0)
            s1 = score_pattern_pmf(q1_m, ev_c1)
            sol = dapoa_solve_full(
                q1=q1_m,
                q0=q0_m,
                costs=costs,
                omega=st_p.omega,
                objective="J",
                alpha=st_p.alpha,
                beta=st_p.beta,
                ell_m=st_p.ell_m,
                ell_b=st_p.ell_b,
            )
            if sol.status == "OPTIMAL" and sol.policy is not None:
                ev_m = sol.policy.evaluate_metrics(q1_ev, q0_ev, costs, st_p.omega, st_p.ell_m, st_p.ell_b)
                j_ev = float(ev_m.J)
                m_ev = float(ev_m.M)
                b_ev = float(ev_m.B)
                feas = is_feasible_eval(ev_m, st_p)
            else:
                j_ev = m_ev = b_ev = np.nan
                feas = False

            rows.append(
                {
                    "split_rep": rep,
                    "estimator": name,
                    "mean_logloss": 0.5 * (s0["log_loss"] + s1["log_loss"]),
                    "mean_brier": 0.5 * (s0["brier_score"] + s1["brier_score"]),
                    "mean_tv": 0.5 * (s0["tv_distance"] + s1["tv_distance"]),
                    "unseen_zeros_total": int(s0["unseen_zero_events"] + s1["unseen_zero_events"]),
                    "s01_eval_M": m_ev,
                    "s01_eval_B": b_ev,
                    "s01_eval_J": j_ev,
                    "s01_eval_feasible": feas,
                }
            )

    df = pd.DataFrame(rows)
    print(f"[Part 3: 20 User Splits] {len(df)} rows finished in {time.perf_counter() - t0:.2f}s", flush=True)
    return df


def render_extension_a_figure(
    synth_df: pd.DataFrame,
    canon_df: pd.DataFrame,
    splits_df: pd.DataFrame,
) -> None:
    """Create 4-panel Extension A synthesis figure (300 dpi)."""
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), constrained_layout=True)

    palette = {
        "independence": ("#E45756", "--", "o", "Independence"),
        "gaussian_copula": ("#4C78A8", "-", "s", "Gaussian Copula"),
        "direct_empirical": ("#72B7B2", ":", "^", "Direct Empirical"),
        "dirichlet_0.5": ("#F58518", "-.", "D", "Dirichlet(0.5)"),
        "eb_indep_cv": ("#54A24B", "-", "*", "EB-Indep(CV)"),
    }

    # --- Panel A: Synthetic Bias-Variance Crossover (S5 Clayton misspecified vs S1 Gaussian) ---
    ax = axes[0, 0]
    s5_g = synth_df[synth_df["scenario"] == "S5"].groupby(["estimator", "N_per_class"], as_index=False)["mean_tv"].mean()
    s1_g = synth_df[synth_df["scenario"] == "S1"].groupby(["estimator", "N_per_class"], as_index=False)["mean_tv"].mean()
    for est_k, (col, ls, mk, lbl) in palette.items():
        sub = s5_g[s5_g["estimator"] == est_k].sort_values("N_per_class")
        ax.plot(sub["N_per_class"], sub["mean_tv"], color=col, linestyle=ls, marker=mk, markersize=6, linewidth=2.0, label=f"{lbl} (S5 Clayton)")
    sub_s1_g = s1_g[s1_g["estimator"] == "gaussian_copula"].sort_values("N_per_class")
    ax.plot(sub_s1_g["N_per_class"], sub_s1_g["mean_tv"], color="#2B4C7E", linestyle=":", marker="x", linewidth=1.6, label="Gaussian on S1 (Well-spec)")
    ax.set_xscale("log")
    ax.set_xticks([100, 250, 500, 1000, 2000])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Calibration Sample Size N per Class (log scale)")
    ax.set_ylabel("Mean Total Variation Distance vs. True PMF")
    ax.set_title("A. Synthetic Bias-Variance Crossover (True Clayton S5 vs. S1)")
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(loc="upper right", fontsize=7.5, frameon=True)

    # --- Panel B: Synthetic S5 Downstream Eq. (4.1) Alpha Violation Rate vs N ---
    ax = axes[0, 1]
    s5_v = synth_df[synth_df["scenario"] == "S5"].groupby(["estimator", "N_per_class"], as_index=False)["true_violates_alpha"].mean()
    for est_k, (col, ls, mk, lbl) in palette.items():
        sub = s5_v[s5_v["estimator"] == est_k].sort_values("N_per_class")
        ax.plot(sub["N_per_class"], 100.0 * sub["true_violates_alpha"], color=col, linestyle=ls, marker=mk, markersize=6, linewidth=2.0, label=lbl)
    ax.set_xscale("log")
    ax.set_xticks([100, 250, 500, 1000, 2000])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Calibration Sample Size N per Class (log scale)")
    ax.set_ylabel("True Miss-Constraint Violation Rate P(M > 0.05) (%)")
    ax.set_ylim(-3, 105)
    ax.set_title("B. True Eq. (4.1) Violation Rate Under S5 (Clayton)")
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(loc="upper right", fontsize=7.8, frameon=True)

    # --- Panel C: Real-Data 20-Split Held-Out Log Loss vs Brier (Canonical Highlighted) ---
    ax = axes[1, 0]
    order_c = ["independence", "gaussian_tetrachoric", "direct_empirical", "dirichlet_0.1", "dirichlet_0.5", "dirichlet_1", "dirichlet_cv", "eb_indep_cv"]
    # Aggregate 20-split log loss & unseen zeros
    sp_agg = splits_df.groupby("estimator", as_index=False).agg(
        ll_mean=("mean_logloss", "mean"),
        ll_sd=("mean_logloss", "std"),
        tv_mean=("mean_tv", "mean"),
        zeros_mean=("unseen_zeros_total", "mean"),
    )
    # Match canonical names carefully in splits
    avail = [e for e in ["independence", "gaussian_tetrachoric", "direct_empirical", "dirichlet_0.1", "dirichlet_0.5", "dirichlet_1", "dirichlet_cv", "eb_indep_cv"] if e in set(sp_agg["estimator"])]
    sp_idx = sp_agg.set_index("estimator").loc[avail]
    lbl_map = {
        "independence": "Indep.",
        "gaussian_tetrachoric": "Gauss\n(Tetr.)",
        "direct_empirical": "Direct\nEmp.",
        "dirichlet_0.1": "Dir\n(0.1)",
        "dirichlet_0.5": "Dir\n(0.5)",
        "dirichlet_1": "Dir\n(1.0)",
        "dirichlet_cv": "Dir\n(CV)",
        "eb_indep_cv": "EB-Ind\n(CV)",
    }
    xc = np.arange(len(avail))
    bars = ax.bar(xc, sp_idx["ll_mean"], yerr=sp_idx["ll_sd"], capsize=3, color=["#E45756", "#4C78A8", "#72B7B2", "#F58518", "#F58518", "#F58518", "#B279A2", "#54A24B"][: len(avail)], alpha=0.9)
    for i, val in enumerate(sp_idx["ll_mean"]):
        z = float(sp_idx["zeros_mean"].iloc[i])
        ax.text(i, val + float(sp_idx["ll_sd"].iloc[i]) + 0.04, f"{val:.2f}\n(z={z:.1f})", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl_map[k] for k in avail])
    ax.set_ylabel("Held-Out Mean Cross-Entropy (Log Loss)")
    ax.set_ylim(0, max(sp_idx["ll_mean"] + sp_idx["ll_sd"]) + 0.45)
    ax.set_title("C. Real Data (20 User Splits): Zero-Cell Spike vs. Smoothing")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # --- Panel D: Canonical 37-Setting Held-Out Feasibility vs MAE(J) (Zoomed Window) ---
    ax = axes[1, 1]
    label_offsets = {
        "eb_indep_cv": (0.012, 0.12),
        "gaussian": (-0.015, -0.58),
        "student_t": (0.014, -0.35),
        "eb_gauss_cv": (-0.065, 0.45),
        "independence": (0.014, -0.10),
        "clayton": (0.012, 0.12),
        "direct_empirical": (0.012, -0.10),
        "dirichlet_cv": (-0.025, 0.45),
        "dirichlet_0.05": (0.014, -0.15),
        "dirichlet_0.1": (-0.045, 0.35),
    }
    outliers: list[str] = []
    for _, row in canon_df.iterrows():
        name = str(row["estimator"])
        x_mae = float(row["mae_J_29"])
        y_feas = float(row["eval_feasible_of37"])
        if x_mae > 0.65:
            outliers.append(f"{name.replace('_', '-')}: MAE={x_mae:.2f}, {int(y_feas)}/37 feas")
            continue
        color = "#54A24B" if "eb_" in name else ("#F58518" if "dirichlet" in name else ("#72B7B2" if "direct" in name else ("#4C78A8" if name in ("gaussian", "student_t", "clayton") else "#E45756")))
        ax.scatter(x_mae, y_feas, s=95, color=color, edgecolors="black", linewidths=0.7, zorder=4)
        dx, dy = label_offsets.get(name, (0.01, 0.15))
        ax.annotate(
            name.replace("_", "-"),
            xy=(x_mae, y_feas),
            xytext=(x_mae + dx, y_feas + dy),
            fontsize=7.6,
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6) if abs(dx) > 0.03 or abs(dy) > 0.35 else None,
        )

    ax.set_xlabel("Mean Absolute Forecast Error MAE(J) Across 29 O=J Settings (lower is better)")
    ax.set_ylabel("Held-Out Constraint Feasibility (out of 37 settings)")
    ax.set_xlim(0.08, 0.66)
    ax.set_ylim(26.8, 34.4)
    ax.set_title("D. Canonical Real Data: Forecast Accuracy vs. Held-Out Feasibility")
    ax.grid(True, alpha=0.25, linestyle="--")
    if outliers:
        ax.text(
            0.97,
            0.05,
            "Over-smoothed outliers (off-axis):\n" + "\n".join(outliers),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.3,
            bbox=dict(boxstyle="round,pad=0.3", fc="#FFF5F0", ec="#E0A080"),
        )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT, dpi=300)
    plt.close(fig)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run Extension A experiments or re-render figure.")
    parser.add_argument("--plot-only", action="store_true", help="Re-render figure from saved CSVs.")
    args = parser.parse_args()

    if args.plot_only:
        synth_df = pd.read_csv(SYNTH_CSV)
        canon_df = pd.read_csv(EXT_A_CSV)
        splits_df = pd.read_csv(SPLITS20_CSV)
        render_extension_a_figure(synth_df, canon_df, splits_df)
        print(f"Re-rendered figure: {FIG_OUT}")
        return

    synth_df = run_synthetic_crossover(n_reps=15)
    canon_df, cv_params = run_canonical_real_eval()
    splits_df = run_20_user_splits(n_splits=20)

    REAL_DIR.mkdir(parents=True, exist_ok=True)
    synth_df.to_csv(SYNTH_CSV, index=False)
    canon_df.to_csv(EXT_A_CSV, index=False)
    splits_df.to_csv(SPLITS20_CSV, index=False)

    render_extension_a_figure(synth_df, canon_df, splits_df)

    # Print clean summary tables
    print("\n=== Synthetic Crossover Summary (TV Distance & S5 Violation Rate) ===")
    syn_tab = synth_df.groupby(["scenario", "estimator", "N_per_class"], as_index=False).agg(
        mean_kl=("mean_kl", "mean"),
        mean_tv=("mean_tv", "mean"),
        mean_regret=("true_regret_J", "mean"),
        viol_alpha=("true_violates_alpha", "mean"),
    )
    print(syn_tab[syn_tab["estimator"].isin(["independence", "gaussian_copula", "direct_empirical", "dirichlet_0.5", "dirichlet_cv", "eb_indep_cv"])].to_string(index=False))

    print("\n=== Canonical Real-Data Evaluation (extension_A_results.csv) ===")
    print(canon_df.to_string(index=False))

    print("\n=== 20 Repeated User-Level Splits Summary ===")
    sp_sum = splits_df.groupby("estimator", as_index=False).agg(
        logloss_mean=("mean_logloss", "mean"),
        logloss_sd=("mean_logloss", "std"),
        brier_mean=("mean_brier", "mean"),
        tv_mean=("mean_tv", "mean"),
        zeros_mean=("unseen_zeros_total", "mean"),
        s01_J_mean=("s01_eval_J", "mean"),
        s01_feas_rate=("s01_eval_feasible", "mean"),
    )
    print(sp_sum.to_string(index=False))
    print(f"\nExported: {SYNTH_CSV}, {EXT_A_CSV}, {SPLITS20_CSV}, {FIG_OUT}")


if __name__ == "__main__":
    main()
