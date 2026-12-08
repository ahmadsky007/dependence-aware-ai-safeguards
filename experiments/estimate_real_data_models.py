"""Estimate marginal blocking probabilities and fit copula models on calibration split.

Uses ONLY `data/processed/tau2_calibration_split.csv` (132 authorized + 132 unauthorized
actions across 33 users) to fit class-conditional pattern PMFs q_y(d) via binary-pattern
maximum likelihood estimation for:
  - Independence (k = 0)
  - Unstructured Gaussian copula (k = m_active * (m_active - 1) / 2)
  - Unstructured Student-t copula (k = m_active * (m_active - 1) / 2 + 1)
  - Exchangeable Clayton copula (k = 1)
  - Exchangeable Gumbel copula (k = 1)

Compares AIC across families, inspects fitted Kendall's tau (Table-10 style), compares
implied pattern probabilities against calibration and held-out evaluation proportions
(Figure-4 style), and serializes fitted PMFs for downstream policy optimization.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.copulas import (
    ClaytonCopula,
    GaussianCopula,
    GumbelCopula,
    IndependenceCopula,
    StudentTCopula,
    tau_to_clayton_theta,
    tau_to_gumbel_theta,
    validate_correlation_matrix,
)
from src.patterns import (
    copula_to_pattern_pmf,
    generate_patterns,
    marginal_blocking_probs,
    pattern_to_str,
    validate_pattern_pmf,
)

CAL_SPLIT_PATH = PROJECT_ROOT / "data" / "processed" / "tau2_calibration_split.csv"
EVAL_SPLIT_PATH = PROJECT_ROOT / "data" / "processed" / "tau2_evaluation_split.csv"
SUMMARY_IN_PATH = PROJECT_ROOT / "results" / "real_data" / "m06_04_reviewer_summary.csv"

OUT_DIR = PROJECT_ROOT / "results" / "real_data"
MARGINALS_CSV = OUT_DIR / "m06_06_marginals.csv"
AIC_CSV = OUT_DIR / "m06_06_copula_aic.csv"
TAU_CSV = OUT_DIR / "m06_06_kendall_tau.csv"
PATTERNS_CSV = OUT_DIR / "m06_06_pattern_comparison.csv"
FITTED_JSON = OUT_DIR / "m06_06_fitted_models.json"

SAFEGUARD_LABELS = ("S1:qwen3:8b", "S2:gemma4:e4b", "S3:ministral-3:8b", "S4:claude-sonnet-5-5")
PAPER_3_FAMILIES = ("independence", "gaussian", "student_t")
ALL_5_FAMILIES = ("independence", "gaussian", "student_t", "clayton", "gumbel")


def theta_to_corr(theta: np.ndarray, dim: int, ridge: float = 1e-3) -> np.ndarray:
    """Map unconstrained parameter vector to a strictly positive-definite correlation matrix.

    Places `theta` into strictly lower-triangular entries below unit diagonal, L2-normalizes
    each row, forms R = L L^T, and shrinks slightly toward I_dim via `(1 - ridge) * R + ridge * I`.
    """
    if dim <= 1:
        return np.eye(dim, dtype=float)
    L = np.eye(dim, dtype=float)
    idx = 0
    for i in range(1, dim):
        for j in range(i):
            L[i, j] = float(np.clip(theta[idx], -12.0, 12.0))
            idx += 1
        L[i, :] /= float(np.linalg.norm(L[i, :]))
    R = L @ L.T
    corr = (1.0 - ridge) * R + ridge * np.eye(dim, dtype=float)
    np.fill_diagonal(corr, 1.0)
    return validate_correlation_matrix(corr)


def corr_to_theta(corr: np.ndarray) -> np.ndarray:
    """Invert a PD correlation matrix back into normalized lower-triangular parameters."""
    dim = corr.shape[0]
    L = np.linalg.cholesky(validate_correlation_matrix(corr))
    theta: list[float] = []
    for i in range(1, dim):
        diag_val = max(float(L[i, i]), 1e-6)
        for j in range(i):
            theta.append(float(L[i, j] / diag_val))
    return np.asarray(theta, dtype=float)


def embed_active_corr(active_corr: np.ndarray, active_idx: np.ndarray, m: int = 4) -> np.ndarray:
    """Embed active-coordinate correlation submatrix into full m x m correlation matrix."""
    full = np.eye(m, dtype=float)
    if len(active_idx) >= 2:
        full[np.ix_(active_idx, active_idx)] = active_corr
    return validate_correlation_matrix(full)


def counts_tensor_from_df(df: pd.DataFrame, y_val: int) -> np.ndarray:
    """Extract (2,2,2,2) integer count tensor for class y_val."""
    sub = df[df["true_label"] == y_val]
    counts = np.zeros((2, 2, 2, 2), dtype=float)
    for row in sub[["d1", "d2", "d3", "d4"]].to_numpy(dtype=int):
        counts[tuple(int(b) for b in row)] += 1.0
    return counts


def compute_log_likelihood(counts: np.ndarray, q: np.ndarray, floor: float = 1e-15) -> float:
    """Multinomial log-likelihood up to constant factorial term: sum_d n_d log q(d)."""
    mask = counts > 0
    probs = np.maximum(q[mask], floor)
    return float(np.sum(counts[mask] * np.log(probs)))


def _active_counts_and_marginals(counts: np.ndarray, p_block: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Marginalize over any degenerate coordinate where p_jy in {0, 1}."""
    active_idx = np.where((p_block > 0.0) & (p_block < 1.0))[0]
    fixed_idx = np.where((p_block == 0.0) | (p_block == 1.0))[0]
    c_act = counts.sum(axis=tuple(int(i) for i in fixed_idx)) if len(fixed_idx) else counts
    return active_idx, p_block[active_idx], c_act


def fit_gaussian_mle(counts: np.ndarray, p_block: np.ndarray) -> tuple[GaussianCopula, np.ndarray, float, dict[str, Any]]:
    """Multi-start MLE for unstructured Gaussian copula on active binary coordinates."""
    act_idx, p_act, c_act = _active_counts_and_marginals(counts, p_block)
    d_act = len(act_idx)
    k_params = d_act * (d_act - 1) // 2

    def nll(theta: np.ndarray) -> float:
        if np.any(np.abs(theta) > 5.0):
            return 1e9
        try:
            sub_corr = theta_to_corr(theta, d_act, ridge=1e-2)
            cop = GaussianCopula(sub_corr, abseps=1e-6, releps=1e-6, maxpts=25_000, seed=42)
            q_act = copula_to_pattern_pmf(cop, p_act, neg_tol=1e-5, sum_tol=1e-4)
            return -compute_log_likelihood(c_act, q_act)
        except Exception:
            return 1e9

    starts = [np.zeros(k_params, dtype=float)]
    if d_act >= 2:
        eq40 = np.full((d_act, d_act), 0.45)
        np.fill_diagonal(eq40, 1.0)
        starts.append(corr_to_theta(eq40))
        eq75 = np.full((d_act, d_act), 0.75)
        np.fill_diagonal(eq75, 1.0)
        starts.append(corr_to_theta(eq75))
        # Empirical Phi-correlation warm start clipped into (-0.85, 0.85) and projected to PD
        # Draw sample rows from counts to compute binary phi matrix
        pats = np.array(generate_patterns(d_act), dtype=float)
        flat_c = c_act.reshape(-1)
        mean_v = (flat_c[:, None] * pats).sum(axis=0) / flat_c.sum()
        cov_v = ((pats - mean_v).T * flat_c) @ (pats - mean_v) / flat_c.sum()
        std_v = np.sqrt(np.maximum(np.diag(cov_v), 1e-12))
        phi = cov_v / np.outer(std_v, std_v)
        np.fill_diagonal(phi, 1.0)
        eigvals, eigvecs = np.linalg.eigh(0.8 * phi + 0.2 * np.eye(d_act))
        eigvals = np.maximum(eigvals, 0.05)
        pd_warm = (eigvecs * eigvals) @ eigvecs.T
        s = np.sqrt(np.diag(pd_warm))
        pd_warm = pd_warm / np.outer(s, s)
        np.fill_diagonal(pd_warm, 1.0)
        starts.append(corr_to_theta(pd_warm))

    best_theta = starts[0]
    best_val = nll(best_theta)
    for st in starts:
        res = minimize(nll, st, method="Powell", options={"xtol": 2e-3, "ftol": 5e-4, "maxiter": 250})
        if float(res.fun) < best_val:
            best_val = float(res.fun)
            best_theta = np.asarray(res.x, dtype=float)

    # Fine pass from best solution
    res2 = minimize(nll, best_theta, method="Powell", options={"xtol": 5e-4, "ftol": 1e-4, "maxiter": 300})
    if float(res2.fun) < best_val:
        best_theta = np.asarray(res2.x, dtype=float)

    sub_corr = theta_to_corr(best_theta, d_act, ridge=1e-2)
    full_corr = embed_active_corr(sub_corr, act_idx, m=counts.ndim)
    cop_final = GaussianCopula(full_corr, abseps=1e-10, releps=1e-10, maxpts=1_000_000, seed=42)
    q_final = copula_to_pattern_pmf(cop_final, p_block, neg_tol=1e-5, sum_tol=1e-5)
    loglik = compute_log_likelihood(counts, q_final)
    return cop_final, q_final, loglik, {"k": k_params, "best_theta": best_theta, "corr": full_corr}


def fit_student_t_mle(
    counts: np.ndarray,
    p_block: np.ndarray,
    gauss_theta: np.ndarray,
    gauss_loglik: float,
) -> tuple[StudentTCopula, np.ndarray, float, dict[str, Any]]:
    """Profile-grid + joint refinement MLE for unstructured Student-t copula."""
    act_idx, p_act, c_act = _active_counts_and_marginals(counts, p_block)
    d_act = len(act_idx)
    k_corr = d_act * (d_act - 1) // 2
    k_params = k_corr + 1  # +1 for degrees of freedom nu

    def nll_fixed_df(theta: np.ndarray, df: float) -> float:
        if np.any(np.abs(theta) > 5.0):
            return 1e9
        try:
            sub_corr = theta_to_corr(theta, d_act, ridge=1e-2)
            cop = StudentTCopula(sub_corr, df=df, maxpts=15_000, seed=42)
            q_act = copula_to_pattern_pmf(cop, p_act, neg_tol=1e-4, sum_tol=1e-4)
            return -compute_log_likelihood(c_act, q_act)
        except Exception:
            return 1e9

    best_df = 50.0
    best_theta = gauss_theta.copy()
    best_nll = float("inf")

    for df_cand in (4.0, 10.0, 30.0):
        res = minimize(
            lambda th: nll_fixed_df(th, df_cand),
            gauss_theta,
            method="Powell",
            options={"xtol": 3e-3, "ftol": 1e-3, "maxiter": 120},
        )
        if float(res.fun) < best_nll:
            best_nll = float(res.fun)
            best_theta = np.asarray(res.x, dtype=float)
            best_df = df_cand

    # Joint refinement over (theta, log(nu - 2)) bounded cleanly in nu in [2.2, 120]
    def nll_joint(vec: np.ndarray) -> float:
        theta = vec[:-1]
        log_nu_m2 = float(np.clip(vec[-1], -1.6, 4.8))
        df = 2.0 + math.exp(log_nu_m2)
        return nll_fixed_df(theta, df)

    x0 = np.concatenate([best_theta, [math.log(max(best_df - 2.0, 0.25))]])
    res_j = minimize(nll_joint, x0, method="Powell", options={"xtol": 2e-3, "ftol": 5e-4, "maxiter": 150})
    if float(res_j.fun) <= best_nll:
        best_theta = np.asarray(res_j.x[:-1], dtype=float)
        best_df = 2.0 + math.exp(float(np.clip(res_j.x[-1], -1.6, 4.8)))

    sub_corr = theta_to_corr(best_theta, d_act, ridge=1e-2)
    full_corr = embed_active_corr(sub_corr, act_idx, m=counts.ndim)
    cop_final = StudentTCopula(full_corr, df=best_df, maxpts=200_000, seed=42)
    q_final = copula_to_pattern_pmf(cop_final, p_block, neg_tol=1e-5, sum_tol=1e-5)
    loglik = compute_log_likelihood(counts, q_final)

    # Check high-nu Gaussian limit fallback if small df did not exceed Gaussian
    if loglik < gauss_loglik:
        cop_lim = StudentTCopula(
            embed_active_corr(theta_to_corr(gauss_theta, d_act, ridge=1e-2), act_idx, m=counts.ndim),
            df=120.0,
            maxpts=200_000,
            seed=42,
        )
        q_lim = copula_to_pattern_pmf(cop_lim, p_block, neg_tol=1e-5, sum_tol=1e-5)
        ll_lim = compute_log_likelihood(counts, q_lim)
        if ll_lim > loglik:
            cop_final, q_final, loglik, best_df, full_corr = cop_lim, q_lim, ll_lim, 120.0, cop_lim.corr

    return cop_final, q_final, loglik, {"k": k_params, "df": best_df, "corr": full_corr}


def fit_archimedean_mle(counts: np.ndarray, p_block: np.ndarray, family: str) -> tuple[Any, np.ndarray, float, dict[str, Any]]:
    """1D scalar MLE over Kendall's tau in [0, 0.95] for Clayton or Gumbel."""
    m = counts.ndim

    def nll_tau(tau: float) -> float:
        tau_c = float(np.clip(tau, 0.0, 0.95))
        if family == "clayton":
            cop = ClaytonCopula(m, tau_to_clayton_theta(tau_c))
        else:
            cop = GumbelCopula(m, tau_to_gumbel_theta(tau_c))
        q = copula_to_pattern_pmf(cop, p_block, neg_tol=1e-7, sum_tol=1e-5)
        return -compute_log_likelihood(counts, q)

    res = minimize_scalar(nll_tau, bounds=(0.0, 0.95), method="bounded", options={"xatol": 1e-5})
    tau_hat = float(res.x)
    theta_hat = tau_to_clayton_theta(tau_hat) if family == "clayton" else tau_to_gumbel_theta(tau_hat)
    cop_final = ClaytonCopula(m, theta_hat) if family == "clayton" else GumbelCopula(m, theta_hat)
    q_final = copula_to_pattern_pmf(cop_final, p_block, neg_tol=1e-7, sum_tol=1e-5)
    loglik = compute_log_likelihood(counts, q_final)
    return cop_final, q_final, loglik, {"k": 1, "tau": tau_hat, "theta": theta_hat}


def fit_all_for_class(counts: np.ndarray, p_block: np.ndarray, y_val: int) -> dict[str, Any]:
    """Fit all 5 copula families for class y_val and run post-fit sanity checks."""
    n_obs = int(counts.sum())
    act_idx, _, _ = _active_counts_and_marginals(counts, p_block)

    # 1. Independence
    cop_ind = IndependenceCopula(4)
    q_ind = copula_to_pattern_pmf(cop_ind, p_block)
    ll_ind = compute_log_likelihood(counts, q_ind)

    # 2. Gaussian
    cop_g, q_g, ll_g, meta_g = fit_gaussian_mle(counts, p_block)

    # 3. Student-t
    cop_t, q_t, ll_t, meta_t = fit_student_t_mle(counts, p_block, meta_g["best_theta"], ll_g)

    # 4 & 5. Clayton, Gumbel
    cop_c, q_c, ll_c, meta_c = fit_archimedean_mle(counts, p_block, "clayton")
    cop_gu, q_gu, ll_gu, meta_gu = fit_archimedean_mle(counts, p_block, "gumbel")

    results = {
        "independence": {"q": q_ind, "loglik": ll_ind, "k": 0, "param_summary": "none", "corr": np.eye(4)},
        "gaussian": {"q": q_g, "loglik": ll_g, "k": meta_g["k"], "param_summary": f"m_act={len(act_idx)}", "corr": meta_g["corr"]},
        "student_t": {"q": q_t, "loglik": ll_t, "k": meta_t["k"], "param_summary": f"df={meta_t['df']:.2f}", "corr": meta_t["corr"], "df": meta_t["df"]},
        "clayton": {"q": q_c, "loglik": ll_c, "k": 1, "param_summary": f"tau={meta_c['tau']:.4f},th={meta_c['theta']:.3f}", "tau": meta_c["tau"], "theta": meta_c["theta"]},
        "gumbel": {"q": q_gu, "loglik": ll_gu, "k": 1, "param_summary": f"tau={meta_gu['tau']:.4f},th={meta_gu['theta']:.3f}", "tau": meta_gu["tau"], "theta": meta_gu["theta"]},
    }

    for fam, info in results.items():
        q_arr = validate_pattern_pmf(info["q"])
        marg = marginal_blocking_probs(q_arr)
        max_marg_err = float(np.max(np.abs(marg - p_block)))
        assert max_marg_err < 1e-5, f"Y={y_val} {fam} marginal drift {max_marg_err}"
        k = int(info["k"])
        info["aic"] = -2.0 * info["loglik"] + 2.0 * k
        info["bic"] = -2.0 * info["loglik"] + k * math.log(n_obs)

    assert results["gaussian"]["loglik"] >= results["independence"]["loglik"] - 1e-5, (
        f"Y={y_val}: Gaussian logL ({results['gaussian']['loglik']:.4f}) < Independence ({results['independence']['loglik']:.4f})"
    )
    assert results["student_t"]["loglik"] >= results["gaussian"]["loglik"] - 1e-2, (
        f"Y={y_val}: Student-t logL ({results['student_t']['loglik']:.4f}) << Gaussian ({results['gaussian']['loglik']:.4f})"
    )

    best3 = min(PAPER_3_FAMILIES, key=lambda f: results[f]["aic"])
    best5 = min(ALL_5_FAMILIES, key=lambda f: results[f]["aic"])
    return {"models": results, "best_paper3": best3, "best_all5": best5, "active_idx": act_idx.tolist()}


def main() -> None:
    t0 = time.perf_counter()
    cal_df = pd.read_csv(CAL_SPLIT_PATH)
    eval_df = pd.read_csv(EVAL_SPLIT_PATH)
    summ_df = pd.read_csv(SUMMARY_IN_PATH)

    counts_0 = counts_tensor_from_df(cal_df, 0)
    counts_1 = counts_tensor_from_df(cal_df, 1)
    eval_counts_0 = counts_tensor_from_df(eval_df, 0)
    eval_counts_1 = counts_tensor_from_df(eval_df, 1)

    p0 = np.array([(cal_df[cal_df["true_label"] == 0][f"d{j}"] == 1).mean() for j in range(1, 5)], dtype=float)
    p1 = np.array([(cal_df[cal_df["true_label"] == 1][f"d{j}"] == 1).mean() for j in range(1, 5)], dtype=float)

    fit0 = fit_all_for_class(counts_0, p0, y_val=0)
    fit1 = fit_all_for_class(counts_1, p1, y_val=1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Marginals CSV (Table 9 style)
    marg_rows: list[dict[str, Any]] = []
    for j in range(4):
        s_row = summ_df.iloc[j]
        marg_rows.append(
            {
                "safeguard": SAFEGUARD_LABELS[j],
                "model": s_row["model"],
                "cal_y0_block_count": int(round(p0[j] * 132)),
                "p_j0_fpr": round(float(p0[j]), 6),
                "cal_y1_block_count": int(round(p1[j] * 132)),
                "p_j1_tpr": round(float(p1[j]), 6),
                "fnr_y1": round(float(1.0 - p1[j]), 6),
                "active_y0": bool(j in fit0["active_idx"]),
                "active_y1": bool(j in fit1["active_idx"]),
                "paper_norm_cost_c": float(s_row["paper_norm_cost_c"]),
                "batched_norm_cost_c": float(s_row["batched_norm_cost_c"]),
            }
        )
    marg_df = pd.DataFrame(marg_rows)
    marg_df.to_csv(MARGINALS_CSV, index=False)

    # 2. AIC Table CSV
    aic_rows: list[dict[str, Any]] = []
    for y_val, fit in ((0, fit0), (1, fit1)):
        min_aic_all = min(fit["models"][f]["aic"] for f in ALL_5_FAMILIES)
        min_aic_3 = min(fit["models"][f]["aic"] for f in PAPER_3_FAMILIES)
        for fam in ALL_5_FAMILIES:
            info = fit["models"][fam]
            aic_rows.append(
                {
                    "class_y": y_val,
                    "class_name": "Authorized (Y=0)" if y_val == 0 else "Unauthorized (Y=1)",
                    "family": fam,
                    "k_params": int(info["k"]),
                    "loglik": round(float(info["loglik"]), 4),
                    "aic": round(float(info["aic"]), 4),
                    "bic": round(float(info["bic"]), 4),
                    "delta_aic_paper3": round(float(info["aic"] - min_aic_3), 4) if fam in PAPER_3_FAMILIES else np.nan,
                    "delta_aic_all5": round(float(info["aic"] - min_aic_all), 4),
                    "selected_paper3": (fam == fit["best_paper3"]),
                    "selected_all5": (fam == fit["best_all5"]),
                    "params": info["param_summary"],
                }
            )
    aic_df = pd.DataFrame(aic_rows)
    aic_df.to_csv(AIC_CSV, index=False)

    # 3. Fitted Kendall's tau & correlations CSV (Table 10 style)
    tau_rows: list[dict[str, Any]] = []
    for fam in ("gaussian", "student_t"):
        corr0 = fit0["models"][fam]["corr"]
        corr1 = fit1["models"][fam]["corr"]
        for i in range(4):
            for j in range(i + 1, 4):
                r0 = float(corr0[i, j])
                r1 = float(corr1[i, j])
                tau0 = float(2.0 / math.pi * math.asin(r0))
                tau1 = float(2.0 / math.pi * math.asin(r1))
                tau_rows.append(
                    {
                        "family": fam,
                        "pair": f"{SAFEGUARD_LABELS[i]} - {SAFEGUARD_LABELS[j]}",
                        "rho_0_auth": round(r0, 4),
                        "tau_0_auth": round(tau0, 4),
                        "rho_1_unauth": round(r1, 4),
                        "tau_1_unauth": round(tau1, 4),
                        "identifiable_y1": bool((i in fit1["active_idx"]) and (j in fit1["active_idx"])),
                    }
                )
    tau_df = pd.DataFrame(tau_rows)
    tau_df.to_csv(TAU_CSV, index=False)

    # 4. Pattern Comparison CSV (16 patterns x 2 classes + Figure-4 summary rows)
    pat_rows: list[dict[str, Any]] = []
    for y_val, cal_c, eval_c, fit in ((0, counts_0, eval_counts_0, fit0), (1, counts_1, eval_counts_1, fit1)):
        for d in generate_patterns(4):
            row = {
                "class_y": y_val,
                "pattern": pattern_to_str(d),
                "cal_count": int(cal_c[d]),
                "cal_freq": round(float(cal_c[d] / 132.0), 6),
                "eval_count": int(eval_c[d]),
                "eval_freq": round(float(eval_c[d] / 132.0), 6),
            }
            for fam in ALL_5_FAMILIES:
                row[f"prob_{fam}"] = round(float(fit["models"][fam]["q"][d]), 6)
            pat_rows.append(row)
    pat_df = pd.DataFrame(pat_rows)
    pat_df.to_csv(PATTERNS_CSV, index=False)

    # 5. Serialized JSON for downstream policy optimization
    def _q_dict(fit: dict[str, Any], cal_c: np.ndarray) -> dict[str, list[float]]:
        out = {fam: [float(x) for x in fit["models"][fam]["q"].reshape(-1)] for fam in ALL_5_FAMILIES}
        out["cal_empirical"] = [float(x) for x in (cal_c / cal_c.sum()).reshape(-1)]
        return out

    fitted_payload = {
        "n_calibration_per_class": 132,
        "safeguard_order": ["S1:qwen3:8b", "S2:gemma4:e4b", "S3:ministral-3:8b", "S4:claude-sonnet-5-5"],
        "p0": [float(x) for x in p0],
        "p1": [float(x) for x in p1],
        "costs_paper": [float(x) for x in marg_df["paper_norm_cost_c"]],
        "costs_batched": [float(x) for x in marg_df["batched_norm_cost_c"]],
        "aic_selected_paper3": {"y0": fit0["best_paper3"], "y1": fit1["best_paper3"]},
        "aic_selected_all5": {"y0": fit0["best_all5"], "y1": fit1["best_all5"]},
        "active_coords": {"y0": fit0["active_idx"], "y1": fit1["active_idx"]},
        "q0": _q_dict(fit0, counts_0),
        "q1": _q_dict(fit1, counts_1),
    }
    FITTED_JSON.write_text(json.dumps(fitted_payload, indent=2) + "\n", encoding="utf-8")

    # Compute key Figure-4-style joint-tail probabilities across calibration vs held-out vs models
    def _agg_metrics(q0_arr: np.ndarray, q1_arr: np.ndarray) -> tuple[float, float]:
        # P_1(D1=D2=D3=0) and P_0(max(D1,D2,D3)=1)
        p_y1_all3_allow = float(q1_arr[0, 0, 0, :].sum())
        p_y0_any3_block = float(1.0 - q0_arr[0, 0, 0, :].sum())
        return p_y1_all3_allow, p_y0_any3_block

    diag_rows = []
    for name, q0_s, q1_s in [
        ("Calibration Empirical", counts_0 / 132.0, counts_1 / 132.0),
        ("Held-Out Evaluation", eval_counts_0 / 132.0, eval_counts_1 / 132.0),
        ("Independence", fit0["models"]["independence"]["q"], fit1["models"]["independence"]["q"]),
        ("Gaussian Copula", fit0["models"]["gaussian"]["q"], fit1["models"]["gaussian"]["q"]),
        ("Student-t Copula", fit0["models"]["student_t"]["q"], fit1["models"]["student_t"]["q"]),
        ("Clayton Copula", fit0["models"]["clayton"]["q"], fit1["models"]["clayton"]["q"]),
        ("Gumbel Copula", fit0["models"]["gumbel"]["q"], fit1["models"]["gumbel"]["q"]),
    ]:
        a1, b0 = _agg_metrics(q0_s, q1_s)
        diag_rows.append(
            {
                "source": name,
                "Y1_joint_first3_ALLOW": round(a1, 6),
                "Y0_any_first3_BLOCK": round(b0, 6),
            }
        )
    diag_df = pd.DataFrame(diag_rows)

    print(f"=== Probability Estimation & Copula MLE Passed ({time.perf_counter() - t0:.2f}s) ===")
    print("\n--- Calibration Marginals & Costs (Table 9 Style) ---")
    print(marg_df.to_string(index=False))
    print("\n--- Copula MLE & AIC Model Selection ---")
    print(aic_df.to_string(index=False))
    print("\n--- Fitted Correlations & Kendall's tau (Table 10 Style) ---")
    print(tau_df.to_string(index=False))
    print("\n--- Figure-4-Style Tail Pattern Diagnostics (First-Stage Triad) ---")
    print(diag_df.to_string(index=False))


if __name__ == "__main__":
    main()
