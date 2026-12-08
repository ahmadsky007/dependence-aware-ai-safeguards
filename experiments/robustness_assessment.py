"""Robustness assessment and stress-testing suite.

Performs three quantitative robustness evaluations around the Table 3 / Eq. (4.1)-(4.2)
safeguard design benchmark of Li, Xu, & Zhao (2026), ``arXiv:2611.00386v1``:

1. Cross-scenario global minimax robustness: searches all 27,388 policies in P_L union P_R
   simultaneously across S0-S7 (O = J, alpha = 0.05, beta = 0.10) to find policies
   feasible under all 8 dependence models and identify minimax-optimal and mean-optimal
   robust designs.
2. Finite-sample plug-in stress testing: simulates 100 multinomial calibration draws per
   (scenario, N) across N in {100, 250, 500, 1000, 2000} for S1, S4, S5, solving exact
   plug-in optimization on (q1_hat, q0_hat) and evaluating realized true-(q1, q0)
   miss/false-block violations and regret.
3. Theorem 3.2 modularity & monotonicity verification: classifies final-decision tensors
   G_pi and referral tensors r_pi via cross-differences and tracks M(tau), B(tau), K(tau)
   over symmetric Gaussian Kendall's tau in [0.00, 0.80] across 11 benchmark policies.

Exports:
- results/simulations/m05_05_minimax_robustness.csv
- results/simulations/m05_05_finite_sample.csv
- results/simulations/m05_05_modularity.csv
- results/simulations/robustness_results.csv
- results/figures/m05_05_robustness_assessment.png
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.copulas import GaussianCopula, equicorrelation_matrix, tau_to_elliptical_rho
from src.optimization import _routing_code_matrices, exhaustive_search_full
from src.patterns import copula_to_pattern_pmf, first_stage_and_reviewer_probs, generate_patterns
from src.policies import (
    LayeredPolicy,
    PolicyType,
    SelectiveVerificationPolicy,
    check_supermodularity,
    enumerate_layered_policies,
    enumerate_selective_pairs,
)
from src.simulation import (
    OperatingPointSpec,
    SafeguardPoolSpec,
    build_table_4_scenarios,
    compute_scenario_pmfs,
    paper_operating_point,
    paper_table_5_policies,
    table_3_pool,
)

SCENARIO_IDS = ("S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7")
FINITE_SAMPLE_SIZES = (100, 250, 500, 1000, 2000)
MODULARITY_TAU_GRID = tuple(float(x) for x in np.round(np.arange(0.0, 0.81, 0.05), 2))


def _warm_start_caches() -> None:
    """Pre-compute routing matrices for |F| in {1, 2, 3}."""
    for k in (1, 2, 3):
        _routing_code_matrices(k)


def _instantiate_selective(
    f_sorted: tuple[int, ...],
    reviewer: int,
    row_idx: int,
) -> SelectiveVerificationPolicy:
    """Instantiate SelectiveVerificationPolicy lazily from pair + routing code index."""
    pats = generate_patterns(len(f_sorted))
    x_a, x_b, _ = _routing_code_matrices(len(f_sorted))
    allow_s = frozenset(p for i, p in enumerate(pats) if x_a[row_idx, i] > 0.5)
    block_s = frozenset(p for i, p in enumerate(pats) if x_b[row_idx, i] > 0.5)
    refer_s = frozenset(pats) - allow_s - block_s
    return SelectiveVerificationPolicy(
        first_stage=f_sorted,
        reviewer=reviewer,
        allow_set=allow_s,
        block_set=block_s,
        refer_set=refer_s,
    )


def _summarize_policy_across_scenarios(
    name: str,
    policy: PolicyType,
    pmfs: dict[str, tuple[np.ndarray, np.ndarray]],
    oracle_j: dict[str, float],
    pool: SafeguardPoolSpec,
    op: OperatingPointSpec,
) -> dict[str, object]:
    """Evaluate a single policy across all 8 scenarios against constraints and oracle J*."""
    m_vals: list[float] = []
    b_vals: list[float] = []
    j_vals: list[float] = []
    regrets: list[float] = []
    feas_list: list[str] = []

    for scen_id in SCENARIO_IDS:
        q1, q0 = pmfs[scen_id]
        met = policy.evaluate_metrics(q1, q0, pool.costs, op.omega, op.ell_m, op.ell_b)
        m_vals.append(float(met.M))
        b_vals.append(float(met.B))
        j_vals.append(float(met.J))
        regrets.append(float(met.J - oracle_j[scen_id]))
        if met.M <= op.alpha + 1e-9 and met.B <= op.beta + 1e-9:
            feas_list.append(scen_id)

    return {
        "policy_name": name,
        "policy_label": policy.label(one_based=True),
        "scenarios_feasible": len(feas_list),
        "feasible_list": ", ".join(feas_list) if feas_list else "none",
        "worst_M": float(max(m_vals)),
        "worst_B": float(max(b_vals)),
        "worst_J": float(max(j_vals)),
        "mean_J": float(np.mean(j_vals)),
        "max_regret_vs_oracle_J": float(max(regrets)),
        "mean_regret_vs_oracle_J": float(np.mean(regrets)),
    }


def evaluate_cross_scenario_robustness(
    pmfs: dict[str, tuple[np.ndarray, np.ndarray]],
    pool: SafeguardPoolSpec,
    op: OperatingPointSpec,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Search all 27,388 policies for cross-scenario feasibility and minimax optimality."""
    m = pool.dim
    oracle_j: dict[str, float] = {}
    for scen_id in SCENARIO_IDS:
        q1, q0 = pmfs[scen_id]
        res = exhaustive_search_full(
            q1, q0, pool.costs, op.omega, objective="J",
            alpha=op.alpha, beta=op.beta, ell_m=op.ell_m, ell_b=op.ell_b,
        )
        assert res.metrics is not None
        oracle_j[scen_id] = float(res.metrics.J)

    m_blocks: list[np.ndarray] = []
    b_blocks: list[np.ndarray] = []
    j_blocks: list[np.ndarray] = []
    payloads: list[tuple[str, object]] = []

    # 1. Layered policies (64)
    layered = enumerate_layered_policies(m)
    m_lay = np.zeros((len(layered), len(SCENARIO_IDS)), dtype=float)
    b_lay = np.zeros((len(layered), len(SCENARIO_IDS)), dtype=float)
    j_lay = np.zeros((len(layered), len(SCENARIO_IDS)), dtype=float)
    for row_i, lay in enumerate(layered):
        for col_s, scen_id in enumerate(SCENARIO_IDS):
            q1, q0 = pmfs[scen_id]
            met = lay.evaluate_metrics(q1, q0, pool.costs, op.omega, op.ell_m, op.ell_b)
            m_lay[row_i, col_s] = met.M
            b_lay[row_i, col_s] = met.B
            j_lay[row_i, col_s] = met.J
        payloads.append(("layered", lay))
    m_blocks.append(m_lay)
    b_blocks.append(b_lay)
    j_blocks.append(j_lay)

    # 2. Selective policies vectorized (27,324)
    for raw_f, reviewer in enumerate_selective_pairs(m):
        f_sorted = tuple(sorted(raw_f))
        f_len = len(f_sorted)
        pats = generate_patterns(f_len)
        x_a, x_b, x_q = _routing_code_matrices(f_len)
        n_rules = x_a.shape[0]
        m_pair = np.zeros((n_rules, len(SCENARIO_IDS)), dtype=float)
        b_pair = np.zeros((n_rules, len(SCENARIO_IDS)), dtype=float)
        j_pair = np.zeros((n_rules, len(SCENARIO_IDS)), dtype=float)

        c_f = float(np.sum(pool.costs[list(f_sorted)]))
        c_h = float(pool.costs[reviewer])

        for col_s, scen_id in enumerate(SCENARIO_IDS):
            q1, q0 = pmfs[scen_id]
            s1, t1 = first_stage_and_reviewer_probs(q1, f_sorted, reviewer)
            s0, t0_p = first_stage_and_reviewer_probs(q0, f_sorted, reviewer)
            s1_v = np.array([s1[w] for w in pats], dtype=float)
            t1_v = np.array([t1[w] for w in pats], dtype=float)
            s0_v = np.array([s0[w] for w in pats], dtype=float)
            t0_v = np.array([t0_p[w] for w in pats], dtype=float)
            sbar_v = op.omega * s1_v + (1.0 - op.omega) * s0_v

            mv = x_a @ s1_v + x_q @ (s1_v - t1_v)
            bv = x_b @ s0_v + x_q @ t0_v
            kv = c_f + c_h * (x_q @ sbar_v)
            m_pair[:, col_s] = mv
            b_pair[:, col_s] = bv
            j_pair[:, col_s] = kv + op.omega * op.ell_m * mv + (1.0 - op.omega) * op.ell_b * bv

        m_blocks.append(m_pair)
        b_blocks.append(b_pair)
        j_blocks.append(j_pair)
        rev_int = int(reviewer)
        for r_idx in range(n_rules):
            payloads.append(("selective", (f_sorted, rev_int, r_idx)))

    m_mat = np.vstack(m_blocks)
    b_mat = np.vstack(b_blocks)
    j_mat = np.vstack(j_blocks)

    all8_mask = (m_mat <= op.alpha + 1e-9).all(axis=1) & (b_mat <= op.beta + 1e-9).all(axis=1)
    all8_idx = np.flatnonzero(all8_mask)
    if all8_idx.size == 0:
        raise RuntimeError("No policy feasible across all 8 scenarios simultaneously.")

    worst_j_all8 = np.max(j_mat[all8_idx], axis=1)
    mean_j_all8 = np.mean(j_mat[all8_idx], axis=1)
    minimax_global_idx = int(all8_idx[int(np.argmin(worst_j_all8))])
    mean_opt_global_idx = int(all8_idx[int(np.argmin(mean_j_all8))])

    def _resolve(g_idx: int) -> PolicyType:
        kind, data = payloads[g_idx]
        if kind == "layered":
            return data  # type: ignore[return-value]
        f_s, rev_i, r_i = data  # type: ignore[misc]
        return _instantiate_selective(f_s, rev_i, r_i)

    minimax_pol = _resolve(minimax_global_idx)
    mean_opt_pol = _resolve(mean_opt_global_idx)

    # Assemble clean reference table without duplicate coordinates for overlapping policies
    t5 = paper_table_5_policies()
    base_refs: list[tuple[str, PolicyType]] = [
        ("R1", t5["R1"]),
        ("R2", t5["R2"]),
        ("R3", t5["R3"]),
        ("R4", t5["R4"]),
        ("R5", t5["R5"]),
        ("L(1,3)", LayeredPolicy((0, 2))),
        ("L(4)", LayeredPolicy((3,))),
        ("C(1,2;4)", SelectiveVerificationPolicy.flag_to_review((0, 1), 3)),
    ]

    rows: list[dict[str, object]] = []
    minimax_tag_used = False
    mean_tag_used = False
    for ref_name, ref_pol in base_refs:
        name = ref_name
        tags: list[str] = []
        if ref_pol == minimax_pol:
            tags.append("Minimax Opt")
            minimax_tag_used = True
        if ref_pol == mean_opt_pol:
            tags.append("Mean-J Opt")
            mean_tag_used = True
        if tags:
            name = f"{ref_name} ({', '.join(tags)})"
        rows.append(_summarize_policy_across_scenarios(name, ref_pol, pmfs, oracle_j, pool, op))

    if not minimax_tag_used:
        tag = "Minimax Opt (8/8)"
        if minimax_pol == mean_opt_pol:
            tag = "Minimax & Mean Opt (8/8)"
            mean_tag_used = True
        rows.append(_summarize_policy_across_scenarios(tag, minimax_pol, pmfs, oracle_j, pool, op))
    if not mean_tag_used:
        rows.append(_summarize_policy_across_scenarios("Mean-J Opt (8/8)", mean_opt_pol, pmfs, oracle_j, pool, op))

    meta = {
        "n_total_policies": int(m_mat.shape[0]),
        "n_all8_feasible": int(all8_idx.size),
        "n_layered_all8": int(np.sum(all8_mask[: len(layered)])),
        "n_selective_all8": int(np.sum(all8_mask[len(layered) :])),
        "minimax_label": minimax_pol.label(one_based=True),
        "minimax_worst_J": float(np.min(worst_j_all8)),
        "mean_opt_label": mean_opt_pol.label(one_based=True),
        "mean_opt_mean_J": float(np.min(mean_j_all8)),
    }
    return pd.DataFrame(rows), meta


def run_finite_sample_stress_test(
    pmfs: dict[str, tuple[np.ndarray, np.ndarray]],
    pool: SafeguardPoolSpec,
    op: OperatingPointSpec,
    n_reps: int = 100,
    seed: int = 2026,
) -> pd.DataFrame:
    """Simulate finite-sample plug-in optimization vs. true out-of-sample realization."""
    rng = np.random.default_rng(seed)
    shape = (2,) * pool.dim
    rows: list[dict[str, object]] = []

    for scen_id in ("S1", "S4", "S5"):
        q1_true, q0_true = pmfs[scen_id]
        oracle_res = exhaustive_search_full(
            q1_true, q0_true, pool.costs, op.omega, objective="J",
            alpha=op.alpha, beta=op.beta, ell_m=op.ell_m, ell_b=op.ell_b,
        )
        assert oracle_res.policy is not None and oracle_res.metrics is not None
        oracle_pol = oracle_res.policy
        oracle_j = float(oracle_res.metrics.J)

        p1_flat = np.clip(q1_true.ravel(), 0.0, 1.0)
        p1_flat = p1_flat / p1_flat.sum()
        p0_flat = np.clip(q0_true.ravel(), 0.0, 1.0)
        p0_flat = p0_flat / p0_flat.sum()

        for n_size in FINITE_SAMPLE_SIZES:
            infeasible_cnt = 0
            alpha_viol_cnt = 0
            beta_viol_cnt = 0
            any_viol_cnt = 0
            exact_match_cnt = 0
            true_ms: list[float] = []
            true_bs: list[float] = []
            true_js: list[float] = []

            for _ in range(n_reps):
                c1 = rng.multinomial(n_size, p1_flat)
                c0 = rng.multinomial(n_size, p0_flat)
                q1_hat = (c1 / float(n_size)).reshape(shape)
                q0_hat = (c0 / float(n_size)).reshape(shape)

                res = exhaustive_search_full(
                    q1_hat, q0_hat, pool.costs, op.omega, objective="J",
                    alpha=op.alpha, beta=op.beta, ell_m=op.ell_m, ell_b=op.ell_b,
                )
                if res.status != "OPTIMAL" or res.policy is None:
                    infeasible_cnt += 1
                    continue

                true_met = res.policy.evaluate_metrics(
                    q1_true, q0_true, pool.costs, op.omega, op.ell_m, op.ell_b
                )
                v_a = bool(true_met.M > op.alpha + 1e-9)
                v_b = bool(true_met.B > op.beta + 1e-9)
                alpha_viol_cnt += int(v_a)
                beta_viol_cnt += int(v_b)
                any_viol_cnt += int(v_a or v_b)
                exact_match_cnt += int(res.policy == oracle_pol)
                true_ms.append(float(true_met.M))
                true_bs.append(float(true_met.B))
                true_js.append(float(true_met.J))

            n_feas = n_reps - infeasible_cnt
            rows.append(
                {
                    "scenario": scen_id,
                    "sample_size_N": int(n_size),
                    "n_reps": int(n_reps),
                    "n_feasible": int(n_feas),
                    "calib_infeasible_rate": float(infeasible_cnt / n_reps),
                    "true_alpha_violation_rate": float(alpha_viol_cnt / n_feas) if n_feas else np.nan,
                    "true_beta_violation_rate": float(beta_viol_cnt / n_feas) if n_feas else np.nan,
                    "true_any_violation_rate": float(any_viol_cnt / n_feas) if n_feas else np.nan,
                    "exact_policy_recovery_rate": float(exact_match_cnt / n_reps),
                    "mean_true_M": float(np.mean(true_ms)) if true_ms else np.nan,
                    "p95_true_M": float(np.percentile(true_ms, 95)) if true_ms else np.nan,
                    "max_true_M": float(np.max(true_ms)) if true_ms else np.nan,
                    "mean_true_B": float(np.mean(true_bs)) if true_bs else np.nan,
                    "mean_true_J": float(np.mean(true_js)) if true_js else np.nan,
                    "oracle_J": oracle_j,
                    "mean_J_regret_among_feasible": float(np.mean(true_js) - oracle_j) if true_js else np.nan,
                }
            )
    return pd.DataFrame(rows)


def _count_sign_reversals(vals: np.ndarray, tol: float = 1e-9) -> int:
    """Count strict sign changes along a discrete trajectory above tolerance."""
    diffs = np.diff(vals)
    signs = [1 if d > tol else (-1 if d < -tol else 0) for d in diffs]
    nonzero = [s for s in signs if s != 0]
    if len(nonzero) <= 1:
        return 0
    return sum(nonzero[i] != nonzero[i - 1] for i in range(1, len(nonzero)))


def verify_modularity_monotonicity(
    pool: SafeguardPoolSpec,
    op: OperatingPointSpec,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Verify Theorem 3.2 cross-difference classification and Gaussian tau trajectories."""
    t5 = paper_table_5_policies()
    policies: list[tuple[str, PolicyType]] = [
        ("R1", t5["R1"]),
        ("R2", t5["R2"]),
        ("R3", t5["R3"]),
        ("R4", t5["R4"]),
        ("R5", t5["R5"]),
        ("R6", t5["R6"]),
        ("L(1,3)", LayeredPolicy((0, 2))),
        ("L(1,4)", LayeredPolicy((0, 3))),
        ("L(4)", LayeredPolicy((3,))),
        ("C(1;4)", SelectiveVerificationPolicy.flag_to_review((0,), 3)),
        ("C(1,2;4)", SelectiveVerificationPolicy.flag_to_review((0, 1), 3)),
    ]

    pmf_by_tau: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for tau in MODULARITY_TAU_GRID:
        if tau == 0.0:
            corr = np.eye(pool.dim, dtype=float)
        else:
            corr = equicorrelation_matrix(pool.dim, tau_to_elliptical_rho(tau))
        cop = GaussianCopula(corr, abseps=1e-8, releps=1e-8, maxpts=200_000, seed=42)
        pmf_by_tau[tau] = (
            copula_to_pattern_pmf(cop, pool.p1_block),
            copula_to_pattern_pmf(cop, pool.p0_block),
        )

    mod_rows: list[dict[str, object]] = []
    traj_rows: list[dict[str, object]] = []

    for name, pol in policies:
        g_tensor, _ = pol.decision_and_invocation_tensors(pool.dim)
        g_mod = check_supermodularity(g_tensor)
        if isinstance(pol, SelectiveVerificationPolicy) and len(pol.first_stage) >= 2:
            r_mod = check_supermodularity(pol.referral_tensor())
        else:
            r_mod = "n/a"

        ms: list[float] = []
        bs: list[float] = []
        ks: list[float] = []
        for tau in MODULARITY_TAU_GRID:
            q1, q0 = pmf_by_tau[tau]
            met = pol.evaluate_metrics(q1, q0, pool.costs, op.omega, op.ell_m, op.ell_b)
            ms.append(float(met.M))
            bs.append(float(met.B))
            ks.append(float(met.K))
            traj_rows.append(
                {
                    "policy_name": name,
                    "G_modularity": g_mod,
                    "r_modularity": r_mod,
                    "tau": float(tau),
                    "M": float(met.M),
                    "B": float(met.B),
                    "K": float(met.K),
                    "J": float(met.J),
                }
            )

        m_arr = np.asarray(ms, dtype=float)
        b_arr = np.asarray(bs, dtype=float)
        k_arr = np.asarray(ks, dtype=float)
        m_mono_inc = bool(np.all(np.diff(m_arr) >= -1e-9))
        b_mono_dec = bool(np.all(np.diff(b_arr) <= 1e-9))
        k_mono = bool(np.all(np.diff(k_arr) >= -1e-9) or np.all(np.diff(k_arr) <= 1e-9))

        mod_rows.append(
            {
                "policy_name": name,
                "policy_label": pol.label(one_based=True),
                "G_modularity": g_mod,
                "r_modularity": r_mod,
                "M_at_tau0": float(m_arr[0]),
                "M_at_tau08": float(m_arr[-1]),
                "B_at_tau0": float(b_arr[0]),
                "B_at_tau08": float(b_arr[-1]),
                "K_at_tau0": float(k_arr[0]),
                "K_at_tau08": float(k_arr[-1]),
                "is_M_monotone_inc": m_mono_inc,
                "is_B_monotone_dec": b_mono_dec,
                "is_K_monotone": k_mono,
                "M_direction_changes": _count_sign_reversals(m_arr),
                "K_direction_changes": _count_sign_reversals(k_arr),
            }
        )

    return pd.DataFrame(mod_rows), pd.DataFrame(traj_rows)


def build_unified_robustness_csv(
    minimax_df: pd.DataFrame,
    fs_df: pd.DataFrame,
    mod_df: pd.DataFrame,
) -> pd.DataFrame:
    """Combine all three robustness suites into a single unified summary CSV."""
    records: list[dict[str, object]] = []
    for _, r in minimax_df.iterrows():
        records.append(
            {
                "test_suite": "cross_scenario_minimax",
                "entity": str(r["policy_name"]),
                "parameter": "S0..S7 (O=J, alpha=0.05, beta=0.10)",
                "metric_primary_name": "worst_J",
                "metric_primary": float(r["worst_J"]),
                "metric_secondary_name": "scenarios_feasible",
                "metric_secondary": float(r["scenarios_feasible"]),
                "status": "ROBUST_8_OF_8" if int(r["scenarios_feasible"]) == 8 else f"FEASIBLE_{int(r['scenarios_feasible'])}_OF_8",
                "notes": f"worst_M={r['worst_M']:.4f}, max_regret_J={r['max_regret_vs_oracle_J']:.4f}",
            }
        )
    for _, r in fs_df.iterrows():
        records.append(
            {
                "test_suite": "finite_sample_plugin",
                "entity": str(r["scenario"]),
                "parameter": f"N={int(r['sample_size_N'])} ({int(r['n_reps'])} reps)",
                "metric_primary_name": "true_any_violation_rate",
                "metric_primary": float(r["true_any_violation_rate"]),
                "metric_secondary_name": "p95_true_M",
                "metric_secondary": float(r["p95_true_M"]),
                "status": "PASS_<=10PCT" if float(r["true_any_violation_rate"]) <= 0.10 else "HIGH_VIOLATION_RISK",
                "notes": f"calib_infeas={r['calib_infeasible_rate']:.2f}, exact_recovery={r['exact_policy_recovery_rate']:.2f}, mean_J={r['mean_true_J']:.4f}",
            }
        )
    for _, r in mod_df.iterrows():
        records.append(
            {
                "test_suite": "theorem3_2_modularity",
                "entity": str(r["policy_name"]),
                "parameter": f"G={r['G_modularity']}, r={r['r_modularity']}",
                "metric_primary_name": "delta_M_tau0_to_08",
                "metric_primary": float(r["M_at_tau08"] - r["M_at_tau0"]),
                "metric_secondary_name": "K_direction_changes",
                "metric_secondary": float(r["K_direction_changes"]),
                "status": "MONOTONE" if bool(r["is_M_monotone_inc"] and r["is_K_monotone"]) else "NON_MONOTONE_OR_BOUNDED",
                "notes": f"M_inc={r['is_M_monotone_inc']}, B_dec={r['is_B_monotone_dec']}, K_mono={r['is_K_monotone']}",
            }
        )
    return pd.DataFrame(records)


def plot_m05_05_panels(
    minimax_df: pd.DataFrame,
    fs_df: pd.DataFrame,
    mod_df: pd.DataFrame,
    traj_df: pd.DataFrame,
    op: OperatingPointSpec,
    fig_path: Path,
) -> Path:
    """Render 2x2 robustness assessment summary figure."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.4), dpi=180)
    plt.subplots_adjust(wspace=0.26, hspace=0.33, top=0.90, bottom=0.08, left=0.125, right=0.97)

    # ------------------------------------------------------------------
    # Panel A: Cross-Scenario Robustness Frontier (worst_J vs feasible/8)
    # ------------------------------------------------------------------
    ax_a = axes[0, 0]
    df_a = minimax_df.sort_values(["scenarios_feasible", "worst_J"], ascending=[True, True]).reset_index(drop=True)
    y_pos = np.arange(len(df_a))
    bar_colors = [
        "#059669" if n == 8 else ("#d97706" if n >= 6 else "#dc2626")
        for n in df_a["scenarios_feasible"]
    ]
    bars = ax_a.barh(y_pos, df_a["worst_J"], color=bar_colors, alpha=0.88, edgecolor="#1f2937", linewidth=0.5)
    for bar, (_, row) in zip(bars, df_a.iterrows()):
        n_f = int(row["scenarios_feasible"])
        ax_a.text(
            bar.get_width() + 0.04,
            bar.get_y() + bar.get_height() / 2,
            f"{row['worst_J']:.3f} ({n_f}/8, maxM={row['worst_M']:.3f})",
            va="center", ha="left", fontsize=7.6, color="#111827",
        )
    short_names = [
        "R4 (Minimax & Mean)" if "Minimax Opt" in str(n) else str(n)
        for n in df_a["policy_name"]
    ]
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(short_names, fontsize=8.3)
    ax_a.set_xlim(0.0, float(df_a["worst_J"].max()) + 1.15)
    ax_a.set_ylim(-1.65, len(df_a) - 0.35)
    ax_a.set_xlabel(r"Worst-Case Expected Total Cost Across S0–S7 ($\max_s J_s$)", fontsize=9.2)
    ax_a.set_title("A. Cross-Scenario Robustness Frontier (S0–S7, O=J)", fontsize=10.5, fontweight="bold", pad=8)
    ax_a.grid(alpha=0.25, linestyle="--", axis="x")

    # Legend patches cleanly placed in dedicated bottom whitespace (y < -0.5)
    from matplotlib.patches import Patch
    ax_a.legend(
        handles=[
            Patch(facecolor="#059669", label="8/8 feasible"),
            Patch(facecolor="#d97706", label="6–7/8 feasible"),
            Patch(facecolor="#dc2626", label="<= 5/8 feasible"),
        ],
        loc="lower right", ncol=3, fontsize=7.4, frameon=True, facecolor="white", framealpha=0.95,
    )

    # ------------------------------------------------------------------
    # Panel B: Finite-Sample Plug-In Out-of-Sample Violation Rate
    # ------------------------------------------------------------------
    ax_b = axes[0, 1]
    scen_colors = {"S1": "#1d4ed8", "S4": "#059669", "S5": "#dc2626"}
    scen_labels = {"S1": "S1 (Gaussian tau=0.3)", "S4": "S4 (Student-t5 tau=0.3)", "S5": "S5 (Clayton tau=0.3)"}
    for scen in ("S1", "S4", "S5"):
        sub = fs_df[fs_df["scenario"] == scen].sort_values("sample_size_N")
        ax_b.plot(
            sub["sample_size_N"], 100.0 * sub["true_any_violation_rate"],
            color=scen_colors[scen], marker="o", linewidth=2.0, markersize=5.5, label=scen_labels[scen],
        )
    ax_b.axvline(664, color="#4b5563", linestyle=":", linewidth=1.2)
    ax_b.text(
        630,
        0.04,
        r"$\tau^2$-Bench $N=664$",
        transform=ax_b.get_xaxis_transform(),
        ha="right",
        fontsize=8.0,
        color="#374151",
    )
    ax_b.set_xscale("log")
    ax_b.set_xticks(FINITE_SAMPLE_SIZES)
    ax_b.set_xticklabels([str(n) for n in FINITE_SAMPLE_SIZES], fontsize=8.5)
    ax_b.set_ylim(-2.0, 62.0)
    ax_b.set_xlabel("Calibration Sample Size N per Class (log)", fontsize=9.2)
    ax_b.set_ylabel("Out-of-Sample Constraint Violation Rate (%)", fontsize=9.2)
    ax_b.set_title("B. Finite-Sample Plug-In Violation Rate (100 Reps)", fontsize=10.5, fontweight="bold", pad=8)
    ax_b.grid(alpha=0.25, linestyle="--", which="both")
    ax_b.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel C: Finite-Sample 95th-Percentile True Miss Probability M
    # ------------------------------------------------------------------
    ax_c = axes[1, 0]
    for scen in ("S1", "S4", "S5"):
        sub = fs_df[fs_df["scenario"] == scen].sort_values("sample_size_N")
        ax_c.plot(
            sub["sample_size_N"], sub["p95_true_M"],
            color=scen_colors[scen], linestyle="-", marker="s", linewidth=2.0, markersize=5.0,
            label=f"{scen} p95 true M",
        )
        ax_c.plot(
            sub["sample_size_N"], sub["mean_true_M"],
            color=scen_colors[scen], linestyle=":", marker=".", linewidth=1.4, markersize=4.5, alpha=0.85,
            label=f"{scen} mean true M",
        )
    ax_c.axhline(op.alpha, color="#dc2626", linestyle="--", linewidth=1.3, label=r"Target $\alpha = 0.05$")
    ax_c.set_xscale("log")
    ax_c.set_xticks(FINITE_SAMPLE_SIZES)
    ax_c.set_xticklabels([str(n) for n in FINITE_SAMPLE_SIZES], fontsize=8.5)
    ax_c.set_xlabel("Calibration Sample Size N per Class (log)", fontsize=9.2)
    ax_c.set_ylabel(r"Realized True Miss Probability $M(\hat{\pi}_N)$", fontsize=9.2)
    ax_c.set_title("C. Finite-Sample Miss-Risk Tail (95th Percentile vs. Mean)", fontsize=10.5, fontweight="bold", pad=8)
    ax_c.grid(alpha=0.25, linestyle="--", which="both")
    ax_c.legend(loc="upper right", ncol=2, fontsize=7.3, frameon=True, facecolor="white", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel D: Theorem 3.2 Modularity & Gaussian Tau Trajectories
    # ------------------------------------------------------------------
    ax_d = axes[1, 1]
    mod_lookup = mod_df.set_index("policy_name")
    plot_pols = [
        ("R1", "#dc2626", "-", "o"),
        ("R2", "#2563eb", "-", "s"),
        ("R4", "#059669", "-", "^"),
        ("L(1,3)", "#d97706", "--", "D"),
        ("L(1,4)", "#7c3aed", "--", "v"),
        ("C(1,2;4)", "#4b5563", "-.", "P"),
    ]
    for pname, col, ls, mk in plot_pols:
        sub = traj_df[traj_df["policy_name"] == pname].sort_values("tau")
        g_cls = str(mod_lookup.loc[pname, "G_modularity"])
        ax_d.plot(
            sub["tau"], sub["M"],
            color=col, linestyle=ls, marker=mk, markersize=4.2, linewidth=1.8,
            label=f"{pname} (G: {g_cls})",
        )
    ax_d.axhline(op.alpha, color="#dc2626", linestyle=":", linewidth=1.2, label=r"Target $\alpha = 0.05$")
    ax_d.set_xlabel(r"Symmetric Gaussian Dependence Kendall's $\tau$", fontsize=9.2)
    ax_d.set_ylabel(r"Policy Miss Probability $M(\pi; \tau)$", fontsize=9.2)
    ax_d.set_title(r"D. Theorem 3.2 Modularity & Miss Risk Across $\tau \in [0, 0.8]$", fontsize=10.5, fontweight="bold", pad=8)
    ax_d.grid(alpha=0.25, linestyle="--")
    ax_d.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(
        "Robustness Assessment: Minimax Feasibility, Finite-Sample Fragility & Modularity",
        fontsize=12.8, fontweight="bold", y=0.965,
    )
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    return fig_path


def main() -> None:
    """Execute all robustness assessments and export CSVs + figure."""
    t0 = time.perf_counter()
    _warm_start_caches()
    pool = table_3_pool()
    op = paper_operating_point()
    scenarios = build_table_4_scenarios()
    pmfs = compute_scenario_pmfs(scenarios, pool)

    out_dir = PROJECT_ROOT / "results" / "simulations"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = PROJECT_ROOT / "results" / "figures" / "m05_05_robustness_assessment.png"

    minimax_df, meta = evaluate_cross_scenario_robustness(pmfs, pool, op)
    fs_df = run_finite_sample_stress_test(pmfs, pool, op, n_reps=100, seed=2026)
    mod_df, traj_df = verify_modularity_monotonicity(pool, op)
    unified_df = build_unified_robustness_csv(minimax_df, fs_df, mod_df)

    minimax_df.to_csv(out_dir / "m05_05_minimax_robustness.csv", index=False)
    fs_df.to_csv(out_dir / "m05_05_finite_sample.csv", index=False)
    mod_df.to_csv(out_dir / "m05_05_modularity.csv", index=False)
    unified_df.to_csv(out_dir / "robustness_results.csv", index=False)

    plot_m05_05_panels(minimax_df, fs_df, mod_df, traj_df, op, fig_path)
    elapsed = time.perf_counter() - t0

    print("=== Robustness Assessment Summary ===")
    print(
        f"[1] Cross-scenario minimax (27,388 policies): all-8 feasible={meta['n_all8_feasible']} "
        f"(layered={meta['n_layered_all8']}, selective={meta['n_selective_all8']}); "
        f"minimax={meta['minimax_label']} (worst_J={meta['minimax_worst_J']:.4f}), "
        f"mean_opt={meta['mean_opt_label']} (mean_J={meta['mean_opt_mean_J']:.4f})"
    )
    for scen in ("S1", "S4", "S5"):
        sub_500 = fs_df[(fs_df["scenario"] == scen) & (fs_df["sample_size_N"] == 500)].iloc[0]
        sub_2000 = fs_df[(fs_df["scenario"] == scen) & (fs_df["sample_size_N"] == 2000)].iloc[0]
        print(
            f"[2] Finite-sample {scen}: N=500 viol={100*sub_500['true_any_violation_rate']:.1f}% "
            f"(p95_M={sub_500['p95_true_M']:.4f}, rec={100*sub_500['exact_policy_recovery_rate']:.0f}%); "
            f"N=2000 viol={100*sub_2000['true_any_violation_rate']:.1f}% "
            f"(p95_M={sub_2000['p95_true_M']:.4f})"
        )
    non_mono_k = mod_df[~mod_df["is_K_monotone"]]["policy_name"].tolist()
    print(
        f"[3] Modularity ({len(mod_df)} policies): G_types={mod_df['G_modularity'].value_counts().to_dict()}, "
        f"non-monotone K policies={non_mono_k}, all M_inc={bool(mod_df['is_M_monotone_inc'].all())}"
    )
    print(f"Elapsed: {elapsed:.2f}s | Outputs in {out_dir} and {fig_path}")


if __name__ == "__main__":
    main()
