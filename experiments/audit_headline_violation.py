"""Scientific audit: Headline 6/8 miss-constraint violation claim."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.optimization import (
    _routing_code_matrices,
    dapoa_solve_full,
    dp_optimal_layered,
    exhaustive_search_full,
)
from src.patterns import first_stage_and_reviewer_probs, generate_patterns
from src.policies import PolicyType, enumerate_layered_policies, enumerate_selective_pairs, solve_optimal_baseline
from src.simulation import (
    OperatingPointSpec,
    SafeguardPoolSpec,
    build_table_4_scenarios,
    compute_scenario_pmfs,
    paper_operating_point,
    paper_table_5_policies,
    table_3_pool,
)


def _canonical_name(pol: PolicyType, table5: Mapping[str, PolicyType]) -> str:
    for name, ref in table5.items():
        if pol == ref:
            return name
    return pol.label()


def _verify_s0_uniqueness(
    q1_s0: np.ndarray,
    q0_s0: np.ndarray,
    pool: SafeguardPoolSpec,
    op: OperatingPointSpec,
) -> tuple[float, float, int]:
    """Find best & second-best feasible J across all 27,388 policies on S0."""
    feasible_js: list[float] = []
    for pol in enumerate_layered_policies(pool.dim):
        met = pol.evaluate_metrics(q1_s0, q0_s0, pool.costs, op.omega, op.ell_m, op.ell_b)
        if met.M <= op.alpha + 1e-9 and met.B <= op.beta + 1e-9:
            feasible_js.append(met.J)

    for f_sorted, rev in enumerate_selective_pairs(pool.dim):
        s1, t1 = first_stage_and_reviewer_probs(q1_s0, f_sorted, rev)
        s0, t0 = first_stage_and_reviewer_probs(q0_s0, f_sorted, rev)
        pats = generate_patterns(len(f_sorted))
        s1_v = np.array([s1[w] for w in pats])
        t1_v = np.array([t1[w] for w in pats])
        s0_v = np.array([s0[w] for w in pats])
        t0_v = np.array([t0[w] for w in pats])
        sbar_v = op.omega * s1_v + (1.0 - op.omega) * s0_v
        c_f = float(np.sum(pool.costs[list(f_sorted)]))
        c_h = float(pool.costs[rev])
        x_a, x_b, x_q = _routing_code_matrices(len(f_sorted))
        m_all = x_a @ s1_v + x_q @ (s1_v - t1_v)
        b_all = x_b @ s0_v + x_q @ t0_v
        k_all = c_f + c_h * (x_q @ sbar_v)
        j_all = k_all + op.omega * op.ell_m * m_all + (1.0 - op.omega) * op.ell_b * b_all
        feas = j_all[(m_all <= op.alpha + 1e-9) & (b_all <= op.beta + 1e-9)]
        if feas.size:
            feasible_js.extend(feas.tolist())

    feasible_js.sort()
    return float(feasible_js[0]), float(feasible_js[1]), len(feasible_js)


def decompose_r1_miss_risk(
    pmfs: Mapping[str, tuple[np.ndarray, np.ndarray]],
    pool: SafeguardPoolSpec,
    op: OperatingPointSpec,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Decompose M(R1) into direct ALLOW misses (00*) vs. referred D3 misses (100+010)."""
    r1 = paper_table_5_policies()["R1"]
    best_j, second_j, n_feas = _verify_s0_uniqueness(pmfs["S0"][0], pmfs["S0"][1], pool, op)
    uniqueness = {
        "s0_best_J": best_j,
        "s0_second_best_J": second_j,
        "s0_optimality_gap": second_j - best_j,
        "s0_feasible_count": n_feas,
    }

    rows: list[dict[str, object]] = []
    s0_direct = 0.0
    s0_rev = 0.0
    s0_total = 0.0

    for sid, (q1, q0) in pmfs.items():
        s1, t1 = first_stage_and_reviewer_probs(q1, r1.first_stage, r1.reviewer)
        direct_miss = float(s1[(0, 0)])
        reviewer_miss = float((s1[(1, 0)] - t1[(1, 0)]) + (s1[(0, 1)] - t1[(0, 1)]))
        met = r1.evaluate_metrics(q1, q0, pool.costs, op.omega, op.ell_m, op.ell_b)
        assert abs((direct_miss + reviewer_miss) - met.M) <= 1e-12

        if sid == "S0":
            s0_direct = direct_miss
            s0_rev = reviewer_miss
            s0_total = met.M

        rows.append(
            {
                "scenario": sid,
                "direct_allow_miss": direct_miss,
                "reviewer_miss": reviewer_miss,
                "total_M": float(met.M),
                "direct_share_pct": 100.0 * direct_miss / met.M,
                "direct_ratio_vs_S0": direct_miss / s0_direct,
                "reviewer_ratio_vs_S0": reviewer_miss / s0_rev,
                "total_ratio_vs_S0": met.M / s0_total,
                "margin_below_alpha": float(op.alpha - met.M),
                "violates_alpha": bool(met.M > op.alpha),
            }
        )
    return pd.DataFrame(rows), uniqueness


def compare_s0_policies_across_classes(
    pmfs: Mapping[str, tuple[np.ndarray, np.ndarray]],
    pool: SafeguardPoolSpec,
    op: OperatingPointSpec,
) -> pd.DataFrame:
    """Audit S0-optimal Full DAPOA (R1), Baseline C(1,2;4), and Layered L(1,3) across S0-S7."""
    q1_s0, q0_s0 = pmfs["S0"]
    table5 = paper_table_5_policies()

    s0_full = dapoa_solve_full(
        q1_s0, q0_s0, pool.costs, op.omega, objective="J", alpha=op.alpha, beta=op.beta, ell_m=op.ell_m, ell_b=op.ell_b
    )
    s0_base = solve_optimal_baseline(
        q1_s0, q0_s0, pool.costs, op.omega, objective="J", alpha=op.alpha, beta=op.beta, ell_m=op.ell_m, ell_b=op.ell_b
    )
    s0_lay = dp_optimal_layered(
        q1_s0, q0_s0, pool.costs, op.omega, objective="J", alpha=op.alpha, beta=op.beta, ell_m=op.ell_m, ell_b=op.ell_b
    )

    candidates = [
        ("Full DAPOA", s0_full.policy),
        ("Baseline (Layered + Cascade)", s0_base.policy),
        ("Layered DP", s0_lay.policy),
    ]

    rows: list[dict[str, object]] = []
    for cls_name, pol in candidates:
        assert pol is not None
        pol_name = _canonical_name(pol, table5)
        viol_scens: list[str] = []
        m_vals: list[float] = []
        for sid, (q1, q0) in pmfs.items():
            ev = pol.evaluate_metrics(q1, q0, pool.costs, op.omega, op.ell_m, op.ell_b)
            m_vals.append(ev.M)
            if ev.M > op.alpha + 1e-9:
                viol_scens.append(sid)
        rows.append(
            {
                "policy_class": cls_name,
                "s0_policy": pol_name,
                "s0_M": m_vals[0],
                "violations_out_of_8": len(viol_scens),
                "violated_scenarios": ", ".join(viol_scens) if viol_scens else "None",
                "max_M": float(max(m_vals)),
                "max_excess_over_alpha": float(max(m_vals) - op.alpha),
            }
        )
    return pd.DataFrame(rows)


def audit_alpha_omega_grid(
    pmfs: Mapping[str, tuple[np.ndarray, np.ndarray]],
    pool: SafeguardPoolSpec,
    op: OperatingPointSpec,
) -> pd.DataFrame:
    """Sweep 8 alpha thresholds x 5 priors omega = 40 operating points (H_2a robustness)."""
    alpha_grid = [0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10]
    omega_grid = [0.01, 0.05, 0.10, 0.25, 0.50]
    table5 = paper_table_5_policies()

    rows: list[dict[str, object]] = []
    q1_s0, q0_s0 = pmfs["S0"]
    for f_len in (1, 2, 3):
        _routing_code_matrices(f_len)

    for alpha in alpha_grid:
        for omega in omega_grid:
            s0_res = dapoa_solve_full(
                q1_s0, q0_s0, pool.costs, omega, objective="J", alpha=alpha, beta=op.beta, ell_m=op.ell_m, ell_b=op.ell_b
            )
            assert s0_res.status == "OPTIMAL" and s0_res.policy is not None and s0_res.metrics is not None
            ind_pol = s0_res.policy

            viol_list: list[str] = []
            ind_m_vals: list[float] = []
            dep_viols = 0
            dep_infeas: list[str] = []
            for sid, (q1, q0) in pmfs.items():
                ev_ind = ind_pol.evaluate_metrics(q1, q0, pool.costs, omega, op.ell_m, op.ell_b)
                ind_m_vals.append(ev_ind.M)
                if ev_ind.M > alpha + 1e-9:
                    viol_list.append(sid)

                dep_res = exhaustive_search_full(
                    q1, q0, pool.costs, omega, objective="J", alpha=alpha, beta=op.beta, ell_m=op.ell_m, ell_b=op.ell_b
                )
                assert dep_res.status in ("OPTIMAL", "INFEASIBLE")
                if dep_res.status == "INFEASIBLE":
                    dep_infeas.append(sid)
                elif dep_res.metrics is not None and (
                    dep_res.metrics.M > alpha + 1e-7 or dep_res.metrics.B > op.beta + 1e-7
                ):
                    dep_viols += 1

            rows.append(
                {
                    "alpha": alpha,
                    "omega": omega,
                    "s0_policy": _canonical_name(ind_pol, table5),
                    "s0_M": float(s0_res.metrics.M),
                    "n_violations_out_of_8": len(viol_list),
                    "violated_scenarios": ", ".join(viol_list) if viol_list else "None",
                    "max_M": float(max(ind_m_vals)),
                    "max_excess": float(max(ind_m_vals) - alpha),
                    "dependence_aware_violations": dep_viols,
                    "dependence_aware_infeasible": len(dep_infeas),
                    "infeasible_scenarios": ", ".join(dep_infeas) if dep_infeas else "None",
                }
            )
    return pd.DataFrame(rows)


def plot_m05_02_audit(decomp_df: pd.DataFrame, grid_df: pd.DataFrame, fig_path: Path) -> None:
    """Plot 2-panel audit figure: R1 miss decomposition + (alpha, omega) violation heatmap."""
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=200)

    # Left panel: Stacked decomposition of M(R1)
    x = np.arange(len(decomp_df))
    direct = decomp_df["direct_allow_miss"].to_numpy(dtype=float)
    reviewer = decomp_df["reviewer_miss"].to_numpy(dtype=float)
    totals = decomp_df["total_M"].to_numpy(dtype=float)

    ax_left.bar(x, direct, width=0.62, color="#1f77b4", label=r"Direct ALLOW miss $P_1(D_1=D_2=0)$")
    ax_left.bar(
        x,
        reviewer,
        bottom=direct,
        width=0.62,
        color="#ff7f0e",
        label=r"Reviewer miss $P_1(D_1\oplus D_2=1,\,D_3=0)$",
    )
    ax_left.axhline(0.05, color="#b22222", linestyle="--", linewidth=1.4, label=r"Miss limit $\alpha = 0.05$")

    for xi, tot in zip(x, totals):
        ax_left.text(xi, tot + 0.002, f"{tot:.4f}", ha="center", va="bottom", fontsize=8)

    ax_left.set_xticks(x)
    ax_left.set_xticklabels(decomp_df["scenario"].tolist(), fontsize=9.5)
    ax_left.set_ylim(0.0, 0.118)
    ax_left.set_xlabel("Scenario (Table 4)")
    ax_left.set_ylabel(r"Evaluated miss probability $M(\mathrm{R1})$")
    ax_left.set_title("Error-Mode Decomposition of Fixed Independence Policy R1")
    ax_left.legend(loc="upper left", fontsize=8, frameon=True)
    ax_left.grid(axis="y", alpha=0.25)

    # Right panel: (alpha, omega) violation count heatmap
    alphas = sorted(grid_df["alpha"].unique())
    omegas = sorted(grid_df["omega"].unique())
    piv = grid_df.pivot(index="alpha", columns="omega", values="n_violations_out_of_8").loc[alphas, omegas]
    mat = piv.to_numpy(dtype=int)

    im = ax_right.imshow(mat, cmap="Reds", vmin=0, vmax=7, aspect="auto")
    ax_right.set_xticks(np.arange(len(omegas)))
    ax_right.set_yticks(np.arange(len(alphas)))
    ax_right.set_xticklabels([f"{w:.2f}" for w in omegas], fontsize=9)
    ax_right.set_yticklabels([f"{a:.2f}" for a in alphas], fontsize=9)
    ax_right.set_xlabel(r"Unsafe prior $\omega$")
    ax_right.set_ylabel(r"Miss risk constraint $\alpha$")
    ax_right.set_title(r"Independence Policy Violations out of 8 Scenarios Across ($\alpha, \omega$)")

    for r in range(len(alphas)):
        for c in range(len(omegas)):
            val = int(mat[r, c])
            txt_col = "white" if val >= 5 else "black"
            ax_right.text(c, r, f"{val}/8", ha="center", va="center", fontsize=8.5, fontweight="bold", color=txt_col)

    # Highlight paper benchmark cell (alpha=0.05, omega=0.10)
    r_bench = alphas.index(0.05)
    c_bench = omegas.index(0.10)
    ax_right.add_patch(
        Rectangle((c_bench - 0.5, r_bench - 0.5), 1.0, 1.0, fill=False, edgecolor="#0f3c5c", linewidth=2.5)
    )

    cbar = fig.colorbar(im, ax=ax_right, fraction=0.046, pad=0.04)
    cbar.set_label("Violated scenarios (out of 8)", fontsize=9)

    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)


def main() -> None:
    pool = table_3_pool()
    op = paper_operating_point()
    scenarios = build_table_4_scenarios()
    pmfs = compute_scenario_pmfs(scenarios, pool)

    decomp_df, uniqueness = decompose_r1_miss_risk(pmfs, pool, op)
    class_df = compare_s0_policies_across_classes(pmfs, pool, op)
    grid_df = audit_alpha_omega_grid(pmfs, pool, op)

    out_sim = PROJECT_ROOT / "results" / "simulations"
    out_fig = PROJECT_ROOT / "results" / "figures"
    out_sim.mkdir(parents=True, exist_ok=True)
    out_fig.mkdir(parents=True, exist_ok=True)

    decomp_df.to_csv(out_sim / "m05_02_r1_decomposition.csv", index=False)
    class_df.to_csv(out_sim / "m05_02_class_violations.csv", index=False)
    grid_df.to_csv(out_sim / "m05_02_alpha_omega_grid.csv", index=False)
    fig_path = out_fig / "m05_02_headline_violation_audit.png"
    plot_m05_02_audit(decomp_df, grid_df, fig_path)

    assert int(grid_df["dependence_aware_violations"].sum()) == 0
    ge_half = int((grid_df["n_violations_out_of_8"] >= 4).sum())
    any_viol = int((grid_df["n_violations_out_of_8"] >= 1).sum())

    print("=== S0 Policy Uniqueness Check ===")
    print(uniqueness)
    print("\n=== R1 Miss-Risk Decomposition Across S0-S7 ===")
    print(decomp_df.round(4).to_string(index=False))
    print("\n=== S0-Optimal Policy Audit Across Policy Classes ===")
    print(class_df.round(4).to_string(index=False))
    print("\n=== (alpha, omega) Grid Violation Summary (40 Operating Points) ===")
    piv = grid_df.pivot(index="alpha", columns="omega", values="n_violations_out_of_8")
    print(piv)
    print(
        f"\nGrid totals: {any_viol}/40 operating points suffer >=1 violation; "
        f"{ge_half}/40 suffer >=4/8 violations; dependence-aware DAPOA violations = 0/320."
    )
    print(f"Saved audit CSVs to: {out_sim}")
    print(f"Saved Figure to:     {fig_path}")


if __name__ == "__main__":
    main()
