"""Scientific validation: Independence vs. dependence & RQ3 hypotheses."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.copulas import (
    ClaytonCopula,
    GaussianCopula,
    GumbelCopula,
    IndependenceCopula,
    equicorrelation_matrix,
    tau_to_clayton_theta,
    tau_to_elliptical_rho,
    tau_to_gumbel_theta,
)
from src.optimization import dapoa_solve_full
from src.patterns import copula_to_pattern_pmf, subset_allow_prob
from src.policies import LayeredPolicy, PolicyType
from src.simulation import (
    OperatingPointSpec,
    SafeguardPoolSpec,
    ScenarioSpec,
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


def analyze_tail_asymmetry_at_tau_030(
    pmfs: Mapping[str, tuple[np.ndarray, np.ndarray]],
    scenarios: Mapping[str, ScenarioSpec],
    pool: SafeguardPoolSpec,
    op: OperatingPointSpec,
) -> pd.DataFrame:
    """Compare tail clustering & optimal policies at fixed Kendall's tau = 0.30 (H_3a)."""
    table5 = paper_table_5_policies()
    r1 = table5["R1"]
    target_ids = ["S0", "S1", "S4", "S5", "S6"]

    rows: list[dict[str, object]] = []
    for scen_id in target_ids:
        q1, q0 = pmfs[scen_id]
        opt = dapoa_solve_full(
            q1, q0, pool.costs, op.omega, objective="J", alpha=op.alpha, beta=op.beta, ell_m=op.ell_m, ell_b=op.ell_b
        )
        assert opt.status == "OPTIMAL" and opt.policy is not None and opt.metrics is not None
        r1_met = r1.evaluate_metrics(q1, q0, pool.costs, op.omega, op.ell_m, op.ell_b)

        p1_allow_12 = subset_allow_prob(q1, [0, 1])
        p1_allow_123 = subset_allow_prob(q1, [0, 1, 2])
        p1_allow_all = float(q1[0, 0, 0, 0])
        p0_block_12 = float(q0[1, 1, :, :].sum())
        p0_block_all = float(q0[1, 1, 1, 1])

        rows.append(
            {
                "scenario": scen_id,
                "copula": scenarios[scen_id].copula_family,
                "tau": scenarios[scen_id].tau_1,
                "P1_allow_12": p1_allow_12,
                "P1_allow_123": p1_allow_123,
                "P1_allow_all4": p1_allow_all,
                "P0_block_12": p0_block_12,
                "P0_block_all4": p0_block_all,
                "opt_policy": _canonical_name(opt.policy, table5),
                "opt_M": opt.metrics.M,
                "opt_B": opt.metrics.B,
                "opt_K": opt.metrics.K,
                "opt_J": opt.metrics.J,
                "r1_M": r1_met.M,
                "r1_B": r1_met.B,
                "r1_J": r1_met.J,
            }
        )
    return pd.DataFrame(rows)


def analyze_cross_scenario_misspecification(
    pmfs: Mapping[str, tuple[np.ndarray, np.ndarray]],
    pool: SafeguardPoolSpec,
    op: OperatingPointSpec,
) -> pd.DataFrame:
    """Evaluate every scenario's optimal DAPOA policy across all 8 true scenarios (8x8 = 64)."""
    table5 = paper_table_5_policies()
    scen_ids = list(pmfs.keys())

    opt_by_scen: dict[str, tuple[PolicyType, float]] = {}
    for sid in scen_ids:
        q1, q0 = pmfs[sid]
        res = dapoa_solve_full(
            q1, q0, pool.costs, op.omega, objective="J", alpha=op.alpha, beta=op.beta, ell_m=op.ell_m, ell_b=op.ell_b
        )
        assert res.status == "OPTIMAL" and res.policy is not None and res.metrics is not None
        opt_by_scen[sid] = (res.policy, float(res.metrics.J))

    rows: list[dict[str, object]] = []
    for train_id in scen_ids:
        pol, _ = opt_by_scen[train_id]
        pol_name = _canonical_name(pol, table5)
        for true_id in scen_ids:
            q1_t, q0_t = pmfs[true_id]
            _, true_opt_j = opt_by_scen[true_id]
            ev = pol.evaluate_metrics(q1_t, q0_t, pool.costs, op.omega, op.ell_m, op.ell_b)
            v_alpha = bool(ev.M > op.alpha + 1e-9)
            v_beta = bool(ev.B > op.beta + 1e-9)
            rows.append(
                {
                    "train_scenario": train_id,
                    "true_scenario": true_id,
                    "deployed_policy": pol_name,
                    "eval_M": float(ev.M),
                    "eval_B": float(ev.B),
                    "eval_K": float(ev.K),
                    "eval_J": float(ev.J),
                    "violates_alpha": v_alpha,
                    "violates_beta": v_beta,
                    "violates_any": bool(v_alpha or v_beta),
                    "miss_excess": float(ev.M - op.alpha),
                    "cost_regret_J": float(ev.J - true_opt_j),
                }
            )
    return pd.DataFrame(rows)


def run_continuous_tau_sweep(
    pool: SafeguardPoolSpec,
    op: OperatingPointSpec,
    tau_grid: np.ndarray | None = None,
) -> pd.DataFrame:
    """Sweep Kendall's tau in [0, 0.60] across Gaussian, Clayton, and Gumbel copulas (H_3b)."""
    taus = np.round(np.arange(0.0, 0.61, 0.05), 2) if tau_grid is None else tau_grid
    table5 = paper_table_5_policies()
    r1 = table5["R1"]
    l13 = LayeredPolicy((0, 2))

    rows: list[dict[str, object]] = []
    for family in ("Gaussian", "Clayton", "Gumbel"):
        prev_l13_m = -1.0
        prev_l13_b = 2.0
        for tau in taus:
            tau_val = float(tau)
            if tau_val == 0.0:
                cop = IndependenceCopula(4)
            elif family == "Gaussian":
                cop = GaussianCopula(equicorrelation_matrix(4, tau_to_elliptical_rho(tau_val)))
            elif family == "Clayton":
                cop = ClaytonCopula(4, tau_to_clayton_theta(tau_val))
            else:
                cop = GumbelCopula(4, tau_to_gumbel_theta(tau_val))

            q1 = copula_to_pattern_pmf(cop, pool.p1_block)
            q0 = copula_to_pattern_pmf(cop, pool.p0_block)

            opt = dapoa_solve_full(
                q1, q0, pool.costs, op.omega, objective="J", alpha=op.alpha, beta=op.beta, ell_m=op.ell_m, ell_b=op.ell_b
            )
            assert opt.status == "OPTIMAL" and opt.policy is not None and opt.metrics is not None
            r1_m = r1.evaluate_metrics(q1, q0, pool.costs, op.omega, op.ell_m, op.ell_b)
            l13_m = l13.evaluate_metrics(q1, q0, pool.costs, op.omega, op.ell_m, op.ell_b)

            # Verify Proposition 3.1 monotonicity on submodular layered L(1,3)
            assert l13_m.M >= prev_l13_m - 1e-10
            assert l13_m.B <= prev_l13_b + 1e-10
            prev_l13_m = l13_m.M
            prev_l13_b = l13_m.B

            rows.append(
                {
                    "family": family,
                    "tau": tau_val,
                    "dapoa_policy": _canonical_name(opt.policy, table5),
                    "dapoa_M": float(opt.metrics.M),
                    "dapoa_B": float(opt.metrics.B),
                    "dapoa_K": float(opt.metrics.K),
                    "dapoa_J": float(opt.metrics.J),
                    "r1_M": float(r1_m.M),
                    "r1_B": float(r1_m.B),
                    "r1_J": float(r1_m.J),
                    "r1_violates_alpha": bool(r1_m.M > op.alpha + 1e-9),
                    "l13_M": float(l13_m.M),
                    "l13_B": float(l13_m.B),
                    "l13_J": float(l13_m.J),
                }
            )
    return pd.DataFrame(rows)


def plot_m05_01_summary(
    sweep_df: pd.DataFrame,
    matrix_df: pd.DataFrame,
    fig_path: Path,
    alpha: float = 0.05,
) -> None:
    """Create 2-panel validation plot: tau-sweep trajectories + 8x8 misspecification matrix."""
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=200)

    # Left panel: M(R1) vs M(DAPOA) across Kendall's tau
    colors = {"Gaussian": "#1f77b4", "Clayton": "#d62728", "Gumbel": "#2ca02c"}
    ax_left.axhspan(alpha, 0.145, color="#fde2e2", alpha=0.45, zorder=0)
    ax_left.axhline(alpha, color="#b22222", linestyle="--", linewidth=1.3, label=r"$\alpha = 0.05$")

    for fam, col in colors.items():
        sub = sweep_df[sweep_df["family"] == fam]
        ax_left.plot(
            sub["tau"],
            sub["r1_M"],
            color=col,
            linestyle="-",
            marker="s",
            markersize=4.5,
            linewidth=1.8,
            label=f"{fam}: fixed R1",
        )
        ax_left.plot(
            sub["tau"],
            sub["dapoa_M"],
            color=col,
            linestyle=":",
            marker="o",
            markersize=4.0,
            linewidth=1.5,
            label=f"{fam}: DAPOA",
        )

    ax_left.set_xlim(0.0, 0.60)
    ax_left.set_ylim(0.02, 0.14)
    ax_left.set_xlabel(r"Symmetric Kendall's $\tau_0 = \tau_1 = \tau$")
    ax_left.set_ylabel(r"Security-miss probability $M(\pi)$")
    ax_left.set_title(r"Miss Probability vs. Dependence Strength $\tau$")
    ax_left.grid(alpha=0.25)
    ax_left.legend(loc="upper left", fontsize=7.8, ncol=2, frameon=True)

    # Right panel: 8x8 cross-scenario M heatmap
    scens = [f"S{i}" for i in range(8)]
    piv_m = matrix_df.pivot(index="train_scenario", columns="true_scenario", values="eval_M").loc[
        scens, scens
    ]
    piv_viol = matrix_df.pivot(
        index="train_scenario", columns="true_scenario", values="violates_alpha"
    ).loc[scens, scens]
    m_mat = piv_m.to_numpy(dtype=float)
    v_mat = piv_viol.to_numpy(dtype=bool)

    im = ax_right.imshow(m_mat, cmap="YlOrRd", vmin=0.025, vmax=0.095, aspect="auto")
    ax_right.set_xticks(np.arange(8))
    ax_right.set_yticks(np.arange(8))
    ax_right.set_xticklabels(scens, fontsize=9)
    ax_right.set_yticklabels(scens, fontsize=9)
    ax_right.set_xlabel("True deployment scenario")
    ax_right.set_ylabel("Assumed design scenario")
    ax_right.set_title(r"Cross-Scenario $M$ (* = violates $M > 0.05$)")

    for r in range(8):
        for c in range(8):
            val = m_mat[r, c]
            txt = f"{val:.3f}*" if v_mat[r, c] else f"{val:.3f}"
            weight = "bold" if v_mat[r, c] else "normal"
            text_color = "white" if val >= 0.072 else "black"
            ax_right.text(
                c, r, txt, ha="center", va="center", fontsize=7.6, fontweight=weight, color=text_color
            )

    cbar = fig.colorbar(im, ax=ax_right, fraction=0.046, pad=0.04)
    cbar.set_label(r"Evaluated $M(\pi)$", fontsize=9)

    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)


def main() -> None:
    pool = table_3_pool()
    op = paper_operating_point()
    scenarios = build_table_4_scenarios()
    pmfs = compute_scenario_pmfs(scenarios, pool)

    tail_df = analyze_tail_asymmetry_at_tau_030(pmfs, scenarios, pool, op)
    matrix_df = analyze_cross_scenario_misspecification(pmfs, pool, op)
    sweep_df = run_continuous_tau_sweep(pool, op)

    out_sim = PROJECT_ROOT / "results" / "simulations"
    out_fig = PROJECT_ROOT / "results" / "figures"
    out_sim.mkdir(parents=True, exist_ok=True)
    out_fig.mkdir(parents=True, exist_ok=True)

    tail_df.to_csv(out_sim / "m05_01_tail_comparison.csv", index=False)
    matrix_df.to_csv(out_sim / "m05_01_misspecification_matrix.csv", index=False)
    sweep_df.to_csv(out_sim / "m05_01_tau_sweep.csv", index=False)
    fig_path = out_fig / "m05_01_independence_vs_dependence.png"
    plot_m05_01_summary(sweep_df, matrix_df, fig_path, alpha=op.alpha)

    matrix_summary = (
        matrix_df.groupby("train_scenario", sort=False)
        .agg(
            deployed_policy=("deployed_policy", "first"),
            alpha_violations=("violates_alpha", "sum"),
            beta_violations=("violates_beta", "sum"),
            max_eval_M=("eval_M", "max"),
            max_cost_regret_J=("cost_regret_J", "max"),
        )
        .reset_index()
    )

    crit_rows = []
    for fam in ("Gaussian", "Clayton", "Gumbel"):
        sub = sweep_df[sweep_df["family"] == fam]
        viol = sub[sub["r1_violates_alpha"]]
        first_tau = float(viol["tau"].iloc[0]) if not viol.empty else None
        switches = sub["dapoa_policy"].loc[sub["dapoa_policy"].shift() != sub["dapoa_policy"]].tolist()
        crit_rows.append(
            {
                "family": fam,
                "first_r1_violation_tau": first_tau,
                "max_r1_M_at_060": float(sub["r1_M"].iloc[-1]),
                "policy_trajectory": " -> ".join(switches),
            }
        )
    crit_df = pd.DataFrame(crit_rows)

    print("=== Tail Asymmetry at Fixed tau = 0.30 (RQ3 H_3a) ===")
    print(tail_df.round(4).to_string(index=False))
    print("\n=== Cross-Scenario Robustness Summary (8x8 Transfer Across S0-S7) ===")
    print(matrix_summary.round(4).to_string(index=False))
    print("\n=== Continuous tau in [0, 0.60] Dependence Trajectory Summary (H_3b) ===")
    print(crit_df.to_string(index=False))
    print(f"\nSaved simulation CSVs to: {out_sim}")
    print(f"Saved validation figure to: {fig_path}")


if __name__ == "__main__":
    main()
