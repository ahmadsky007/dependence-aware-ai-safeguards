"""Reproduce Figure 2 (p. 24): dependence-aware DAPOA vs. independence R1."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.optimization import dapoa_solve_full
from src.policies import PolicyType
from src.simulation import (
    build_table_4_scenarios,
    compute_scenario_pmfs,
    paper_operating_point,
    paper_table_5_policies,
    table_3_pool,
)


def _table5_name(pol: PolicyType, table5: dict[str, PolicyType]) -> str:
    for name, ref in table5.items():
        if pol == ref:
            return name
    return pol.label()


def compute_figure_2_data() -> pd.DataFrame:
    """Evaluate dependence-aware DAPOA vs. fixed S0-selected R1 across S0-S7."""
    pool = table_3_pool()
    op = paper_operating_point()
    scenarios = build_table_4_scenarios()
    pmfs = compute_scenario_pmfs(scenarios, pool)
    table5 = dict(paper_table_5_policies())

    q1_s0, q0_s0 = pmfs["S0"]
    s0_opt = dapoa_solve_full(
        q1_s0,
        q0_s0,
        pool.costs,
        op.omega,
        objective="J",
        alpha=op.alpha,
        beta=op.beta,
        ell_m=op.ell_m,
        ell_b=op.ell_b,
    )
    assert s0_opt.status == "OPTIMAL" and s0_opt.policy is not None
    r1 = s0_opt.policy
    assert r1 == table5["R1"]

    rows: list[dict[str, object]] = []
    for scen_id, (q1, q0) in pmfs.items():
        dep = dapoa_solve_full(
            q1,
            q0,
            pool.costs,
            op.omega,
            objective="J",
            alpha=op.alpha,
            beta=op.beta,
            ell_m=op.ell_m,
            ell_b=op.ell_b,
        )
        assert dep.status == "OPTIMAL" and dep.policy is not None and dep.metrics is not None
        ind_m = r1.evaluate_metrics(q1, q0, pool.costs, op.omega, op.ell_m, op.ell_b)

        dep_feasible = bool(
            dep.metrics.M <= op.alpha + 1e-7 and dep.metrics.B <= op.beta + 1e-7
        )
        ind_violates_alpha = bool(ind_m.M > op.alpha)

        rows.append(
            {
                "scenario": scen_id,
                "copula": scenarios[scen_id].copula_family,
                "dep_policy": _table5_name(dep.policy, table5),
                "dep_M": float(dep.metrics.M),
                "dep_B": float(dep.metrics.B),
                "dep_K": float(dep.metrics.K),
                "dep_J": float(dep.metrics.J),
                "ind_policy": "R1",
                "ind_M": float(ind_m.M),
                "ind_B": float(ind_m.B),
                "ind_K": float(ind_m.K),
                "ind_J": float(ind_m.J),
                "dep_feasible": dep_feasible,
                "ind_violates_alpha": ind_violates_alpha,
                "miss_excess_over_alpha": float(ind_m.M - op.alpha),
                "j_diff_ind_minus_dep": float(ind_m.J - dep.metrics.J),
            }
        )

    df = pd.DataFrame(rows)

    # Verify headline empirical findings (pp. 23-24, Figure 2)
    assert bool(df["dep_feasible"].all()), "Dependence-aware DAPOA must satisfy constraints in all 8 scenarios."
    violated = df.loc[df["ind_violates_alpha"], "scenario"].tolist()
    assert violated == ["S1", "S2", "S4", "S5", "S6", "S7"], f"Unexpected violations: {violated}"

    by_scen = df.set_index("scenario")
    assert abs(float(by_scen.loc["S0", "ind_M"]) - 0.0342) <= 1e-4
    assert abs(float(by_scen.loc["S5", "ind_M"]) - 0.0905) <= 1e-4
    assert abs(float(by_scen.loc["S3", "ind_J"]) - 1.4918) <= 1e-4
    return df


def plot_figure_2(df: pd.DataFrame, fig_path: Path, alpha: float = 0.05) -> None:
    """Render Figure 2 reproduction comparing dependence-aware vs. independence-selected R1."""
    x = np.arange(len(df))
    dep_m = df["dep_M"].to_numpy(dtype=float)
    ind_m = df["ind_M"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=200)

    # Risk-violation region above alpha = 0.05
    ax.axhspan(alpha, 0.118, color="#fde2e2", alpha=0.55, zorder=0, label=r"Constraint violation ($M > 0.05$)")
    ax.axhline(alpha, color="#b22222", linestyle="--", linewidth=1.4, zorder=1, label=r"Miss threshold $\alpha = 0.05$")

    # Vertical connectors showing the dependence miss gap per scenario
    for xi, dm, im in zip(x, dep_m, ind_m):
        if abs(im - dm) > 1e-5:
            ax.plot([xi, xi], [dm, im], color="#888888", linewidth=1.1, alpha=0.75, zorder=2)

    ax.scatter(
        x,
        dep_m,
        s=75,
        marker="o",
        color="#1f77b4",
        edgecolor="#0f3c5c",
        linewidth=0.9,
        zorder=4,
        label="Selected using dependence model (R1–R5)",
    )
    ax.scatter(
        x,
        ind_m,
        s=75,
        marker="s",
        color="#ff7f0e",
        edgecolor="#8c3b00",
        linewidth=0.9,
        zorder=4,
        label="Selected assuming independence (fixed R1)",
    )

    for xi, dm, im in zip(x, dep_m, ind_m):
        if abs(im - dm) < 1e-5:
            ax.annotate(
                f"{dm:.4f}",
                (xi, dm),
                textcoords="offset points",
                xytext=(0, -13),
                ha="center",
                va="top",
                fontsize=8,
                color="#222222",
            )
        elif im >= dm:
            ax.annotate(
                f"{im:.4f}",
                (xi, im),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                va="bottom",
                fontsize=8,
                color="#8c3b00",
            )
            ax.annotate(
                f"{dm:.4f}",
                (xi, dm),
                textcoords="offset points",
                xytext=(0, -10),
                ha="center",
                va="top",
                fontsize=8,
                color="#0f3c5c",
            )
        else:
            ax.annotate(
                f"{dm:.4f}",
                (xi, dm),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                va="bottom",
                fontsize=8,
                color="#0f3c5c",
            )
            ax.annotate(
                f"{im:.4f}",
                (xi, im),
                textcoords="offset points",
                xytext=(0, -10),
                ha="center",
                va="top",
                fontsize=8,
                color="#8c3b00",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(df["scenario"].tolist(), fontsize=10)
    ax.set_ylim(0.0, 0.118)
    ax.set_xlim(-0.5, len(df) - 0.5)
    ax.set_xlabel("Scenario (Table 4)", fontsize=10)
    ax.set_ylabel("Evaluated security-miss probability $M(\\pi)$", fontsize=10)
    ax.set_title(
        "Reproduction of Figure 2: Dependence-Aware Policies vs. Independence Assumption (6/8 Violations)",
        fontsize=11,
        pad=10,
    )
    ax.grid(axis="y", alpha=0.28)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)


def main() -> None:
    df = compute_figure_2_data()
    out_dir = PROJECT_ROOT / "results" / "simulations"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "figure_2_data.csv"
    fig_path = out_dir / "figure_2_reproduction.png"
    df.to_csv(csv_path, index=False)
    plot_figure_2(df, fig_path)

    cols = [
        "scenario",
        "copula",
        "dep_policy",
        "dep_M",
        "dep_J",
        "ind_M",
        "ind_B",
        "ind_J",
        "dep_feasible",
        "ind_violates_alpha",
    ]
    print("=== Figure 2 Reproduction (p. 24) ===")
    print(df[cols].to_string(index=False))
    n_viol = int(df["ind_violates_alpha"].sum())
    print(f"\nIndependence R1 violates M <= 0.05 in {n_viol}/{len(df)} scenarios.")
    print(f"Saved data CSV to:  {csv_path}")
    print(f"Saved Figure 2 to:  {fig_path}")


if __name__ == "__main__":
    main()
