"""Sensitivity analysis for dependence-aware safeguard optimization.

Conducts four structured sensitivity experiments around the Table 3 / Eq. (4.1)-(4.2)
benchmark in Li, Xu, & Zhao (2026), ``arXiv:2611.00386v1``:

1. Asymmetric Gaussian dependence grid: (tau_0, tau_1) in {0.0, ..., 0.5}^2 (36 solves),
   tracking optimal policy transitions, J-cost savings, and R1 miss-constraint violations.
2. Cost & loss parameter sensitivity: sweeping reviewer cost c_4 in [0.5, 4.0] and miss
   penalty ell_M in [20, 500] on S1 (Gaussian) and S5 (Clayton), comparing the full
   27,388-policy space against the 92-policy baseline class.
3. One-at-a-time (OAT) safeguard quality perturbation: scaling each safeguard D_1..D_4 miss
   rate by [0.50, 0.75, 1.00, 1.25, 1.50, 2.00] under S1 and S5 (handling infeasibility).
4. Budget-constrained miss-risk Pareto frontier: sweeping K <= b for b in [0.20, 3.20]
   under objective O = M, beta = 0.10 across S0, S1, and S5 (full vs. baseline).

Exports four CSVs under ``results/simulations/m05_03_*.csv`` and a 2x2 summary figure
at ``results/figures/m05_03_sensitivity_panels.png``.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.copulas import (
    ClaytonCopula,
    GaussianCopula,
    equicorrelation_matrix,
    tau_to_clayton_theta,
    tau_to_elliptical_rho,
)
from src.optimization import (
    _routing_code_matrices,
    exhaustive_search_baseline,
    exhaustive_search_full,
)
from src.patterns import copula_to_pattern_pmf
from src.policies import OptimizationResult
from src.simulation import (
    OperatingPointSpec,
    SafeguardPoolSpec,
    build_table_4_scenarios,
    compute_scenario_pmfs,
    paper_operating_point,
    paper_table_5_policies,
    table_3_pool,
)

TAU_GRID_VALUES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
REVIEWER_COSTS_C4 = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
MISS_LOSSES_ELL_M = (20.0, 50.0, 100.0, 200.0, 500.0)
OAT_MULTIPLIERS = (0.50, 0.75, 1.00, 1.25, 1.50, 2.00)
PARETO_BUDGETS = tuple(float(x) for x in np.round(np.arange(0.20, 3.21, 0.20), 2))


def _warm_start_routing_caches() -> None:
    """Pre-build routing matrices for |F| in {1, 2, 3} before timing sweeps."""
    for f_len in (1, 2, 3):
        _routing_code_matrices(f_len)


def _extract_result_fields(res: OptimizationResult, prefix: str) -> dict[str, object]:
    """Flatten an OptimizationResult cleanly, returning NaNs on INFEASIBLE solves."""
    if res.status == "OPTIMAL" and res.policy is not None and res.metrics is not None:
        return {
            f"{prefix}_status": res.status,
            f"{prefix}_label": res.policy.label(one_based=True),
            f"{prefix}_class": res.policy_class,
            f"{prefix}_M": float(res.metrics.M),
            f"{prefix}_B": float(res.metrics.B),
            f"{prefix}_K": float(res.metrics.K),
            f"{prefix}_J": float(res.metrics.J),
        }
    return {
        f"{prefix}_status": res.status,
        f"{prefix}_label": "INFEASIBLE",
        f"{prefix}_class": "none",
        f"{prefix}_M": np.nan,
        f"{prefix}_B": np.nan,
        f"{prefix}_K": np.nan,
        f"{prefix}_J": np.nan,
    }


def _short_policy_label(label: str) -> str:
    """Compact policy label for dense 6x6 heatmap cells (<= 8 chars, no overflow)."""
    if label == "INFEASIBLE":
        return "INF"
    if len(label) <= 8:
        return label
    # Format selective policy S_sel(F=(...),h=k;B={...},Q={...}) cleanly as S*(F;k)
    if label.startswith("S_sel(F=(") and ";B={" in label:
        f_part = label.split("S_sel(F=(")[1].split("),h=")[0].replace(",", "")
        h_part = label.split("),h=")[1].split(";")[0]
        b_part = label.split(";B={")[1].split("}")[0]
        b_cnt = 0 if not b_part else len(b_part.split(","))
        return f"S{b_cnt}({f_part};{h_part})"
    return label[:8]


def run_asymmetric_tau_grid(
    pool: SafeguardPoolSpec,
    op: OperatingPointSpec,
) -> pd.DataFrame:
    """Solve all 36 Gaussian (tau_0, tau_1) pairs in {0.0, ..., 0.5}^2."""
    m = len(pool.names)
    r1 = paper_table_5_policies()["R1"]
    table5_by_policy = {pol: name for name, pol in paper_table_5_policies().items()}

    q0_by_tau: dict[float, np.ndarray] = {}
    q1_by_tau: dict[float, np.ndarray] = {}
    for tau in TAU_GRID_VALUES:
        rho = tau_to_elliptical_rho(tau)
        cop = GaussianCopula(equicorrelation_matrix(m, rho))
        q0_by_tau[tau] = copula_to_pattern_pmf(cop, pool.p0_block)
        q1_by_tau[tau] = copula_to_pattern_pmf(cop, pool.p1_block)

    rows: list[dict[str, object]] = []
    for tau0 in TAU_GRID_VALUES:
        q0 = q0_by_tau[tau0]
        for tau1 in TAU_GRID_VALUES:
            q1 = q1_by_tau[tau1]
            res = exhaustive_search_full(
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
            r1_m = r1.evaluate_metrics(q1, q0, pool.costs, op.omega, op.ell_m, op.ell_b)
            opt_fields = _extract_result_fields(res, "opt")
            table5_tag = (
                table5_by_policy.get(res.policy, "")
                if res.policy is not None
                else ""
            )
            j_sav = (
                float(r1_m.J - res.metrics.J)
                if res.status == "OPTIMAL" and res.metrics is not None
                else np.nan
            )
            j_sav_pct = float(100.0 * j_sav / r1_m.J) if not np.isnan(j_sav) else np.nan
            rows.append(
                {
                    "tau_0": float(tau0),
                    "tau_1": float(tau1),
                    **opt_fields,
                    "opt_table5_tag": table5_tag,
                    "r1_M": float(r1_m.M),
                    "r1_B": float(r1_m.B),
                    "r1_K": float(r1_m.K),
                    "r1_J": float(r1_m.J),
                    "r1_violates_alpha": bool(r1_m.M > op.alpha + 1e-9),
                    "r1_violates_beta": bool(r1_m.B > op.beta + 1e-9),
                    "j_savings_vs_r1": j_sav,
                    "j_savings_pct": j_sav_pct,
                }
            )
    return pd.DataFrame(rows)


def run_cost_and_loss_sensitivity(
    pmfs: dict[str, tuple[np.ndarray, np.ndarray]],
    pool: SafeguardPoolSpec,
    op: OperatingPointSpec,
    target_scenarios: tuple[str, ...] = ("S1", "S5"),
) -> pd.DataFrame:
    """Sweep reviewer cost c_4 and miss penalty ell_M for full vs. baseline search."""
    rows: list[dict[str, object]] = []

    sweep_specs: list[tuple[str, str, tuple[float, ...]]] = [
        ("reviewer_cost_c4", "c_4", REVIEWER_COSTS_C4),
        ("miss_loss_ell_m", "ell_M", MISS_LOSSES_ELL_M),
    ]

    for sweep_type, param_name, values in sweep_specs:
        for scenario in target_scenarios:
            q1, q0 = pmfs[scenario]
            for val in values:
                costs = pool.costs.copy()
                ell_m = op.ell_m
                if sweep_type == "reviewer_cost_c4":
                    costs[3] = float(val)
                else:
                    ell_m = float(val)

                res_full = exhaustive_search_full(
                    q1,
                    q0,
                    costs,
                    op.omega,
                    objective="J",
                    alpha=op.alpha,
                    beta=op.beta,
                    ell_m=ell_m,
                    ell_b=op.ell_b,
                )
                res_base = exhaustive_search_baseline(
                    q1,
                    q0,
                    costs,
                    op.omega,
                    objective="J",
                    alpha=op.alpha,
                    beta=op.beta,
                    ell_m=ell_m,
                    ell_b=op.ell_b,
                )
                full_f = _extract_result_fields(res_full, "full")
                base_f = _extract_result_fields(res_base, "base")

                gap = np.nan
                gap_pct = np.nan
                if (
                    res_full.status == "OPTIMAL"
                    and res_base.status == "OPTIMAL"
                    and res_full.metrics is not None
                    and res_base.metrics is not None
                ):
                    gap = float(res_base.metrics.J - res_full.metrics.J)
                    gap_pct = float(100.0 * gap / res_base.metrics.J)

                rows.append(
                    {
                        "sweep_type": sweep_type,
                        "param_name": param_name,
                        "param_value": float(val),
                        "scenario": scenario,
                        **full_f,
                        **base_f,
                        "full_vs_base_J_gap": gap,
                        "full_vs_base_J_pct": gap_pct,
                    }
                )
    return pd.DataFrame(rows)


def run_safeguard_quality_oat(
    pmfs: dict[str, tuple[np.ndarray, np.ndarray]],
    pool: SafeguardPoolSpec,
    op: OperatingPointSpec,
    target_scenarios: tuple[str, ...] = ("S1", "S5"),
) -> pd.DataFrame:
    """One-at-a-time scaling of each D_1..D_4 miss rate across [0.50x, 2.00x]."""
    m = len(pool.names)
    scenario_copulas = {
        "S1": GaussianCopula(equicorrelation_matrix(m, tau_to_elliptical_rho(0.3))),
        "S5": ClaytonCopula(m, tau_to_clayton_theta(0.3)),
    }

    rows: list[dict[str, object]] = []
    for scenario in target_scenarios:
        cop = scenario_copulas[scenario]
        q1_nom, q0_nom = pmfs[scenario]
        res_nom = exhaustive_search_full(
            q1_nom,
            q0_nom,
            pool.costs,
            op.omega,
            objective="J",
            alpha=op.alpha,
            beta=op.beta,
            ell_m=op.ell_m,
            ell_b=op.ell_b,
        )
        assert res_nom.metrics is not None
        nominal_j = float(res_nom.metrics.J)

        for sg_idx, sg_name in enumerate(pool.names):
            for mult in OAT_MULTIPLIERS:
                miss_mod = pool.miss_probs.copy()
                miss_mod[sg_idx] = float(np.clip(miss_mod[sg_idx] * mult, 1e-6, 1.0 - 1e-6))
                p1_mod = 1.0 - miss_mod
                q1_mod = copula_to_pattern_pmf(cop, p1_mod)

                res = exhaustive_search_full(
                    q1_mod,
                    q0_nom,
                    pool.costs,
                    op.omega,
                    objective="J",
                    alpha=op.alpha,
                    beta=op.beta,
                    ell_m=op.ell_m,
                    ell_b=op.ell_b,
                )
                fields = _extract_result_fields(res, "opt")
                opt_j = fields["opt_J"]
                delta_j = float(opt_j - nominal_j) if not np.isnan(opt_j) else np.nan
                delta_j_pct = (
                    float(100.0 * delta_j / nominal_j) if not np.isnan(delta_j) else np.nan
                )

                rows.append(
                    {
                        "scenario": scenario,
                        "safeguard": sg_name,
                        "safeguard_index": sg_idx + 1,
                        "multiplier": float(mult),
                        "perturbed_miss_prob": float(miss_mod[sg_idx]),
                        "nominal_J": nominal_j,
                        **fields,
                        "delta_J": delta_j,
                        "delta_J_pct": delta_j_pct,
                    }
                )
    return pd.DataFrame(rows)


def run_budget_pareto_frontier(
    pmfs: dict[str, tuple[np.ndarray, np.ndarray]],
    pool: SafeguardPoolSpec,
    op: OperatingPointSpec,
    target_scenarios: tuple[str, ...] = ("S0", "S1", "S5"),
) -> pd.DataFrame:
    """Compute cost-risk Pareto curves (min M subject to K <= b, B <= beta)."""
    rows: list[dict[str, object]] = []
    for scenario in target_scenarios:
        q1, q0 = pmfs[scenario]
        for budget in PARETO_BUDGETS:
            res_full = exhaustive_search_full(
                q1,
                q0,
                pool.costs,
                op.omega,
                objective="M",
                alpha=None,
                beta=op.beta,
                budget=budget,
                ell_m=op.ell_m,
                ell_b=op.ell_b,
            )
            res_base = exhaustive_search_baseline(
                q1,
                q0,
                pool.costs,
                op.omega,
                objective="M",
                alpha=None,
                beta=op.beta,
                budget=budget,
                ell_m=op.ell_m,
                ell_b=op.ell_b,
            )
            full_f = _extract_result_fields(res_full, "full")
            base_f = _extract_result_fields(res_base, "base")

            m_gap = np.nan
            if (
                res_full.status == "OPTIMAL"
                and res_base.status == "OPTIMAL"
                and res_full.metrics is not None
                and res_base.metrics is not None
            ):
                m_gap = float(res_base.metrics.M - res_full.metrics.M)

            rows.append(
                {
                    "scenario": scenario,
                    "budget": float(budget),
                    **full_f,
                    **base_f,
                    "m_gap_base_minus_full": m_gap,
                }
            )
    return pd.DataFrame(rows)


def _cell_annotation(row: pd.Series) -> str:
    """Compact two-line label inside each (tau_0, tau_1) cell."""
    tag = str(row["opt_table5_tag"]).strip()
    pol = tag if tag else _short_policy_label(str(row["opt_label"]))
    return f"{row['r1_M']:.3f}\n{pol}"


def plot_m05_03_panels(
    tau_df: pd.DataFrame,
    cost_df: pd.DataFrame,
    oat_df: pd.DataFrame,
    pareto_df: pd.DataFrame,
    op: OperatingPointSpec,
    fig_path: Path,
) -> Path:
    """Render 2x2 publication-grade sensitivity summary figure."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.4), dpi=180)
    plt.subplots_adjust(wspace=0.26, hspace=0.33, top=0.90, bottom=0.08, left=0.07, right=0.97)

    # ------------------------------------------------------------------
    # Panel A: Asymmetric (tau_0, tau_1) heatmap of R1 miss rate & opt rule
    # ------------------------------------------------------------------
    ax_a = axes[0, 0]
    taus = list(TAU_GRID_VALUES)
    n_t = len(taus)
    mat_r1_m = np.zeros((n_t, n_t), dtype=float)
    cell_labels = [["" for _ in range(n_t)] for _ in range(n_t)]
    viol_mask = np.zeros((n_t, n_t), dtype=bool)

    tau_lookup = {(round(r["tau_0"], 2), round(r["tau_1"], 2)): r for _, r in tau_df.iterrows()}
    for i, t1 in enumerate(taus):  # rows = tau_1 (y-axis)
        for j, t0 in enumerate(taus):  # cols = tau_0 (x-axis)
            row = tau_lookup[(round(t0, 2), round(t1, 2))]
            mat_r1_m[i, j] = float(row["r1_M"])
            viol_mask[i, j] = bool(row["r1_violates_alpha"])
            cell_labels[i][j] = _cell_annotation(row)

    im = ax_a.imshow(
        mat_r1_m,
        origin="lower",
        cmap="RdYlGn_r",
        vmin=0.015,
        vmax=0.145,
        aspect="auto",
    )
    cbar = fig.colorbar(im, ax=ax_a, fraction=0.046, pad=0.03)
    cbar.set_label(r"$M(\mathrm{R1})$ under $(\tau_0, \tau_1)$", fontsize=8.5)
    cbar.ax.tick_params(labelsize=8)

    for i in range(n_t):
        for j in range(n_t):
            txt_color = "white" if mat_r1_m[i, j] >= 0.11 else "#111827"
            weight = "bold" if viol_mask[i, j] else "normal"
            ax_a.text(
                j,
                i,
                cell_labels[i][j],
                ha="center",
                va="center",
                fontsize=7.3,
                color=txt_color,
                fontweight=weight,
            )
            if viol_mask[i, j]:
                rect = plt.Rectangle(
                    (j - 0.5, i - 0.5),
                    1.0,
                    1.0,
                    fill=False,
                    edgecolor="#7f1d1d",
                    linewidth=1.1,
                    linestyle="--",
                )
                ax_a.add_patch(rect)

    ax_a.set_xticks(range(n_t))
    ax_a.set_xticklabels([f"{t:.1f}" for t in taus], fontsize=8.5)
    ax_a.set_yticks(range(n_t))
    ax_a.set_yticklabels([f"{t:.1f}" for t in taus], fontsize=8.5)
    ax_a.set_xlabel(r"Safe-class Kendall's $\tau_0$", fontsize=9.5)
    ax_a.set_ylabel(r"Unsafe-class Kendall's $\tau_1$", fontsize=9.5)
    ax_a.set_title(
        r"A. Asymmetric Gaussian Grid: $M(\mathrm{R1})$ & Optimal Policy",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )

    # ------------------------------------------------------------------
    # Panel B: Reviewer cost c_4 sweep (Full Selective vs Baseline)
    # ------------------------------------------------------------------
    ax_b = axes[0, 1]
    c4_df = cost_df[cost_df["sweep_type"] == "reviewer_cost_c4"].copy()
    scen_colors = {"S1": "#1d4ed8", "S5": "#b91c1c"}
    scen_names = {"S1": "S1 Gaussian", "S5": "S5 Clayton"}

    for scen in ("S1", "S5"):
        sub = c4_df[c4_df["scenario"] == scen].sort_values("param_value")
        ax_b.plot(
            sub["param_value"],
            sub["base_J"],
            color=scen_colors[scen],
            linestyle="--",
            marker="s",
            markersize=5,
            linewidth=1.7,
            alpha=0.85,
            label=f"{scen_names[scen]} Baseline (92)",
        )
        ax_b.plot(
            sub["param_value"],
            sub["full_J"],
            color=scen_colors[scen],
            linestyle="-",
            marker="o",
            markersize=5.5,
            linewidth=2.2,
            label=f"{scen_names[scen]} Full Space (27,388)",
        )

    ax_b.axvline(2.0, color="#4b5563", linestyle=":", linewidth=1.2)
    ax_b.text(
        2.05,
        0.96,
        r"Nominal $c_4 = 2.0$",
        transform=ax_b.get_xaxis_transform(),
        fontsize=8,
        color="#374151",
        va="top",
    )
    ax_b.set_xlabel(r"Reviewer ($D_4$) Invocation Cost $c_4$", fontsize=9.5)
    ax_b.set_ylabel(r"Minimum Total Expected Cost $J^*$", fontsize=9.5)
    ax_b.set_title(
        r"B. Reviewer Cost Sensitivity ($O=J$, $\alpha=0.05$, $\beta=0.10$)",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax_b.grid(alpha=0.25, linestyle="--")
    ax_b.legend(loc="lower right", fontsize=8, frameon=True, facecolor="white", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel C: OAT Safeguard Quality Sensitivity (J* across D1..D4 multipliers)
    # ------------------------------------------------------------------
    ax_c = axes[1, 0]
    sg_colors = {
        "D1": "#2563eb",
        "D2": "#059669",
        "D3": "#d97706",
        "D4": "#dc2626",
    }
    sg_markers = {"D1": "o", "D2": "s", "D3": "^", "D4": "D"}

    for scen, lstyle, scen_tag in (("S1", "-", "S1"), ("S5", "--", "S5")):
        sub_s = oat_df[oat_df["scenario"] == scen]
        for sg in ("D1", "D2", "D3", "D4"):
            sub = sub_s[sub_s["safeguard"] == sg].sort_values("multiplier")
            feas = sub[sub["opt_status"] == "OPTIMAL"]
            infeas = sub[sub["opt_status"] != "OPTIMAL"]
            label = f"{sg} ({scen_tag})"
            ax_c.plot(
                feas["multiplier"],
                feas["opt_J"],
                color=sg_colors[sg],
                linestyle=lstyle,
                marker=sg_markers[sg],
                markersize=4.8,
                linewidth=1.8 if scen == "S1" else 1.5,
                alpha=0.95 if scen == "S1" else 0.78,
                label=label,
            )
            if not infeas.empty:
                last_ok_y = float(feas["opt_J"].iloc[-1]) if not feas.empty else 3.0
                for _, inf_row in infeas.iterrows():
                    ax_c.scatter(
                        [inf_row["multiplier"]],
                        [last_ok_y + 0.08],
                        marker="x",
                        s=55,
                        color=sg_colors[sg],
                        linewidths=1.8,
                        zorder=6,
                    )

    ax_c.axvline(1.0, color="#4b5563", linestyle=":", linewidth=1.2)
    ax_c.text(
        1.02,
        0.04,
        "Nominal (1.0x)",
        transform=ax_c.get_xaxis_transform(),
        fontsize=8,
        color="#374151",
    )
    has_infeas = bool((oat_df["opt_status"] != "OPTIMAL").any())
    status_note = "× = Infeasible" if has_infeas else "All 48 OAT points feasible"
    ax_c.text(
        0.98,
        0.04,
        status_note,
        transform=ax_c.transAxes,
        fontsize=8,
        color="#7f1d1d" if has_infeas else "#065f46",
        ha="right",
        fontweight="bold",
    )
    ax_c.set_xticks(OAT_MULTIPLIERS)
    ax_c.set_xticklabels([f"{m:.2f}x" for m in OAT_MULTIPLIERS], fontsize=8.5)
    ax_c.set_xlabel("Safeguard Miss-Rate Multiplier (OAT)", fontsize=9.5)
    ax_c.set_ylabel(r"Optimal Total Expected Cost $J^*$", fontsize=9.5)
    ax_c.set_title(
        r"C. OAT Safeguard Quality Perturbation (S1 Solid, S5 Dashed)",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax_c.grid(alpha=0.25, linestyle="--")
    ax_c.legend(
        loc="upper left",
        ncol=2,
        fontsize=7.6,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
    )

    # ------------------------------------------------------------------
    # Panel D: Cost-Risk Pareto Frontier (min M s.t. K <= b, B <= 0.10)
    # ------------------------------------------------------------------
    ax_d = axes[1, 1]
    p_colors = {"S0": "#374151", "S1": "#1d4ed8", "S5": "#b91c1c"}
    p_names = {"S0": "S0 Independence", "S1": "S1 Gaussian", "S5": "S5 Clayton"}

    for scen in ("S0", "S1", "S5"):
        sub = pareto_df[
            (pareto_df["scenario"] == scen) & (pareto_df["full_status"] == "OPTIMAL")
        ].sort_values("budget")
        ax_d.plot(
            sub["budget"],
            sub["full_M"],
            color=p_colors[scen],
            linestyle="-",
            marker="o",
            markersize=4.8,
            linewidth=2.1,
            label=f"{p_names[scen]} Full",
        )
        if scen in ("S1", "S5"):
            sub_b = pareto_df[
                (pareto_df["scenario"] == scen) & (pareto_df["base_status"] == "OPTIMAL")
            ].sort_values("budget")
            ax_d.plot(
                sub_b["budget"],
                sub_b["base_M"],
                color=p_colors[scen],
                linestyle=":",
                marker="^",
                markersize=4.2,
                linewidth=1.5,
                alpha=0.82,
                label=f"{p_names[scen]} Baseline",
            )

    ax_d.axhline(op.alpha, color="#dc2626", linestyle="--", linewidth=1.2, label=r"Target $\alpha = 0.05$")
    ax_d.axvline(op.budget, color="#4b5563", linestyle="-.", linewidth=1.1, label=r"Benchmark $b = 2.0$")
    ax_d.set_xlabel(r"Screening Cost Budget $b$ ($K(\pi) \leq b$)", fontsize=9.5)
    ax_d.set_ylabel(r"Minimum Miss Probability $M^*$", fontsize=9.5)
    ax_d.set_title(
        r"D. Cost-Risk Pareto Frontier ($O=M$, $\beta=0.10$)",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax_d.grid(alpha=0.25, linestyle="--")
    ax_d.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(
        "Sensitivity Analysis: Asymmetric Dependence, Economics, Quality & Budget Frontiers",
        fontsize=13.0,
        fontweight="bold",
        y=0.965,
    )
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    return fig_path


def main() -> None:
    """Execute all sensitivity sweeps, export CSVs, and render summary figure."""
    _warm_start_routing_caches()
    pool = table_3_pool()
    op = paper_operating_point()
    scenarios = build_table_4_scenarios()
    pmfs = compute_scenario_pmfs(scenarios, pool)

    out_dir = PROJECT_ROOT / "results" / "simulations"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = PROJECT_ROOT / "results" / "figures" / "m05_03_sensitivity_panels.png"

    tau_df = run_asymmetric_tau_grid(pool, op)
    cost_df = run_cost_and_loss_sensitivity(pmfs, pool, op)
    oat_df = run_safeguard_quality_oat(pmfs, pool, op)
    pareto_df = run_budget_pareto_frontier(pmfs, pool, op)

    tau_csv = out_dir / "m05_03_asymmetric_tau.csv"
    cost_csv = out_dir / "m05_03_cost_loss.csv"
    oat_csv = out_dir / "m05_03_safeguard_oat.csv"
    pareto_csv = out_dir / "m05_03_budget_pareto.csv"

    tau_df.to_csv(tau_csv, index=False)
    cost_df.to_csv(cost_csv, index=False)
    oat_df.to_csv(oat_csv, index=False)
    pareto_df.to_csv(pareto_csv, index=False)

    plot_m05_03_panels(tau_df, cost_df, oat_df, pareto_df, op, fig_path)

    # Concise verification summary
    n_r1_viol = int(tau_df["r1_violates_alpha"].sum())
    n_tau_feas = int((tau_df["opt_status"] == "OPTIMAL").sum())
    unique_opt = int(tau_df[tau_df["opt_status"] == "OPTIMAL"]["opt_label"].nunique())
    max_j_sav_pct = float(tau_df["j_savings_pct"].max())

    print("=== Sensitivity Analysis Summary ===")
    print(
        f"[1] Asymmetric (tau_0, tau_1) grid (36 pts): feasible={n_tau_feas}/36, "
        f"R1 alpha-violations={n_r1_viol}/36, distinct opt policies={unique_opt}, "
        f"max J savings vs R1={max_j_sav_pct:.2f}%"
    )
    c4_sub = cost_df[cost_df["sweep_type"] == "reviewer_cost_c4"]
    ell_sub = cost_df[cost_df["sweep_type"] == "miss_loss_ell_m"]
    print(
        f"[2] Cost/Loss sweeps: c_4 rows={len(c4_sub)} (max full-vs-base J gap="
        f"{c4_sub['full_vs_base_J_gap'].max():.4f}), ell_M rows={len(ell_sub)} "
        f"(max full-vs-base J gap={ell_sub['full_vs_base_J_gap'].max():.4f})"
    )
    n_oat_infeas = int((oat_df["opt_status"] != "OPTIMAL").sum())
    print(
        f"[3] OAT safeguard quality ({len(oat_df)} runs): optimal={len(oat_df) - n_oat_infeas}, "
        f"infeasible={n_oat_infeas}"
    )
    for scen in ("S0", "S1", "S5"):
        sub_p = pareto_df[pareto_df["scenario"] == scen]
        n_ok = int((sub_p["full_status"] == "OPTIMAL").sum())
        n_alpha_ok = int((sub_p["full_M"] <= op.alpha + 1e-9).sum())
        print(
            f"[4] Pareto {scen}: feasible budgets={n_ok}/{len(sub_p)}, "
            f"achieves M<=0.05 on {n_alpha_ok}/{len(sub_p)} budgets"
        )
    print(f"Exported CSVs to {out_dir} and figure to {fig_path}")


if __name__ == "__main__":
    main()
