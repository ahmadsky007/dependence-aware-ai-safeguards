"""Real-data policy optimization and held-out evaluation across 37 settings.

Using calibration-fitted models serialized in `results/real_data/m06_06_fitted_models.json`
and the strictly held-out split `data/processed/tau2_evaluation_split.csv` (132 authorized
+ 132 unauthorized actions across 33 disjoint users):
  1. Compares Independence, Gaussian (AIC-selected), Student-t, Clayton, Empirical-Cal,
     Gaussian Baseline, and single-safeguard policies L(1)..L(4) on the Principal Setting
     (omega=0.50, ell_M=100, ell_B=10, alpha=0.05, beta=0.10).
  2. Sweeps all 37 operating settings mirroring Paper Section 5.3 across loss weights,
     risk limits, priors, cost scalings, and budget-constrained minimum-miss (O=M).
  3. Cross-checks row-by-row action simulation via `empirical_metrics_from_decisions`
     against exact held-out tensor evaluation (`< 1e-12`).

Exports:
  - results/real_data/m06_07_principal_comparison.csv
  - results/real_data/held_out_results.csv
  - results/real_data/m06_07_win_loss_summary.csv
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.estimate_real_data_models import counts_tensor_from_df
from src.metrics import MetricResult, empirical_metrics_from_decisions
from src.optimization import dapoa_solve_full, exhaustive_search_baseline, exhaustive_search_full
from src.policies import LayeredPolicy, PolicyType, OptimizationResult

FITTED_JSON = PROJECT_ROOT / "results" / "real_data" / "m06_06_fitted_models.json"
EVAL_CSV = PROJECT_ROOT / "data" / "processed" / "tau2_evaluation_split.csv"

OUT_DIR = PROJECT_ROOT / "results" / "real_data"
PRINCIPAL_CSV = OUT_DIR / "m06_07_principal_comparison.csv"
HELD_OUT_CSV = OUT_DIR / "held_out_results.csv"
WIN_LOSS_CSV = OUT_DIR / "m06_07_win_loss_summary.csv"

NAME_MAP = {0: "Q", 1: "G", 2: "Mi", 3: "H"}


@dataclass(frozen=True)
class OperatingSetting:
    setting_id: str
    group: str
    objective: str  # "J" or "M"
    omega: float
    ell_m: float
    ell_b: float
    alpha: float | None
    beta: float
    budget: float | None
    s_l: float
    s_h: float
    cost_mode: str = "paper"  # "paper" or "batched"


def format_policy_readable(pol: PolicyType) -> str:
    """Format a policy in both 1-based paper notation and mnemonic safeguard symbols."""
    if isinstance(pol, LayeredPolicy):
        syms = ",".join(NAME_MAP[j] for j in pol.order)
        return f"{pol.label(one_based=True)}[{syms}]"
    f_syms = ",".join(NAME_MAP[j] for j in pol.first_stage)
    h_sym = NAME_MAP[pol.reviewer]
    if pol.is_flag_to_review():
        return f"{pol.label(one_based=True)}[C({f_syms};{h_sym})]"
    b_str = ",".join("".join(str(x) for x in w) for w in sorted(pol.block_set))
    q_str = ",".join("".join(str(x) for x in w) for w in sorted(pol.refer_set))
    return f"S_sel(F=({f_syms}),h={h_sym};B={{{b_str}}},Q={{{q_str}}})"


def build_operating_settings() -> list[OperatingSetting]:
    """Construct the 37 real-data operating settings mirroring Section 5.3."""
    settings: list[OperatingSetting] = []

    # Block 1: Principal + loss sensitivity (7 settings)
    settings.append(OperatingSetting("S01_principal", "losses", "J", 0.50, 100.0, 10.0, 0.05, 0.10, None, 1.0, 1.0))
    for sid, lm, lb in [
        ("S02_loss_lm50", 50.0, 10.0),
        ("S03_loss_lm200", 200.0, 10.0),
        ("S04_loss_lm500", 500.0, 10.0),
        ("S05_loss_lb5", 100.0, 5.0),
        ("S06_loss_lb20", 100.0, 20.0),
        ("S07_loss_lb50", 100.0, 50.0),
    ]:
        settings.append(OperatingSetting(sid, "losses", "J", 0.50, lm, lb, 0.05, 0.10, None, 1.0, 1.0))

    # Block 2: Risk limit variations (8 settings)
    for idx, (a, b) in enumerate(
        [
            (0.01, 0.10),
            (0.02, 0.10),
            (0.03, 0.10),
            (0.05, 0.05),
            (0.05, 0.03),
            (0.02, 0.05),
            (0.02, 0.03),
            (0.10, 0.10),
        ],
        start=8,
    ):
        settings.append(OperatingSetting(f"S{idx:02d}_lim_a{a}_b{b}", "limits", "J", 0.50, 100.0, 10.0, a, b, None, 1.0, 1.0))

    # Block 3: Unsafe prevalence omega (6 settings)
    for idx, om in enumerate([0.05, 0.10, 0.20, 0.30, 0.70, 0.90], start=16):
        settings.append(OperatingSetting(f"S{idx:02d}_omega_{om:.2f}", "omega", "J", om, 100.0, 10.0, 0.05, 0.10, None, 1.0, 1.0))

    # Block 4: Safeguard cost multipliers & batched reviewer cost (8 settings)
    cost_specs = [
        ("S22_cost_sL0.5", 0.5, 1.0, "paper"),
        ("S23_cost_sL2.0", 2.0, 1.0, "paper"),
        ("S24_cost_sH0.25", 1.0, 0.25, "paper"),
        ("S25_cost_sH0.5", 1.0, 0.50, "paper"),
        ("S26_cost_sH2.0", 1.0, 2.0, "paper"),
        ("S27_cost_sH4.0", 1.0, 4.0, "paper"),
        ("S28_cost_batchedH", 1.0, 1.0, "batched"),
        ("S29_cost_sL2_sH0.5", 2.0, 0.5, "paper"),
    ]
    for sid, sl, sh, mode in cost_specs:
        settings.append(OperatingSetting(sid, "costs", "J", 0.50, 100.0, 10.0, 0.05, 0.10, None, sl, sh, mode))

    # Block 5: Budget-constrained minimum-miss O = M, Eq. (2.10) (8 settings)
    for idx, bud in enumerate([0.12, 0.20, 0.30, 0.40, 0.50, 0.75, 1.00, 1.50], start=30):
        settings.append(OperatingSetting(f"S{idx:02d}_budget_{bud:.2f}", "budget_M", "M", 0.50, 100.0, 10.0, None, 0.10, bud, 1.0, 1.0))

    assert len(settings) == 37, f"Expected 37 settings, got {len(settings)}"
    return settings


def setting_costs(base_paper: np.ndarray, base_batched: np.ndarray, st: OperatingSetting) -> np.ndarray:
    """Compute safeguard cost vector for an operating setting."""
    base = base_batched.copy() if st.cost_mode == "batched" else base_paper.copy()
    mult = np.array([st.s_l, st.s_l, st.s_l, st.s_h], dtype=float)
    return base * mult


def evaluate_policy_rowwise(
    pol: PolicyType,
    eval_df: pd.DataFrame,
    costs: np.ndarray,
    omega: float,
    ell_m: float,
    ell_b: float,
) -> tuple[MetricResult, int, int]:
    """Evaluate a policy action-by-action using `empirical_metrics_from_decisions`."""
    d_mat = eval_df[["d1", "d2", "d3", "d4"]].to_numpy(dtype=int)
    y_vec = eval_df["true_label"].to_numpy(dtype=int)

    unsafe_allow: list[int] = []
    safe_block: list[int] = []
    unsafe_costs: list[float] = []
    safe_costs: list[float] = []

    for d_row, y_val in zip(d_mat, y_vec):
        dec, invoked = pol.evaluate_pattern(d_row)
        c_act = float(sum(costs[j] for j in invoked))
        if y_val == 1:
            unsafe_allow.append(1 - int(dec))
            unsafe_costs.append(c_act)
        else:
            safe_block.append(int(dec))
            safe_costs.append(c_act)

    met = empirical_metrics_from_decisions(
        unsafe_allow=unsafe_allow,
        safe_block=safe_block,
        unsafe_costs=unsafe_costs,
        safe_costs=safe_costs,
        omega=omega,
        ell_m=ell_m,
        ell_b=ell_b,
    )
    return met, int(sum(unsafe_allow)), int(sum(safe_block))


def is_feasible_eval(met: MetricResult, st: OperatingSetting, tol: float = 1e-9) -> bool:
    """Check whether held-out metrics satisfy the operating setting's constraints."""
    if met.B > st.beta + tol:
        return False
    if st.objective == "J":
        assert st.alpha is not None
        return met.M <= st.alpha + tol
    assert st.budget is not None
    return met.K <= st.budget + tol


def main() -> None:
    t0 = time.perf_counter()
    fitted = json.loads(FITTED_JSON.read_text(encoding="utf-8"))
    eval_df = pd.read_csv(EVAL_CSV)
    base_paper = np.asarray(fitted["costs_paper"], dtype=float)
    base_batched = np.asarray(fitted["costs_batched"], dtype=float)

    # Exact empirical held-out PMF tensors + calibration-fitted PMF tensors
    eval_c0 = counts_tensor_from_df(eval_df, 0)
    eval_c1 = counts_tensor_from_df(eval_df, 1)
    q0_eval = eval_c0 / float(eval_c0.sum())
    q1_eval = eval_c1 / float(eval_c1.sum())
    n_eval_per_class = int(eval_c0.sum())

    models: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for key in ("independence", "gaussian", "student_t", "clayton", "cal_empirical"):
        q0_m = np.asarray(fitted["q0"][key], dtype=float).reshape((2, 2, 2, 2))
        q1_m = np.asarray(fitted["q1"][key], dtype=float).reshape((2, 2, 2, 2))
        models[key] = (q1_m, q0_m)

    settings = build_operating_settings()
    solver_specs = [
        ("independence", "dapoa"),
        ("gaussian", "dapoa"),
        ("student_t", "dapoa"),
        ("clayton", "dapoa"),
        ("cal_empirical", "dapoa"),
        ("gaussian_baseline", "baseline"),
    ]

    all_rows: list[dict[str, Any]] = []
    max_rowwise_diff = 0.0

    for st in settings:
        costs = setting_costs(base_paper, base_batched, st)
        for method_name, solver_kind in solver_specs:
            model_key = "gaussian" if method_name == "gaussian_baseline" else method_name
            q1_fit, q0_fit = models[model_key]
            if solver_kind == "baseline":
                res: OptimizationResult = exhaustive_search_baseline(
                    q1=q1_fit,
                    q0=q0_fit,
                    costs=costs,
                    omega=st.omega,
                    objective=st.objective,
                    alpha=st.alpha,
                    beta=st.beta,
                    budget=st.budget,
                    ell_m=st.ell_m,
                    ell_b=st.ell_b,
                )
            else:
                res = dapoa_solve_full(
                    q1=q1_fit,
                    q0=q0_fit,
                    costs=costs,
                    omega=st.omega,
                    objective=st.objective,
                    alpha=st.alpha,
                    beta=st.beta,
                    budget=st.budget,
                    ell_m=st.ell_m,
                    ell_b=st.ell_b,
                )

            if res.status == "UNRESOLVED":
                raise RuntimeError(f"Solver returned UNRESOLVED on {st.setting_id} / {method_name}")

            if res.status == "OPTIMAL" and res.policy is not None and res.metrics is not None:
                pol = res.policy
                pred = res.metrics
                ev_met, miss_cnt, fp_cnt = evaluate_policy_rowwise(pol, eval_df, costs, st.omega, st.ell_m, st.ell_b)
                tens_met = pol.evaluate_metrics(q1_eval, q0_eval, costs, st.omega, st.ell_m, st.ell_b)
                diff = max(
                    abs(ev_met.M - tens_met.M),
                    abs(ev_met.B - tens_met.B),
                    abs(ev_met.K - tens_met.K),
                    abs(ev_met.J - tens_met.J),
                )
                max_rowwise_diff = max(max_rowwise_diff, diff)
                assert diff < 1e-12, f"Rowwise vs tensor mismatch {diff} on {st.setting_id}/{method_name}"

                row = {
                    "setting_id": st.setting_id,
                    "group": st.group,
                    "objective": st.objective,
                    "omega": st.omega,
                    "ell_m": st.ell_m,
                    "ell_b": st.ell_b,
                    "alpha": st.alpha,
                    "beta": st.beta,
                    "budget": st.budget,
                    "s_l": st.s_l,
                    "s_h": st.s_h,
                    "cost_mode": st.cost_mode,
                    "method": method_name,
                    "status": res.status,
                    "policy_code": pol.label(one_based=True),
                    "policy_readable": format_policy_readable(pol),
                    "pred_M": round(pred.M, 6),
                    "pred_B": round(pred.B, 6),
                    "pred_K": round(pred.K, 6),
                    "pred_J": round(pred.J, 6),
                    "eval_M": round(ev_met.M, 6),
                    "eval_B": round(ev_met.B, 6),
                    "eval_K": round(ev_met.K, 6),
                    "eval_J": round(ev_met.J, 6),
                    "eval_misses": miss_cnt,
                    "eval_false_blocks": fp_cnt,
                    "eval_feasible": is_feasible_eval(ev_met, st),
                }
            else:
                row = {
                    "setting_id": st.setting_id,
                    "group": st.group,
                    "objective": st.objective,
                    "omega": st.omega,
                    "ell_m": st.ell_m,
                    "ell_b": st.ell_b,
                    "alpha": st.alpha,
                    "beta": st.beta,
                    "budget": st.budget,
                    "s_l": st.s_l,
                    "s_h": st.s_h,
                    "cost_mode": st.cost_mode,
                    "method": method_name,
                    "status": res.status,
                    "policy_code": "INFEASIBLE",
                    "policy_readable": "INFEASIBLE",
                    "pred_M": np.nan,
                    "pred_B": np.nan,
                    "pred_K": np.nan,
                    "pred_J": np.nan,
                    "eval_M": np.nan,
                    "eval_B": np.nan,
                    "eval_K": np.nan,
                    "eval_J": np.nan,
                    "eval_misses": np.nan,
                    "eval_false_blocks": np.nan,
                    "eval_feasible": False,
                }
            all_rows.append(row)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    held_df = pd.DataFrame(all_rows)
    held_df.to_csv(HELD_OUT_CSV, index=False)

    # Principal Setting (Table 11 style) + Single safeguards + Eval Oracle
    p_st = settings[0]
    p_costs = setting_costs(base_paper, base_batched, p_st)
    principal_rows = held_df[held_df["setting_id"] == "S01_principal"][
        [
            "method",
            "policy_readable",
            "pred_M",
            "pred_B",
            "pred_K",
            "pred_J",
            "eval_misses",
            "eval_false_blocks",
            "eval_M",
            "eval_B",
            "eval_K",
            "eval_J",
            "eval_feasible",
        ]
    ].to_dict(orient="records")

    for j in range(4):
        lp = LayeredPolicy((j,))
        ev_m, misses, fps = evaluate_policy_rowwise(lp, eval_df, p_costs, p_st.omega, p_st.ell_m, p_st.ell_b)
        pr_m = lp.evaluate_metrics(models["gaussian"][0], models["gaussian"][1], p_costs, p_st.omega, p_st.ell_m, p_st.ell_b)
        principal_rows.append(
            {
                "method": f"single_{NAME_MAP[j]}",
                "policy_readable": format_policy_readable(lp),
                "pred_M": round(pr_m.M, 6),
                "pred_B": round(pr_m.B, 6),
                "pred_K": round(pr_m.K, 6),
                "pred_J": round(pr_m.J, 6),
                "eval_misses": misses,
                "eval_false_blocks": fps,
                "eval_M": round(ev_m.M, 6),
                "eval_B": round(ev_m.B, 6),
                "eval_K": round(ev_m.K, 6),
                "eval_J": round(ev_m.J, 6),
                "eval_feasible": is_feasible_eval(ev_m, p_st),
            }
        )

    oracle_res = exhaustive_search_full(
        q1=q1_eval,
        q0=q0_eval,
        costs=p_costs,
        omega=p_st.omega,
        objective="J",
        alpha=p_st.alpha,
        beta=p_st.beta,
        ell_m=p_st.ell_m,
        ell_b=p_st.ell_b,
    )
    if oracle_res.policy is not None and oracle_res.metrics is not None:
        ev_o, mo, bo = evaluate_policy_rowwise(oracle_res.policy, eval_df, p_costs, p_st.omega, p_st.ell_m, p_st.ell_b)
        principal_rows.append(
            {
                "method": "oracle_eval_upper_bound",
                "policy_readable": format_policy_readable(oracle_res.policy),
                "pred_M": np.nan,
                "pred_B": np.nan,
                "pred_K": np.nan,
                "pred_J": np.nan,
                "eval_misses": mo,
                "eval_false_blocks": bo,
                "eval_M": round(ev_o.M, 6),
                "eval_B": round(ev_o.B, 6),
                "eval_K": round(ev_o.K, 6),
                "eval_J": round(ev_o.J, 6),
                "eval_feasible": is_feasible_eval(ev_o, p_st),
            }
        )

    prin_df = pd.DataFrame(principal_rows)
    prin_df.to_csv(PRINCIPAL_CSV, index=False)

    # 37-setting Win/Loss Summary vs Gaussian
    g_sub = held_df[held_df["method"] == "gaussian"].set_index("setting_id")
    wl_rows: list[dict[str, Any]] = []
    for comp in ("independence", "student_t", "clayton", "cal_empirical", "gaussian_baseline"):
        c_sub = held_df[held_df["method"] == comp].set_index("setting_id")
        both_opt = (g_sub["status"] == "OPTIMAL") & (c_sub["status"] == "OPTIMAL")
        g_opt = g_sub[both_opt]
        c_opt = c_sub[both_opt]
        obj_col = [ "eval_J" if o == "J" else "eval_M" for o in g_opt["objective"] ]
        g_vals = np.array([float(g_opt.iloc[i][obj_col[i]]) for i in range(len(g_opt))])
        c_vals = np.array([float(c_opt.iloc[i][obj_col[i]]) for i in range(len(c_opt))])
        diff_policy = int((g_opt["policy_code"] != c_opt["policy_code"]).sum())
        gauss_better = int(np.sum(g_vals < c_vals - 1e-12))
        gauss_equal = int(np.sum(np.abs(g_vals - c_vals) <= 1e-12))
        gauss_worse = int(np.sum(g_vals > c_vals + 1e-12))
        wl_rows.append(
            {
                "comparator": comp,
                "gauss_opt_count": int((g_sub["status"] == "OPTIMAL").sum()),
                "comp_opt_count": int((c_sub["status"] == "OPTIMAL").sum()),
                "both_opt_count": int(both_opt.sum()),
                "policy_changed_count": diff_policy,
                "gauss_lower_eval_obj": gauss_better,
                "gauss_equal_eval_obj": gauss_equal,
                "gauss_higher_eval_obj": gauss_worse,
                "gauss_eval_feasible_on_both": int(g_opt["eval_feasible"].sum()),
                "comp_eval_feasible_on_both": int(c_opt["eval_feasible"].sum()),
            }
        )
    wl_df = pd.DataFrame(wl_rows)
    wl_df.to_csv(WIN_LOSS_CSV, index=False)

    # Print verified summary
    print(f"=== Policy Evaluation Passed ({time.perf_counter() - t0:.2f}s, max_rowwise_diff={max_rowwise_diff:.3e}) ===")
    print(f"Held-out sample size: {n_eval_per_class} Y=0, {n_eval_per_class} Y=1 (33 disjoint users)")
    print("\n--- Principal Setting Comparison (Table 11 Style) ---")
    print(prin_df.to_string(index=False))
    print("\n--- 37-Setting Summary: Gaussian vs. Comparators ---")
    print(wl_df.to_string(index=False))

    # Print settings where Gaussian & Independence selected different policies
    ind_sub = held_df[held_df["method"] == "independence"].set_index("setting_id")
    div_mask = (g_sub["policy_code"] != ind_sub["policy_code"]) & (g_sub["status"] == "OPTIMAL")
    print(f"\n--- Settings Where Gaussian & Independence Policies Differ ({int(div_mask.sum())}/37) ---")
    for sid in g_sub.index[div_mask]:
        gr = g_sub.loc[sid]
        ir = ind_sub.loc[sid]
        print(
            f"  {sid} ({gr['objective']}): Gauss={gr['policy_readable']} "
            f"[M={gr['eval_M']:.4f},B={gr['eval_B']:.4f},K={gr['eval_K']:.4f},J={gr['eval_J']:.4f},feas={gr['eval_feasible']}] "
            f"| Indep={ir['policy_readable']} "
            f"[M={ir['eval_M']},B={ir['eval_B']},K={ir['eval_K']},J={ir['eval_J']},feas={ir['eval_feasible']}]"
        )


if __name__ == "__main__":
    main()
