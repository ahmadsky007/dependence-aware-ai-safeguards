"""Reproduce Table 6 (p. 23) and Table 7 (p. 24) across Scenarios S0-S7."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.optimization import dapoa_solve_full
from src.policies import PolicyType, solve_optimal_baseline
from src.simulation import (
    OperatingPointSpec,
    SafeguardPoolSpec,
    build_table_4_scenarios,
    compute_scenario_pmfs,
    paper_operating_point,
    paper_table_5_policies,
    table_3_pool,
)

# Exact published values from Table 6 (p. 23)
PAPER_TABLE_6: dict[str, dict[str, object]] = {
    "S0": {"base_pol": "C(1,2;4)", "base": (0.0474, 0.0037, 1.0110, 1.5174), "full_pol": "R1", "full": (0.0342, 0.0107, 0.6475, 1.0865)},
    "S1": {"base_pol": "L(1,3)", "base": (0.0413, 0.0726, 0.7779, 1.8441), "full_pol": "R2", "full": (0.0488, 0.0230, 0.8071, 1.5017)},
    "S2": {"base_pol": "L(4)", "base": (0.0350, 0.0250, 2.0000, 2.5750), "full_pol": "R4", "full": (0.0490, 0.0105, 1.5555, 2.1399)},
    "S3": {"base_pol": "L(1,3)", "base": (0.0233, 0.0658, 0.7779, 1.6032), "full_pol": "R2", "full": (0.0297, 0.0326, 0.7831, 1.3740)},
    "S4": {"base_pol": "L(1,3)", "base": (0.0460, 0.0693, 0.7779, 1.8612), "full_pol": "R3", "full": (0.0485, 0.0385, 0.7617, 1.5938)},
    "S5": {"base_pol": "L(4)", "base": (0.0350, 0.0250, 2.0000, 2.5750), "full_pol": "R4", "full": (0.0490, 0.0102, 1.5550, 2.1369)},
    "S6": {"base_pol": "L(1,3)", "base": (0.0345, 0.0651, 0.7779, 1.7084), "full_pol": "R2", "full": (0.0432, 0.0275, 0.7843, 1.4635)},
    "S7": {"base_pol": "L(1,3)", "base": (0.0291, 0.0761, 0.7779, 1.7541), "full_pol": "R5", "full": (0.0418, 0.0388, 0.6194, 1.3873)},
}

# Exact published summary values from Table 7 (p. 24)
PAPER_TABLE_7: dict[str, dict[str, object]] = {
    "S0": {"full_pol": "R6", "full_M": 0.0018, "full_K": 1.4020, "ind_M": 0.0018},
    "S1": {"full_pol": "L(1,4)", "full_M": 0.0176, "full_K": 1.9780, "ind_M": 0.0189},
    "S2": {"full_pol": "L(1,4)", "full_M": 0.0271, "full_K": 1.9780, "ind_M": 0.0382},
    "S3": {"full_pol": "R6", "full_M": 0.0054, "full_K": 1.3451, "ind_M": 0.0054},
    "S4": {"full_pol": "L(1,4)", "full_M": 0.0201, "full_K": 1.9780, "ind_M": 0.0235},
    "S5": {"full_pol": "L(1,4)", "full_M": 0.0279, "full_K": 1.9780, "ind_M": 0.0380},
    "S6": {"full_pol": "R6", "full_M": 0.0112, "full_K": 1.3569, "ind_M": 0.0112},
    "S7": {"full_pol": "L(1,4)", "full_M": 0.0090, "full_K": 1.9780, "ind_M": 0.0144},
}


def _canonical_policy_name(
    pol: PolicyType,
    table5_map: Mapping[str, PolicyType],
) -> str:
    """Resolve policy to canonical Table 5/7 name (R1-R6) when matching, else .label()."""
    for name, ref_pol in table5_map.items():
        if pol == ref_pol:
            return name
    return pol.label()


def reproduce_table_6(
    pmfs: Mapping[str, tuple[np.ndarray, np.ndarray]],
    pool: SafeguardPoolSpec | None = None,
    op: OperatingPointSpec | None = None,
    tol: float = 1e-4,
) -> pd.DataFrame:
    """Reproduce all 8 scenarios of Table 6 (O = J, M <= 0.05, B <= 0.10, p. 23)."""
    pool_spec = table_3_pool() if pool is None else pool
    op_spec = paper_operating_point() if op is None else op
    table5 = paper_table_5_policies()

    rows: list[dict[str, object]] = []
    for scen_id, (q1, q0) in pmfs.items():
        base = solve_optimal_baseline(
            q1,
            q0,
            pool_spec.costs,
            op_spec.omega,
            objective="J",
            alpha=op_spec.alpha,
            beta=op_spec.beta,
            ell_m=op_spec.ell_m,
            ell_b=op_spec.ell_b,
        )
        full = dapoa_solve_full(
            q1,
            q0,
            pool_spec.costs,
            op_spec.omega,
            objective="J",
            alpha=op_spec.alpha,
            beta=op_spec.beta,
            ell_m=op_spec.ell_m,
            ell_b=op_spec.ell_b,
        )
        assert base.status == "OPTIMAL" and base.policy is not None and base.metrics is not None
        assert full.status == "OPTIMAL" and full.policy is not None and full.metrics is not None

        base_name = _canonical_policy_name(base.policy, table5)
        full_name = _canonical_policy_name(full.policy, table5)

        ref = PAPER_TABLE_6[scen_id]
        ref_base = ref["base"]  # type: ignore[index]
        ref_full = ref["full"]  # type: ignore[index]
        repro_base = (base.metrics.M, base.metrics.B, base.metrics.K, base.metrics.J)
        repro_full = (full.metrics.M, full.metrics.B, full.metrics.K, full.metrics.J)

        errs = [abs(r - p) for r, p in zip(repro_base, ref_base)] + [  # type: ignore[arg-type]
            abs(r - p) for r, p in zip(repro_full, ref_full)  # type: ignore[arg-type]
        ]
        max_abs_err = float(max(errs))
        pol_match = (base_name == ref["base_pol"]) and (full_name == ref["full_pol"])

        j_saving = float(base.metrics.J - full.metrics.J)
        j_saving_pct = float(100.0 * j_saving / base.metrics.J)

        rows.append(
            {
                "scenario": scen_id,
                "base_policy": base_name,
                "paper_base_policy": ref["base_pol"],
                "base_M": round(base.metrics.M, 4),
                "paper_base_M": ref_base[0],  # type: ignore[index]
                "base_B": round(base.metrics.B, 4),
                "paper_base_B": ref_base[1],  # type: ignore[index]
                "base_K": round(base.metrics.K, 4),
                "paper_base_K": ref_base[2],  # type: ignore[index]
                "base_J": round(base.metrics.J, 4),
                "paper_base_J": ref_base[3],  # type: ignore[index]
                "full_policy": full_name,
                "paper_full_policy": ref["full_pol"],
                "full_M": round(full.metrics.M, 4),
                "paper_full_M": ref_full[0],  # type: ignore[index]
                "full_B": round(full.metrics.B, 4),
                "paper_full_B": ref_full[1],  # type: ignore[index]
                "full_K": round(full.metrics.K, 4),
                "paper_full_K": ref_full[2],  # type: ignore[index]
                "full_J": round(full.metrics.J, 4),
                "paper_full_J": ref_full[3],  # type: ignore[index]
                "J_saving": round(j_saving, 4),
                "J_saving_pct": round(j_saving_pct, 2),
                "policy_match": bool(pol_match),
                "max_abs_error": max_abs_err,
                "passed": bool(pol_match and max_abs_err <= tol),
            }
        )
    return pd.DataFrame(rows)


def reproduce_table_7(
    pmfs: Mapping[str, tuple[np.ndarray, np.ndarray]],
    pool: SafeguardPoolSpec | None = None,
    op: OperatingPointSpec | None = None,
    tol: float = 1e-4,
) -> pd.DataFrame:
    """Reproduce all 8 scenarios of Table 7 (O = M, budget <= 2.0, B <= 0.10, p. 24)."""
    pool_spec = table_3_pool() if pool is None else pool
    op_spec = paper_operating_point() if op is None else op
    table5 = paper_table_5_policies()

    q1_s0, q0_s0 = pmfs["S0"]
    s0_min_miss = dapoa_solve_full(
        q1_s0,
        q0_s0,
        pool_spec.costs,
        op_spec.omega,
        objective="M",
        budget=op_spec.budget,
        beta=op_spec.beta,
        ell_m=op_spec.ell_m,
        ell_b=op_spec.ell_b,
    )
    assert s0_min_miss.status == "OPTIMAL" and s0_min_miss.policy is not None
    r6 = s0_min_miss.policy
    assert r6 == table5["R6"]

    rows: list[dict[str, object]] = []
    for scen_id, (q1, q0) in pmfs.items():
        full_m = dapoa_solve_full(
            q1,
            q0,
            pool_spec.costs,
            op_spec.omega,
            objective="M",
            budget=op_spec.budget,
            beta=op_spec.beta,
            ell_m=op_spec.ell_m,
            ell_b=op_spec.ell_b,
        )
        assert full_m.status == "OPTIMAL" and full_m.policy is not None and full_m.metrics is not None
        ind_eval = r6.evaluate_metrics(
            q1, q0, pool_spec.costs, op_spec.omega, op_spec.ell_m, op_spec.ell_b
        )

        full_name = _canonical_policy_name(full_m.policy, table5)
        ref = PAPER_TABLE_7[scen_id]
        errs = [
            abs(full_m.metrics.M - float(ref["full_M"])),  # type: ignore[arg-type]
            abs(full_m.metrics.K - float(ref["full_K"])),  # type: ignore[arg-type]
            abs(ind_eval.M - float(ref["ind_M"])),  # type: ignore[arg-type]
        ]
        max_abs_err = float(max(errs))
        pol_match = full_name == ref["full_pol"]
        ind_feasible = bool(ind_eval.K <= op_spec.budget + 1e-7 and ind_eval.B <= op_spec.beta + 1e-7)

        rows.append(
            {
                "scenario": scen_id,
                "full_policy": full_name,
                "paper_full_policy": ref["full_pol"],
                "full_M": round(full_m.metrics.M, 4),
                "paper_full_M": ref["full_M"],
                "full_B": round(full_m.metrics.B, 4),
                "full_K": round(full_m.metrics.K, 4),
                "paper_full_K": ref["full_K"],
                "ind_policy": "R6",
                "ind_M": round(ind_eval.M, 4),
                "paper_ind_M": ref["ind_M"],
                "ind_B": round(ind_eval.B, 4),
                "ind_K": round(ind_eval.K, 4),
                "ind_feasible": ind_feasible,
                "miss_penalty_ind": round(ind_eval.M - full_m.metrics.M, 4),
                "policy_match": bool(pol_match),
                "max_abs_error": max_abs_err,
                "passed": bool(pol_match and max_abs_err <= tol),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    pool = table_3_pool()
    op = paper_operating_point()
    scenarios = build_table_4_scenarios()
    pmfs = compute_scenario_pmfs(scenarios, pool)

    t6_df = reproduce_table_6(pmfs, pool, op)
    t7_df = reproduce_table_7(pmfs, pool, op)

    out_dir = PROJECT_ROOT / "results" / "simulations"
    out_dir.mkdir(parents=True, exist_ok=True)
    t6_path = out_dir / "table_6_comparison.csv"
    t7_path = out_dir / "table_7_comparison.csv"
    t6_df.to_csv(t6_path, index=False)
    t7_df.to_csv(t7_path, index=False)

    t6_cols = [
        "scenario",
        "base_policy",
        "base_M",
        "base_B",
        "base_K",
        "base_J",
        "full_policy",
        "full_M",
        "full_B",
        "full_K",
        "full_J",
        "J_saving_pct",
        "max_abs_error",
        "passed",
    ]
    t7_cols = [
        "scenario",
        "full_policy",
        "full_M",
        "full_K",
        "ind_M",
        "ind_B",
        "ind_K",
        "ind_feasible",
        "miss_penalty_ind",
        "max_abs_error",
        "passed",
    ]

    print("=== Table 6 Reproduction (p. 23, O = J, M <= 0.05, B <= 0.10) ===")
    print(t6_df[t6_cols].to_string(index=False))
    print(
        f"Table 6 checks: {int(t6_df['passed'].sum())}/{len(t6_df)} rows passed, "
        f"overall max_abs_error = {float(t6_df['max_abs_error'].max()):.3e}"
    )

    print("\n=== Table 7 Reproduction (p. 24, O = M, K <= 2.0, B <= 0.10) ===")
    print(t7_df[t7_cols].to_string(index=False))
    print(
        f"Table 7 checks: {int(t7_df['passed'].sum())}/{len(t7_df)} rows passed, "
        f"overall max_abs_error = {float(t7_df['max_abs_error'].max()):.3e}"
    )
    print(f"\nSaved Table 6 CSV to: {t6_path}")
    print(f"Saved Table 7 CSV to: {t7_path}")

    if not (bool(t6_df["passed"].all()) and bool(t7_df["passed"].all())):
        raise AssertionError("One or more Table 6 or Table 7 cells failed verification.")


if __name__ == "__main__":
    main()
