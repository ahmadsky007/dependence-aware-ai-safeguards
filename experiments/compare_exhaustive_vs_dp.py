"""Benchmark exhaustive search vs. Algorithm 1 (DP) and Algorithm 2 (DAPOA)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.copulas import ClaytonCopula, tau_to_clayton_theta
from src.optimization import (
    _routing_code_matrices,
    dapoa_solve_full,
    dp_optimal_layered,
    exhaustive_search_full,
    exhaustive_search_layered,
)
from src.patterns import copula_to_pattern_pmf
from src.policies import count_policy_space
from src.simulation import (
    build_table_4_scenarios,
    compute_scenario_pmfs,
    paper_operating_point,
    table_3_pool,
)


def _max_metric_diff(res_a, res_b) -> float:
    """Return max absolute difference across M, B, K, J for two optimal results."""
    assert res_a.metrics is not None and res_b.metrics is not None
    diffs = [
        abs(res_a.metrics.M - res_b.metrics.M),
        abs(res_a.metrics.B - res_b.metrics.B),
        abs(res_a.metrics.K - res_b.metrics.K),
        abs(res_a.metrics.J - res_b.metrics.J),
    ]
    return float(max(diffs))


def run_scenario_comparison() -> pd.DataFrame:
    """Compare exhaustive search vs. DP/DAPOA across S0-S7 for O=J and O=M."""
    pool = table_3_pool()
    op = paper_operating_point()
    scenarios = build_table_4_scenarios()
    pmfs = compute_scenario_pmfs(scenarios, pool)

    # Warm-start cached base-3 code matrices so timings reflect per-scenario work
    for f_len in (1, 2, 3):
        _routing_code_matrices(f_len)

    rows: list[dict[str, object]] = []
    for scen_id, (q1, q0) in pmfs.items():
        for obj in ("J", "M"):
            kwargs = (
                {"objective": "J", "alpha": op.alpha, "beta": op.beta, "ell_m": op.ell_m, "ell_b": op.ell_b}
                if obj == "J"
                else {"objective": "M", "budget": op.budget, "beta": op.beta, "ell_m": op.ell_m, "ell_b": op.ell_b}
            )

            # 1. Layered class P_L (64 policies vs. 32 DP transitions)
            ex_lay = exhaustive_search_layered(q1, q0, pool.costs, op.omega, **kwargs)
            dp_lay = dp_optimal_layered(q1, q0, pool.costs, op.omega, **kwargs)
            assert ex_lay.status == dp_lay.status == "OPTIMAL"
            assert ex_lay.policy is not None and dp_lay.policy is not None
            assert ex_lay.objective_value is not None and dp_lay.objective_value is not None
            lay_diff = _max_metric_diff(ex_lay, dp_lay)
            lay_match = ex_lay.policy == dp_lay.policy
            rows.append(
                {
                    "scenario": scen_id,
                    "objective": obj,
                    "policy_class": "layered",
                    "exhaustive_policy": ex_lay.policy.label(),
                    "solver_policy": dp_lay.policy.label(),
                    "policy_match": bool(lay_match),
                    "objective_exhaustive": float(ex_lay.objective_value),
                    "objective_solver": float(dp_lay.objective_value),
                    "max_metric_diff": lay_diff,
                    "exhaustive_units": f"{ex_lay.details['evaluated_layered']} policies",
                    "solver_units": f"{dp_lay.details['transitions_evaluated']} transitions",
                    "exhaustive_ms": float(ex_lay.details["elapsed_seconds"]) * 1000.0,
                    "solver_ms": float(dp_lay.details["elapsed_seconds"]) * 1000.0,
                    "feasible_count": int(ex_lay.details["feasible_layered"]),
                    "passed": bool(lay_match and lay_diff <= 1e-12),
                }
            )

            # 2. Full class P_L union P_R (27,388 policies vs. 32 DP + 28 BLPs)
            ex_full = exhaustive_search_full(q1, q0, pool.costs, op.omega, **kwargs)
            dapoa_full = dapoa_solve_full(q1, q0, pool.costs, op.omega, **kwargs)
            assert ex_full.status == dapoa_full.status == "OPTIMAL"
            assert ex_full.policy is not None and dapoa_full.policy is not None
            assert ex_full.objective_value is not None and dapoa_full.objective_value is not None
            full_diff = _max_metric_diff(ex_full, dapoa_full)
            full_match = ex_full.policy == dapoa_full.policy
            rows.append(
                {
                    "scenario": scen_id,
                    "objective": obj,
                    "policy_class": "full",
                    "exhaustive_policy": ex_full.policy.label(),
                    "solver_policy": dapoa_full.policy.label(),
                    "policy_match": bool(full_match),
                    "objective_exhaustive": float(ex_full.objective_value),
                    "objective_solver": float(dapoa_full.objective_value),
                    "max_metric_diff": full_diff,
                    "exhaustive_units": f"{ex_full.details['evaluated_total']} policies",
                    "solver_units": (
                        f"{dapoa_full.details['dp_transitions']} trans + "
                        f"{dapoa_full.details['blps_solved']} BLPs"
                    ),
                    "exhaustive_ms": float(ex_full.details["elapsed_seconds"]) * 1000.0,
                    "solver_ms": float(dapoa_full.details["elapsed_seconds"]) * 1000.0,
                    "feasible_count": int(ex_full.details["feasible_total"]),
                    "passed": bool(full_match and full_diff <= 1e-12),
                }
            )
    return pd.DataFrame(rows)


def run_layered_scaling_benchmark(m_values: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8)) -> pd.DataFrame:
    """Measure O(m 2^m) DP vs. factorial exhaustive layered search across m = 2..8."""
    rows: list[dict[str, object]] = []
    for m in m_values:
        # Smooth heterogeneous benchmark pool so feasibility holds cleanly across all m
        p1 = np.linspace(0.80, 0.965, m)
        p0 = np.linspace(0.08, 0.025, m)
        costs = np.geomspace(0.20, 2.00, m)
        clay = ClaytonCopula(m, tau_to_clayton_theta(0.30))
        q1 = copula_to_pattern_pmf(clay, p1)
        q0 = copula_to_pattern_pmf(clay, p0)

        ex_theoretical = count_policy_space(m)["layered"]
        dp_res = dp_optimal_layered(
            q1, q0, costs, omega=0.10, objective="J", alpha=0.05, beta=0.15, ell_m=100.0, ell_b=10.0
        )
        assert dp_res.status == "OPTIMAL"
        dp_trans = int(dp_res.details["transitions_evaluated"])
        dp_ms = float(dp_res.details["elapsed_seconds"]) * 1000.0

        if m <= 6:
            ex_res = exhaustive_search_layered(
                q1, q0, costs, omega=0.10, objective="J", alpha=0.05, beta=0.15, ell_m=100.0, ell_b=10.0
            )
            assert ex_res.status == "OPTIMAL"
            assert ex_res.policy == dp_res.policy
            assert _max_metric_diff(ex_res, dp_res) <= 1e-12
            ex_ms: float | None = float(ex_res.details["elapsed_seconds"]) * 1000.0
            speedup: float | None = float(ex_ms / dp_ms) if dp_ms > 0.0 else None
            exact_match: bool | None = True
        else:
            ex_ms = None
            speedup = None
            exact_match = None

        rows.append(
            {
                "m": m,
                "exhaustive_policies": ex_theoretical,
                "dp_transitions": dp_trans,
                "work_reduction_ratio": float(ex_theoretical / dp_trans),
                "exhaustive_ms": ex_ms,
                "dp_ms": dp_ms,
                "speedup": speedup,
                "exact_match": exact_match,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    scen_df = run_scenario_comparison()
    scale_df = run_layered_scaling_benchmark()

    out_dir = PROJECT_ROOT / "results" / "simulations"
    out_dir.mkdir(parents=True, exist_ok=True)
    scen_path = out_dir / "exhaustive_vs_dp_scenarios.csv"
    scale_path = out_dir / "exhaustive_vs_dp_scaling.csv"
    scen_df.to_csv(scen_path, index=False)
    scale_df.to_csv(scale_path, index=False)

    print("=== Scenario Verification: Exhaustive vs. Algorithm 1 (DP) & Algorithm 2 (DAPOA) ===")
    cols = [
        "scenario",
        "objective",
        "policy_class",
        "exhaustive_policy",
        "policy_match",
        "max_metric_diff",
        "exhaustive_ms",
        "solver_ms",
        "passed",
    ]
    print(scen_df[cols].to_string(index=False))
    print(
        f"\nScenario checks: {int(scen_df['passed'].sum())}/{len(scen_df)} passed, "
        f"max_metric_diff = {float(scen_df['max_metric_diff'].max()):.3e}"
    )

    print("\n=== Layered Complexity Scaling (m = 2..8) ===")
    print(scale_df.to_string(index=False))
    print(f"\nSaved scenario CSV to: {scen_path}")
    print(f"Saved scaling CSV to:  {scale_path}")

    if not bool(scen_df["passed"].all()):
        raise AssertionError("Mismatch detected between exhaustive search and DP/DAPOA.")


if __name__ == "__main__":
    main()
