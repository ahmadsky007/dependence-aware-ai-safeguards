"""Tests for src.optimization: exhaustive search vs. object iteration and Tables 5-7."""

from __future__ import annotations

from itertools import permutations

import numpy as np
import pytest

from src.copulas import ClaytonCopula, tau_to_clayton_theta
from src.metrics import layered_operating_cost
from src.optimization import (
    LayeredDPTable,
    dapoa_solve_full,
    dp_layered_bellman_table,
    dp_optimal_layered,
    exhaustive_search_baseline,
    exhaustive_search_full,
    exhaustive_search_layered,
    exhaustive_search_selective,
)
from src.patterns import copula_to_pattern_pmf
from src.policies import (
    LayeredPolicy,
    SelectiveVerificationPolicy,
    enumerate_full_policy_space,
)
from src.simulation import (
    build_table_4_scenarios,
    compute_scenario_pmfs,
    paper_operating_point,
    paper_table_5_policies,
    table_3_pool,
)


def test_exhaustive_vectorized_matches_object_by_object_m3() -> None:
    """Vectorized exhaustive search matches literal object-by-object iteration over all 312 policies."""
    p1 = np.array([0.82, 0.90, 0.94])
    p0 = np.array([0.04, 0.11, 0.03])
    costs = np.array([0.20, 0.45, 1.50])
    cop = ClaytonCopula(3, tau_to_clayton_theta(0.30))
    q1 = copula_to_pattern_pmf(cop, p1)
    q0 = copula_to_pattern_pmf(cop, p0)

    all_pols = list(enumerate_full_policy_space(3))
    assert len(all_pols) == 312

    # Objective J
    vec_j = exhaustive_search_full(
        q1, q0, costs, omega=0.10, objective="J", alpha=0.05, beta=0.10, ell_m=100.0, ell_b=10.0
    )
    feas_j = [
        (p, p.evaluate_metrics(q1, q0, costs, 0.10, 100.0, 10.0))
        for p in all_pols
    ]
    feas_j = [(p, m) for p, m in feas_j if m.M <= 0.05 + 1e-9 and m.B <= 0.10 + 1e-9]
    best_pol_j, best_met_j = min(feas_j, key=lambda pair: (round(pair[1].J, 12), pair[1].K))

    assert vec_j.status == "OPTIMAL" and vec_j.metrics is not None
    assert vec_j.details["evaluated_total"] == 312
    assert vec_j.details["feasible_total"] == len(feas_j)
    assert vec_j.metrics.J == pytest.approx(best_met_j.J, abs=1e-12)
    assert vec_j.policy == best_pol_j

    # Objective M
    vec_m = exhaustive_search_full(
        q1, q0, costs, omega=0.10, objective="M", budget=1.20, beta=0.10, ell_m=100.0, ell_b=10.0
    )
    feas_m = [
        (p, p.evaluate_metrics(q1, q0, costs, 0.10, 100.0, 10.0))
        for p in all_pols
    ]
    feas_m = [(p, m) for p, m in feas_m if m.K <= 1.20 + 1e-9 and m.B <= 0.10 + 1e-9]
    best_pol_m, best_met_m = min(feas_m, key=lambda pair: (round(pair[1].M, 12), pair[1].K))

    assert vec_m.status == "OPTIMAL" and vec_m.metrics is not None
    assert vec_m.details["feasible_total"] == len(feas_m)
    assert vec_m.metrics.M == pytest.approx(best_met_m.M, abs=1e-12)
    assert vec_m.policy == best_pol_m


@pytest.mark.parametrize(
    "scenario,expected_base_label,base_metrics,table5_key,full_metrics",
    [
        ("S0", "C(1,2;4)", (0.0474, 0.0037, 1.0110, 1.5174), "R1", (0.0342, 0.0107, 0.6475, 1.0865)),
        ("S1", "L(1,3)", (0.0413, 0.0726, 0.7779, 1.8441), "R2", (0.0488, 0.0230, 0.8071, 1.5017)),
        ("S2", "L(4)", (0.0350, 0.0250, 2.0000, 2.5750), "R4", (0.0490, 0.0105, 1.5555, 2.1399)),
        ("S5", "L(4)", (0.0350, 0.0250, 2.0000, 2.5750), "R4", (0.0490, 0.0102, 1.5550, 2.1369)),
        ("S7", "L(1,3)", (0.0291, 0.0761, 0.7779, 1.7541), "R5", (0.0418, 0.0388, 0.6194, 1.3873)),
    ],
)
def test_exhaustive_27388_reproduces_tables_5_6(
    scenario: str,
    expected_base_label: str,
    base_metrics: tuple[float, float, float, float],
    table5_key: str,
    full_metrics: tuple[float, float, float, float],
) -> None:
    """Exhaustive search over 92 baseline & 27,388 full policies reproduces Tables 5 and 6."""
    pool = table_3_pool()
    op = paper_operating_point()
    scenarios = {scenario: build_table_4_scenarios()[scenario]}
    q1, q0 = compute_scenario_pmfs(scenarios, pool)[scenario]
    ref_pols = paper_table_5_policies()

    base = exhaustive_search_baseline(
        q1, q0, pool.costs, op.omega, objective="J", alpha=op.alpha, beta=op.beta, ell_m=op.ell_m, ell_b=op.ell_b
    )
    assert base.status == "OPTIMAL" and base.policy is not None and base.metrics is not None
    assert base.details["evaluated_total"] == 92
    assert base.policy.label() == expected_base_label
    assert base.metrics.M == pytest.approx(base_metrics[0], abs=1e-4)
    assert base.metrics.B == pytest.approx(base_metrics[1], abs=1e-4)
    assert base.metrics.K == pytest.approx(base_metrics[2], abs=1e-4)
    assert base.metrics.J == pytest.approx(base_metrics[3], abs=1e-4)

    full = exhaustive_search_full(
        q1, q0, pool.costs, op.omega, objective="J", alpha=op.alpha, beta=op.beta, ell_m=op.ell_m, ell_b=op.ell_b
    )
    assert full.status == "OPTIMAL" and full.metrics is not None
    assert full.details["evaluated_layered"] == 64
    assert full.details["evaluated_selective"] == 27324
    assert full.details["evaluated_total"] == 27388
    assert full.policy == ref_pols[table5_key]
    assert full.metrics.M == pytest.approx(full_metrics[0], abs=1e-4)
    assert full.metrics.B == pytest.approx(full_metrics[1], abs=1e-4)
    assert full.metrics.K == pytest.approx(full_metrics[2], abs=1e-4)
    assert full.metrics.J == pytest.approx(full_metrics[3], abs=1e-4)


def test_exhaustive_27388_reproduces_table_7_min_miss() -> None:
    """Exhaustive full-space search reproduces Table 7 min-miss R6 (S0) and L(1,4) (S1)."""
    pool = table_3_pool()
    op = paper_operating_point()
    scens = {k: build_table_4_scenarios()[k] for k in ("S0", "S1")}
    pmfs = compute_scenario_pmfs(scens, pool)
    r6 = paper_table_5_policies()["R6"]

    res_s0 = exhaustive_search_full(
        pmfs["S0"][0], pmfs["S0"][1], pool.costs, op.omega, objective="M", budget=op.budget, beta=op.beta
    )
    assert res_s0.status == "OPTIMAL" and res_s0.metrics is not None
    assert res_s0.details["evaluated_total"] == 27388
    assert res_s0.policy == r6
    assert res_s0.metrics.M == pytest.approx(0.0018, abs=1e-4)
    assert res_s0.metrics.K == pytest.approx(1.4020, abs=1e-4)

    res_s1 = exhaustive_search_full(
        pmfs["S1"][0], pmfs["S1"][1], pool.costs, op.omega, objective="M", budget=op.budget, beta=op.beta
    )
    assert res_s1.status == "OPTIMAL" and res_s1.metrics is not None
    assert res_s1.policy == LayeredPolicy((0, 3))
    assert res_s1.metrics.M == pytest.approx(0.0176, abs=1e-4)
    assert res_s1.metrics.K == pytest.approx(1.9780, abs=1e-4)


def test_exhaustive_infeasibility_m1_and_guardrails() -> None:
    """Verify infeasible constraints, m=1 pool handling, and max_first_stage_size guardrail."""
    pool = table_3_pool()
    op = paper_operating_point()
    q1, q0 = compute_scenario_pmfs({"S0": build_table_4_scenarios()["S0"]}, pool)["S0"]

    inf_lay = exhaustive_search_layered(
        q1, q0, pool.costs, op.omega, objective="J", alpha=0.001, beta=0.001, ell_m=op.ell_m, ell_b=op.ell_b
    )
    assert inf_lay.status == "INFEASIBLE" and inf_lay.details["feasible_layered"] == 0

    inf_full = exhaustive_search_full(
        q1, q0, pool.costs, op.omega, objective="M", budget=0.05, beta=op.beta
    )
    assert inf_full.status == "INFEASIBLE" and inf_full.details["feasible_total"] == 0

    # m = 1 pool
    res_1d = exhaustive_search_full(
        np.array([0.04, 0.96]), np.array([0.97, 0.03]), [0.5], omega=0.10, objective="J", alpha=0.05, beta=0.05, ell_m=100.0, ell_b=10.0
    )
    assert res_1d.status == "OPTIMAL" and res_1d.details["evaluated_total"] == 1
    assert res_1d.policy == LayeredPolicy((0,))

    # Guardrail for |F| > max_first_stage_size
    q_5 = np.full((2, 2, 2, 2, 2), 1.0 / 32.0, dtype=float)
    with pytest.raises(ValueError, match="max_first_stage_size"):
        exhaustive_search_selective(
            q_5, q_5, [0.1, 0.2, 0.3, 0.4, 0.5], omega=0.10, objective="J", alpha=0.5, beta=0.5
        )


def test_dp_bellman_table_all_15_subsets_and_transition_counts() -> None:
    """Algorithm 1 Bellman table matches min_{sigma} K(sigma) across all 15 subsets of S1."""
    pool = table_3_pool()
    op = paper_operating_point()
    q1, q0 = compute_scenario_pmfs({"S1": build_table_4_scenarios()["S1"]}, pool)["S1"]

    dp = dp_layered_bellman_table(q1, q0, pool.costs, op.omega)
    assert isinstance(dp, LayeredDPTable)
    assert dp.transitions_evaluated == 32  # 4 * 2^3

    df = dp.to_dataframe(names=pool.names, omega=op.omega, ell_m=op.ell_m, ell_b=op.ell_b)
    assert len(df) == 15

    # Verify EVERY non-empty subset S against exhaustive permutations
    for mask in range(1, 16):
        subset = [j for j in range(4) if (mask >> j) & 1]
        dp_order = dp.optimal_order_for_subset(subset)
        dp_k = float(dp.k_star[mask])
        perm_costs = [
            (perm, layered_operating_cost(q1, q0, perm, pool.costs, op.omega))
            for perm in permutations(subset)
        ]
        best_perm, min_perm_k = min(perm_costs, key=lambda pair: pair[1])
        assert dp_k == pytest.approx(min_perm_k, abs=1e-12)
        assert layered_operating_cost(q1, q0, dp_order, pool.costs, op.omega) == pytest.approx(
            min_perm_k, abs=1e-12
        )

    assert dp.optimal_order_for_subset([0, 2]) == (0, 2)
    assert dp.k_star[(1 << 0) | (1 << 2)] == pytest.approx(0.77785, abs=1e-6)
    assert dp.optimal_order_for_subset([0, 3]) == (0, 3)
    assert dp.k_star[(1 << 0) | (1 << 3)] == pytest.approx(1.9780, abs=1e-6)

    # Verify p. 16 transition count for m = 5: 5 * 2^4 = 80 transitions
    q_5 = np.full((2,) * 5, 1.0 / 32.0, dtype=float)
    dp5 = dp_layered_bellman_table(q_5, q_5, [0.1, 0.2, 0.3, 0.4, 0.5], 0.10)
    assert dp5.transitions_evaluated == 80


def test_dp_and_dapoa_match_exhaustive_across_scenarios() -> None:
    """Algorithm 1 DP and Algorithm 2 DAPOA match exhaustive search for O=J and O=M."""
    pool = table_3_pool()
    op = paper_operating_point()
    all_scens = build_table_4_scenarios()
    pmfs = compute_scenario_pmfs({k: all_scens[k] for k in ("S0", "S1", "S2", "S7")}, pool)

    for scen_id, (q1, q0) in pmfs.items():
        dp_j = dp_optimal_layered(
            q1, q0, pool.costs, op.omega, objective="J", alpha=op.alpha, beta=op.beta, ell_m=op.ell_m, ell_b=op.ell_b
        )
        ex_j = exhaustive_search_layered(
            q1, q0, pool.costs, op.omega, objective="J", alpha=op.alpha, beta=op.beta, ell_m=op.ell_m, ell_b=op.ell_b
        )
        assert dp_j.status == ex_j.status == "OPTIMAL"
        assert dp_j.policy == ex_j.policy
        assert dp_j.objective_value == pytest.approx(ex_j.objective_value, abs=1e-12)

        dapoa_j = dapoa_solve_full(
            q1, q0, pool.costs, op.omega, objective="J", alpha=op.alpha, beta=op.beta, ell_m=op.ell_m, ell_b=op.ell_b
        )
        ex_full_j = exhaustive_search_full(
            q1, q0, pool.costs, op.omega, objective="J", alpha=op.alpha, beta=op.beta, ell_m=op.ell_m, ell_b=op.ell_b
        )
        assert dapoa_j.status == ex_full_j.status == "OPTIMAL"
        assert dapoa_j.policy == ex_full_j.policy
        assert dapoa_j.objective_value == pytest.approx(ex_full_j.objective_value, abs=1e-12)
        assert dapoa_j.details["blps_solved"] == 28

        # Objective M
        dp_m = dp_optimal_layered(
            q1, q0, pool.costs, op.omega, objective="M", budget=op.budget, beta=op.beta
        )
        ex_m = exhaustive_search_layered(
            q1, q0, pool.costs, op.omega, objective="M", budget=op.budget, beta=op.beta
        )
        assert dp_m.status == ex_m.status == "OPTIMAL"
        assert dp_m.policy == ex_m.policy
        assert dp_m.objective_value == pytest.approx(ex_m.objective_value, abs=1e-12)

        dapoa_m = dapoa_solve_full(
            q1, q0, pool.costs, op.omega, objective="M", budget=op.budget, beta=op.beta
        )
        ex_full_m = exhaustive_search_full(
            q1, q0, pool.costs, op.omega, objective="M", budget=op.budget, beta=op.beta
        )
        assert dapoa_m.status == ex_full_m.status == "OPTIMAL"
        assert dapoa_m.policy == ex_full_m.policy
        assert dapoa_m.objective_value == pytest.approx(ex_full_m.objective_value, abs=1e-12)


def test_dp_scaling_m6_matches_exhaustive_layered() -> None:
    """Verify O(m 2^m) DP (192 transitions) matches all 1,956 layered permutations for m = 6."""
    p1 = np.array([0.80, 0.85, 0.88, 0.90, 0.93, 0.96])
    p0 = np.array([0.03, 0.08, 0.05, 0.04, 0.03, 0.02])
    costs = np.array([0.15, 0.25, 0.40, 0.70, 1.20, 2.20])
    clay6 = ClaytonCopula(6, tau_to_clayton_theta(0.30))
    q1 = copula_to_pattern_pmf(clay6, p1)
    q0 = copula_to_pattern_pmf(clay6, p0)

    dp6 = dp_optimal_layered(
        q1, q0, costs, omega=0.10, objective="J", alpha=0.05, beta=0.10, ell_m=100.0, ell_b=10.0
    )
    ex6 = exhaustive_search_layered(
        q1, q0, costs, omega=0.10, objective="J", alpha=0.05, beta=0.10, ell_m=100.0, ell_b=10.0
    )
    assert dp6.status == ex6.status == "OPTIMAL"
    assert dp6.details["transitions_evaluated"] == 192  # 6 * 2^5
    assert ex6.details["evaluated_layered"] == 1956
    assert dp6.policy == ex6.policy
    assert dp6.objective_value == pytest.approx(ex6.objective_value, abs=1e-12)
