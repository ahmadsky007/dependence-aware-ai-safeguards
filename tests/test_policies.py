"""Tests for src.policies: representations, diagnostics, and exact optimizers."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from src.copulas import (
    ClaytonCopula,
    GaussianCopula,
    IndependenceCopula,
    equicorrelation_matrix,
    factor_correlation_matrix,
    tau_to_clayton_theta,
    tau_to_elliptical_rho,
)
from src.metrics import (
    false_block_probability_from_decisions,
    miss_probability_from_decisions,
    operating_cost_from_invocations,
    total_expected_cost,
)
from src.patterns import copula_to_pattern_pmf, generate_patterns, normalize_pattern_pmf
from src.policies import (
    LayeredPolicy,
    OptimizationResult,
    RouteAction,
    SelectiveVerificationPolicy,
    check_supermodularity,
    count_policy_space,
    enumerate_flag_to_review_policies,
    enumerate_full_policy_space,
    enumerate_layered_policies,
    enumerate_selective_pairs,
    policy_space_breakdown,
    solve_global_optimal_policy,
    solve_optimal_baseline,
    solve_optimal_layered,
    solve_optimal_selective_for_pair,
    solve_unconstrained_selective_for_pair,
)

# Table 3 benchmark parameters (0-indexed: D1..D4 -> 0..3)
P1_BLOCK = np.array([1.0 - 0.160, 1.0 - 0.080, 1.0 - 0.100, 1.0 - 0.035])
P0_BLOCK = np.array([0.030, 0.120, 0.050, 0.025])
COSTS = np.array([0.20, 0.35, 0.65, 2.00])

# Eq. (4.1)-(4.2) operating parameters
OMEGA = 0.10
ELL_M = 100.0
ELL_B = 10.0
ALPHA = 0.05
BETA = 0.10
BUDGET = 2.0


def _scenario_pmfs(scenario: str) -> tuple[np.ndarray, np.ndarray]:
    if scenario == "S0":
        ind = IndependenceCopula(4)
        return copula_to_pattern_pmf(ind, P1_BLOCK), copula_to_pattern_pmf(ind, P0_BLOCK)
    if scenario == "S1":
        g = GaussianCopula(equicorrelation_matrix(4, tau_to_elliptical_rho(0.30)))
        return copula_to_pattern_pmf(g, P1_BLOCK), copula_to_pattern_pmf(g, P0_BLOCK)
    if scenario == "S2":
        g1 = GaussianCopula(equicorrelation_matrix(4, tau_to_elliptical_rho(0.50)))
        g0 = GaussianCopula(equicorrelation_matrix(4, tau_to_elliptical_rho(0.10)))
        return copula_to_pattern_pmf(g1, P1_BLOCK), copula_to_pattern_pmf(g0, P0_BLOCK)
    if scenario == "S5":
        clay = ClaytonCopula(4, tau_to_clayton_theta(0.30))
        return copula_to_pattern_pmf(clay, P1_BLOCK), copula_to_pattern_pmf(clay, P0_BLOCK)
    if scenario == "S7":
        g1 = GaussianCopula(factor_correlation_matrix([0.35, 0.85, 0.75, 0.45]))
        g0 = GaussianCopula(factor_correlation_matrix([0.80, 0.70, 0.30, 0.55]))
        return copula_to_pattern_pmf(g1, P1_BLOCK), copula_to_pattern_pmf(g0, P0_BLOCK)
    raise ValueError(f"Unsupported test scenario {scenario!r}.")


def test_policy_space_counts_and_enumerators() -> None:
    """Verify exact Section 4.1 policy counts and deterministic enumerators for m = 4."""
    counts = count_policy_space(4)
    assert counts == {
        "layered": 64,
        "selective_pairs": 28,
        "selective_rules": 27324,
        "total": 27388,
    }
    layered = enumerate_layered_policies(4)
    pairs = enumerate_selective_pairs(4)
    cascades = enumerate_flag_to_review_policies(4)

    assert len(layered) == 64
    assert len({p.order for p in layered}) == 64
    assert len(pairs) == 28
    assert len(set(pairs)) == 28
    assert len(cascades) == 28
    assert all(c.is_flag_to_review() for c in cascades)


def test_16_pattern_mappings_and_oracle_consistency() -> None:
    """Verify pattern execution on all 16 bits and tensor/metric agreement for L(1,3), R1, C(1,2;4)."""
    l13 = LayeredPolicy((0, 2))
    r1 = SelectiveVerificationPolicy.from_routing_map(
        first_stage=[1, 0],  # Pass reversed order to test bit canonicalization
        reviewer=2,
        routing_map={
            (0, 0): "ALLOW",
            (0, 1): "REVIEW",  # (d2=0, d1=1) -> canonical (1, 0)
            (1, 0): "REVIEW",  # (d2=1, d1=0) -> canonical (0, 1)
            (1, 1): RouteAction.REJECT,
        },
    )
    c12_4 = SelectiveVerificationPolicy.flag_to_review([0, 1], 3)

    assert l13.label() == "L(1,3)"
    assert c12_4.label() == "C(1,2;4)"
    assert r1.first_stage == (0, 1)
    assert r1.allow_set == frozenset({(0, 0)})
    assert r1.block_set == frozenset({(1, 1)})
    assert r1.refer_set == frozenset({(0, 1), (1, 0)})

    # Spot-check key patterns from decision table (Eqs. 2.1-2.4)
    # 1000: L(1,3) stops early at {0}; R1 calls {0,1,2} -> 0; C(1,2;4) calls {0,1,3} -> 0
    assert l13.evaluate_pattern((1, 0, 0, 0)) == (1, (0,))
    assert r1.evaluate_pattern((1, 0, 0, 0)) == (0, (0, 1, 2))
    assert c12_4.evaluate_pattern((1, 0, 0, 0)) == (0, (0, 1, 3))

    # 1100: R1 blocks immediately at {0,1} -> 1; C(1,2;4) escalates to D4 -> 0
    assert r1.evaluate_pattern((1, 1, 0, 0)) == (1, (0, 1))
    assert c12_4.evaluate_pattern((1, 1, 0, 0)) == (0, (0, 1, 3))

    # 0110: R1 calls D3 -> 1; C(1,2;4) calls D4 -> 0
    assert r1.evaluate_pattern((0, 1, 1, 0)) == (1, (0, 1, 2))
    assert c12_4.evaluate_pattern((0, 1, 1, 0)) == (0, (0, 1, 3))

    q1, q0 = _scenario_pmfs("S1")
    for pol in (l13, r1, c12_4):
        dec, inv = pol.decision_and_invocation_tensors(4)
        res = pol.evaluate_metrics(q1, q0, COSTS, OMEGA, ELL_M, ELL_B)
        m_ora = miss_probability_from_decisions(q1, dec)
        b_ora = false_block_probability_from_decisions(q0, dec)
        k_ora = operating_cost_from_invocations(q1, q0, inv, COSTS, OMEGA)
        j_ora = total_expected_cost(m_ora, b_ora, k_ora, OMEGA, ELL_M, ELL_B)
        assert res.M == pytest.approx(m_ora, abs=1e-12)
        assert res.B == pytest.approx(b_ora, abs=1e-12)
        assert res.K == pytest.approx(k_ora, abs=1e-12)
        assert res.J == pytest.approx(j_ora, abs=1e-12)


def test_supermodularity_theorem32_corollary33_and_examples_31_32() -> None:
    """Verify Theorem 3.2, Corollary 3.3, and Examples 3.1-3.2 exact numbers."""
    l12 = LayeredPolicy((0, 1))
    dec_l12, _ = l12.decision_and_invocation_tensors(2)
    assert check_supermodularity(dec_l12) == "submodular"

    r1 = SelectiveVerificationPolicy.from_block_and_refer(
        first_stage=(0, 1), reviewer=2, block_set={(1, 1)}, refer_set={(0, 1), (1, 0)}
    )
    dec_r1, _ = r1.decision_and_invocation_tensors(3)
    assert check_supermodularity(dec_r1) == "neither"

    c12_3 = SelectiveVerificationPolicy.flag_to_review((0, 1), 2)
    dec_c12_3, _ = c12_3.decision_and_invocation_tensors(3)
    assert check_supermodularity(c12_3.referral_tensor()) == "submodular"
    assert check_supermodularity(dec_c12_3) == "neither"

    # Example 3.1 (p. 13) & Example 3.2 (p. 14): 3D uniform baseline and eps=0.025 transfers
    base = np.full((2, 2, 2), 0.125, dtype=float)
    eps = 0.025

    d1_d2_transfer = base.copy()
    d1_d2_transfer[(0, 0, 1)] += eps
    d1_d2_transfer[(1, 1, 1)] += eps
    d1_d2_transfer[(1, 0, 1)] -= eps
    d1_d2_transfer[(0, 1, 1)] -= eps
    d1_d2_transfer = normalize_pattern_pmf(d1_d2_transfer)

    d1_h_transfer = base.copy()
    d1_h_transfer[(0, 0, 0)] += eps
    d1_h_transfer[(1, 0, 1)] += eps
    d1_h_transfer[(1, 0, 0)] -= eps
    d1_h_transfer[(0, 0, 1)] -= eps
    d1_h_transfer = normalize_pattern_pmf(d1_h_transfer)

    c_h = 2.0
    costs_ex = [0.5, 0.5, c_h]

    # Example 3.1 Case 1: Q = {(1, 1)}, supermodular policy
    sup_pol = SelectiveVerificationPolicy.from_block_and_refer(
        first_stage=(0, 1), reviewer=2, block_set=set(), refer_set={(1, 1)}
    )
    dec_sup, _ = sup_pol.decision_and_invocation_tensors(3)
    assert check_supermodularity(dec_sup) == "supermodular"
    assert check_supermodularity(sup_pol.referral_tensor()) == "supermodular"

    m_ex31_base = sup_pol.evaluate_metrics(base, base, costs_ex, 0.5, 1.0, 1.0)
    m_ex31_tr = sup_pol.evaluate_metrics(d1_d2_transfer, d1_d2_transfer, costs_ex, 0.5, 1.0, 1.0)
    assert m_ex31_base.M == pytest.approx(0.875)
    assert m_ex31_base.B == pytest.approx(0.125)
    assert m_ex31_tr.M == pytest.approx(0.850)
    assert m_ex31_tr.B == pytest.approx(0.150)
    assert m_ex31_tr.K - m_ex31_base.K == pytest.approx(0.025 * c_h)

    # Example 3.2: flag-to-review C(1,2;3)
    res_base = c12_3.evaluate_metrics(base, base, costs_ex, 0.5, 1.0, 1.0)
    res_12 = c12_3.evaluate_metrics(d1_d2_transfer, d1_d2_transfer, costs_ex, 0.5, 1.0, 1.0)
    res_1h = c12_3.evaluate_metrics(d1_h_transfer, d1_h_transfer, costs_ex, 0.5, 1.0, 1.0)

    assert res_base.M == pytest.approx(0.625)
    assert res_base.B == pytest.approx(0.375)
    assert res_12.M == pytest.approx(0.650)
    assert res_12.B == pytest.approx(0.350)
    assert res_12.K - res_base.K == pytest.approx(-0.025 * c_h)
    assert res_1h.M == pytest.approx(0.600)
    assert res_1h.B == pytest.approx(0.400)
    assert res_1h.K - res_base.K == pytest.approx(0.0)


def test_algorithm1_matches_bruteforce_and_handles_infeasibility() -> None:
    """Algorithm 1 DP matches exhaustive enumeration over all 64 layered policies."""
    all_layered = enumerate_layered_policies(4)

    for scen in ("S0", "S1"):
        q1, q0 = _scenario_pmfs(scen)

        # Objective J
        dp_j = solve_optimal_layered(
            q1, q0, COSTS, OMEGA, objective="J", alpha=ALPHA, beta=BETA, ell_m=ELL_M, ell_b=ELL_B
        )
        feas_j = [
            p.evaluate_metrics(q1, q0, COSTS, OMEGA, ELL_M, ELL_B)
            for p in all_layered
        ]
        feas_j = [m for m in feas_j if m.M <= ALPHA + 1e-9 and m.B <= BETA + 1e-9]
        best_j = min(m.J for m in feas_j)
        assert dp_j.status == "OPTIMAL"
        assert dp_j.objective_value == pytest.approx(best_j, abs=1e-12)

        # Objective M
        dp_m = solve_optimal_layered(
            q1, q0, COSTS, OMEGA, objective="M", budget=BUDGET, beta=BETA, ell_m=ELL_M, ell_b=ELL_B
        )
        feas_m = [
            m
            for m in (p.evaluate_metrics(q1, q0, COSTS, OMEGA, ELL_M, ELL_B) for p in all_layered)
            if m.K <= BUDGET + 1e-9 and m.B <= BETA + 1e-9
        ]
        best_m = min(m.M for m in feas_m)
        assert dp_m.status == "OPTIMAL"
        assert dp_m.objective_value == pytest.approx(best_m, abs=1e-12)

    # Infeasible threshold check
    q1, q0 = _scenario_pmfs("S0")
    inf_res = solve_optimal_layered(
        q1, q0, COSTS, OMEGA, objective="J", alpha=0.001, beta=0.001, ell_m=ELL_M, ell_b=ELL_B
    )
    assert inf_res.status == "INFEASIBLE"
    assert inf_res.policy is None


def test_example_33_unconstrained_pattern_routing() -> None:
    """Reproduce Example 3.3 Model 1 and Model 2 optimal unconstrained partitions (p. 19)."""
    def _build_3d_pmf(s0_probs: dict[tuple[int, int], float], s1_probs: dict[tuple[int, int], float]):
        q0 = np.zeros((2, 2, 2), dtype=float)
        q1 = np.zeros((2, 2, 2), dtype=float)
        for w, p0 in s0_probs.items():
            q0[w + (1,)] = 0.1 * p0
            q0[w + (0,)] = 0.9 * p0
        for w, p1 in s1_probs.items():
            q1[w + (1,)] = 0.9 * p1
            q1[w + (0,)] = 0.1 * p1
        return q1, q0

    # Model 1: 00->ALLOW, 01->REVIEW, 10->REVIEW, 11->BLOCK
    q1_m1, q0_m1 = _build_3d_pmf(
        {(0, 0): 0.40, (0, 1): 0.20, (1, 0): 0.20, (1, 1): 0.20},
        {(0, 0): 0.08, (0, 1): 0.12, (1, 0): 0.20, (1, 1): 0.60},
    )
    res_m1 = solve_unconstrained_selective_for_pair(
        q1_m1, q0_m1, first_stage=(0, 1), reviewer=2, costs=[0.0, 0.0, 0.2], omega=0.5, ell_m=1.0, ell_b=1.0
    )
    pol_m1 = res_m1.policy
    assert isinstance(pol_m1, SelectiveVerificationPolicy)
    assert pol_m1.allow_set == frozenset({(0, 0)})
    assert pol_m1.refer_set == frozenset({(0, 1), (1, 0)})
    assert pol_m1.block_set == frozenset({(1, 1)})

    # Model 2: mass transfer shifts (0,1) from REVIEW to ALLOW
    q1_m2, q0_m2 = _build_3d_pmf(
        {(0, 0): 0.49, (0, 1): 0.11, (1, 0): 0.11, (1, 1): 0.29},
        {(0, 0): 0.17, (0, 1): 0.03, (1, 0): 0.11, (1, 1): 0.69},
    )
    res_m2 = solve_unconstrained_selective_for_pair(
        q1_m2, q0_m2, first_stage=(0, 1), reviewer=2, costs=[0.0, 0.0, 0.2], omega=0.5, ell_m=1.0, ell_b=1.0
    )
    pol_m2 = res_m2.policy
    assert isinstance(pol_m2, SelectiveVerificationPolicy)
    assert pol_m2.allow_set == frozenset({(0, 0), (0, 1)})
    assert pol_m2.refer_set == frozenset({(1, 0)})
    assert pol_m2.block_set == frozenset({(1, 1)})


def test_blp_matches_bruteforce_for_2guard_first_stage() -> None:
    """Verify BLPs (Eqs. 3.6-3.7) match exact brute-force enumeration of all 3^4 = 81 rules."""
    q1, q0 = _scenario_pmfs("S1")
    patterns = generate_patterns(2)

    all_policies: list[SelectiveVerificationPolicy] = []
    for choices in product((RouteAction.ACCEPT, RouteAction.REJECT, RouteAction.REVIEW), repeat=4):
        rmap = dict(zip(patterns, choices))
        all_policies.append(SelectiveVerificationPolicy.from_routing_map((0, 1), 3, rmap))

    # Objective J
    blp_j = solve_optimal_selective_for_pair(
        q1, q0, (0, 1), 3, COSTS, OMEGA, objective="J", alpha=ALPHA, beta=BETA, ell_m=ELL_M, ell_b=ELL_B
    )
    feas_j = [
        m
        for m in (p.evaluate_metrics(q1, q0, COSTS, OMEGA, ELL_M, ELL_B) for p in all_policies)
        if m.M <= ALPHA + 1e-9 and m.B <= BETA + 1e-9
    ]
    assert blp_j.status == "OPTIMAL"
    assert blp_j.objective_value == pytest.approx(min(m.J for m in feas_j), abs=1e-12)

    # Objective M
    blp_m = solve_optimal_selective_for_pair(
        q1, q0, (0, 1), 3, COSTS, OMEGA, objective="M", budget=BUDGET, beta=BETA, ell_m=ELL_M, ell_b=ELL_B
    )
    feas_m = [
        m
        for m in (p.evaluate_metrics(q1, q0, COSTS, OMEGA, ELL_M, ELL_B) for p in all_policies)
        if m.K <= BUDGET + 1e-9 and m.B <= BETA + 1e-9
    ]
    assert blp_m.status == "OPTIMAL"
    assert blp_m.objective_value == pytest.approx(min(m.M for m in feas_m), abs=1e-12)


@pytest.mark.parametrize(
    "scenario,expected_base_label,base_metrics,expected_full_pol,full_metrics",
    [
        (
            "S0",
            "C(1,2;4)",
            (0.0474, 0.0037, 1.0110, 1.5174),
            ((0, 1), 2, {(1, 1)}, {(1, 0), (0, 1)}),  # R1
            (0.0342, 0.0107, 0.6475, 1.0865),
        ),
        (
            "S1",
            "L(1,3)",
            (0.0413, 0.0726, 0.7779, 1.8441),
            ((0, 1), 3, {(1, 1)}, {(1, 0), (0, 1)}),  # R2
            (0.0488, 0.0230, 0.8071, 1.5017),
        ),
        (
            "S2",
            "L(4)",
            (0.0350, 0.0250, 2.0000, 2.5750),
            (
                (0, 1, 2),
                3,
                {(1, 0, 1), (1, 1, 1)},
                {(1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (0, 1, 1)},
            ),  # R4
            (0.0490, 0.0105, 1.5555, 2.1399),
        ),
        (
            "S5",
            "L(4)",
            (0.0350, 0.0250, 2.0000, 2.5750),
            (
                (0, 1, 2),
                3,
                {(1, 0, 1), (1, 1, 1)},
                {(1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (0, 1, 1)},
            ),  # R4
            (0.0490, 0.0102, 1.5550, 2.1369),
        ),
        (
            "S7",
            "L(1,3)",
            (0.0291, 0.0761, 0.7779, 1.7541),
            ((0, 1), 2, {(1, 0), (1, 1)}, {(0, 1)}),  # R5
            (0.0418, 0.0388, 0.6194, 1.3873),
        ),
    ],
)
def test_dapoa_and_baseline_reproduce_tables_5_and_6(
    scenario: str,
    expected_base_label: str,
    base_metrics: tuple[float, float, float, float],
    expected_full_pol: tuple[tuple[int, ...], int, set[tuple[int, ...]], set[tuple[int, ...]]],
    full_metrics: tuple[float, float, float, float],
) -> None:
    """Reproduce Table 5 policy definitions & Table 6 Baseline/Full metrics on S0, S1, S2, S5, S7."""
    q1, q0 = _scenario_pmfs(scenario)

    base = solve_optimal_baseline(
        q1, q0, COSTS, OMEGA, objective="J", alpha=ALPHA, beta=BETA, ell_m=ELL_M, ell_b=ELL_B
    )
    assert base.status == "OPTIMAL"
    assert base.policy is not None and base.metrics is not None
    assert base.policy.label() == expected_base_label
    assert base.metrics.M == pytest.approx(base_metrics[0], abs=1e-4)
    assert base.metrics.B == pytest.approx(base_metrics[1], abs=1e-4)
    assert base.metrics.K == pytest.approx(base_metrics[2], abs=1e-4)
    assert base.metrics.J == pytest.approx(base_metrics[3], abs=1e-4)

    dapoa = solve_global_optimal_policy(
        q1, q0, COSTS, OMEGA, objective="J", alpha=ALPHA, beta=BETA, ell_m=ELL_M, ell_b=ELL_B
    )
    assert dapoa.status == "OPTIMAL"
    assert isinstance(dapoa.policy, SelectiveVerificationPolicy)
    assert dapoa.metrics is not None
    exp_f, exp_h, exp_b, exp_q = expected_full_pol
    assert dapoa.policy.first_stage == exp_f
    assert dapoa.policy.reviewer == exp_h
    assert dapoa.policy.block_set == frozenset(exp_b)
    assert dapoa.policy.refer_set == frozenset(exp_q)
    assert dapoa.metrics.M == pytest.approx(full_metrics[0], abs=1e-4)
    assert dapoa.metrics.B == pytest.approx(full_metrics[1], abs=1e-4)
    assert dapoa.metrics.K == pytest.approx(full_metrics[2], abs=1e-4)
    assert dapoa.metrics.J == pytest.approx(full_metrics[3], abs=1e-4)


def test_dapoa_reproduces_table_7_min_miss() -> None:
    """Reproduce Table 7 minimum-miss optimization (b=2.0, beta=0.10) for S0 and S1."""
    # S0 -> R6: F=(0,1,2), reviewer 3, allow={(0,0,0)}, refer={(0,1,0)}, M=0.0018, K=1.4020
    q1_s0, q0_s0 = _scenario_pmfs("S0")
    res_s0 = solve_global_optimal_policy(
        q1_s0, q0_s0, COSTS, OMEGA, objective="M", budget=BUDGET, beta=BETA, ell_m=ELL_M, ell_b=ELL_B
    )
    assert res_s0.status == "OPTIMAL"
    assert isinstance(res_s0.policy, SelectiveVerificationPolicy)
    assert res_s0.metrics is not None
    assert res_s0.policy.first_stage == (0, 1, 2)
    assert res_s0.policy.reviewer == 3
    assert res_s0.policy.allow_set == frozenset({(0, 0, 0)})
    assert res_s0.policy.refer_set == frozenset({(0, 1, 0)})
    assert res_s0.metrics.M == pytest.approx(0.0018, abs=1e-4)
    assert res_s0.metrics.K == pytest.approx(1.4020, abs=1e-4)

    # S1 -> L(1,4): M=0.0176, K=1.9780
    q1_s1, q0_s1 = _scenario_pmfs("S1")
    res_s1 = solve_global_optimal_policy(
        q1_s1, q0_s1, COSTS, OMEGA, objective="M", budget=BUDGET, beta=BETA, ell_m=ELL_M, ell_b=ELL_B
    )
    assert res_s1.status == "OPTIMAL"
    assert isinstance(res_s1.policy, LayeredPolicy)
    assert res_s1.metrics is not None
    assert res_s1.policy.order == (0, 3)
    assert res_s1.metrics.M == pytest.approx(0.0176, abs=1e-4)
    assert res_s1.metrics.K == pytest.approx(1.9780, abs=1e-4)


def test_empirical_policy_evaluation_and_invalid_inputs() -> None:
    """Verify empirical row-wise execution matches exact population metrics and rejects bad inputs."""
    r1 = SelectiveVerificationPolicy.from_block_and_refer((0, 1), 2, {(1, 1)}, {(1, 0), (0, 1)})
    l13 = LayeredPolicy((0, 2))

    # Build synthetic exact frequency sample matching S0 on a 10,000-grid? Instead test weighted exact
    # outcomes via repeated rows with simple deterministic distribution (1/16 uniform over all 16 patterns)
    all_16 = np.array(generate_patterns(4), dtype=int)
    q_unif = np.full((2, 2, 2, 2), 1.0 / 16.0, dtype=float)
    for pol in (r1, l13):
        emp = pol.evaluate_empirical(all_16, all_16, COSTS, OMEGA, ELL_M, ELL_B)
        exact = pol.evaluate_metrics(q_unif, q_unif, COSTS, OMEGA, ELL_M, ELL_B)
        assert emp.M == pytest.approx(exact.M, abs=1e-12)
        assert emp.B == pytest.approx(exact.B, abs=1e-12)
        assert emp.K == pytest.approx(exact.K, abs=1e-12)
        assert emp.J == pytest.approx(exact.J, abs=1e-12)

    q1, q0 = _scenario_pmfs("S0")
    with pytest.raises(ValueError):
        LayeredPolicy(())
    with pytest.raises(ValueError):
        LayeredPolicy((1, 1))
    with pytest.raises(ValueError):
        SelectiveVerificationPolicy.flag_to_review((0, 1), 1)  # reviewer in F
    with pytest.raises(ValueError):
        solve_optimal_layered(q1, q0, COSTS, OMEGA, objective="Z", alpha=ALPHA)
    with pytest.raises(ValueError):
        solve_optimal_layered(q1, q0, COSTS, OMEGA, objective="J", alpha=None)
    with pytest.raises(ValueError):
        solve_global_optimal_policy(q1, q0, COSTS, OMEGA, objective="M", budget=None)


def test_full_27388_policy_space_enumeration_and_membership() -> None:
    """Verify exact enumeration across m = 2, 3, 4 and reference policy membership."""
    from src.simulation import paper_table_5_policies

    for m, expected_total in ((2, 22), (3, 312), (4, 27388)):
        pols = list(enumerate_full_policy_space(m))
        uniq = set(pols)
        assert count_policy_space(m)["total"] == expected_total
        assert len(pols) == expected_total
        assert len(uniq) == expected_total

    breakdown = policy_space_breakdown(4)
    assert sum(int(r["total_policies"]) for r in breakdown if r["policy_class"] == "layered") == 64
    assert sum(int(r["total_policies"]) for r in breakdown if r["policy_class"] == "selective") == 27324

    full_m4 = set(enumerate_full_policy_space(4))
    for pol in paper_table_5_policies().values():
        assert pol in full_m4
    assert SelectiveVerificationPolicy.flag_to_review((0, 1), 3) in full_m4
    assert LayeredPolicy((0, 2)) in full_m4
