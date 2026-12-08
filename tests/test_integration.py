"""End-to-end integration, full Table 6 & Figure 2 reproduction, and stress tests."""

from __future__ import annotations

import numpy as np
import pytest

import src
from src import (
    ClaytonCopula,
    GaussianCopula,
    GumbelCopula,
    IndependenceCopula,
    LayeredPolicy,
    OptimizationResult,
    RouteAction,
    SelectiveVerificationPolicy,
    StudentTCopula,
    copula_to_pattern_pmf,
    count_policy_space,
    equicorrelation_matrix,
    factor_correlation_matrix,
    generate_patterns,
    likelihood_ratio_thresholds,
    solve_global_optimal_policy,
    solve_optimal_baseline,
    solve_optimal_layered,
    tau_to_clayton_theta,
    tau_to_elliptical_rho,
    tau_to_gumbel_theta,
)
from src.patterns import first_stage_and_reviewer_probs
from src.policies import (
    enumerate_layered_policies,
    enumerate_selective_pairs,
    solve_unconstrained_selective_for_pair,
)

# Table 3 benchmark parameters (0-indexed: D1..D4 -> 0..3)
P1_BLOCK = np.array([1.0 - 0.160, 1.0 - 0.080, 1.0 - 0.100, 1.0 - 0.035])
P0_BLOCK = np.array([0.030, 0.120, 0.050, 0.025])
COSTS = np.array([0.20, 0.35, 0.65, 2.00])

# Eq. (4.1) benchmark operating parameters
OMEGA = 0.10
ELL_M = 100.0
ELL_B = 10.0
ALPHA = 0.05
BETA = 0.10


def _build_scenario_pair(scenario: str) -> tuple[np.ndarray, np.ndarray]:
    """Construct (q1, q0) pattern PMFs for any Table 4 scenario S0-S7."""
    if scenario == "S0":
        c1 = IndependenceCopula(4)
        c0 = IndependenceCopula(4)
    elif scenario == "S1":
        rho = tau_to_elliptical_rho(0.30)
        c1 = GaussianCopula(equicorrelation_matrix(4, rho))
        c0 = GaussianCopula(equicorrelation_matrix(4, rho))
    elif scenario == "S2":
        c1 = GaussianCopula(equicorrelation_matrix(4, tau_to_elliptical_rho(0.50)))
        c0 = GaussianCopula(equicorrelation_matrix(4, tau_to_elliptical_rho(0.10)))
    elif scenario == "S3":
        c1 = GaussianCopula(equicorrelation_matrix(4, tau_to_elliptical_rho(0.10)))
        c0 = GaussianCopula(equicorrelation_matrix(4, tau_to_elliptical_rho(0.50)))
    elif scenario == "S4":
        rho = tau_to_elliptical_rho(0.30)
        corr = equicorrelation_matrix(4, rho)
        c1 = StudentTCopula(corr, df=5)
        c0 = StudentTCopula(corr, df=5)
    elif scenario == "S5":
        theta = tau_to_clayton_theta(0.30)
        c1 = ClaytonCopula(4, theta)
        c0 = ClaytonCopula(4, theta)
    elif scenario == "S6":
        theta = tau_to_gumbel_theta(0.30)
        c1 = GumbelCopula(4, theta)
        c0 = GumbelCopula(4, theta)
    elif scenario == "S7":
        c1 = GaussianCopula(factor_correlation_matrix([0.35, 0.85, 0.75, 0.45]))
        c0 = GaussianCopula(factor_correlation_matrix([0.80, 0.70, 0.30, 0.55]))
    else:
        raise ValueError(f"Unknown scenario {scenario!r}.")
    return copula_to_pattern_pmf(c1, P1_BLOCK), copula_to_pattern_pmf(c0, P0_BLOCK)


@pytest.fixture(scope="module")
def all_scenario_pmfs() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Precompute Table 4 Scenarios S0-S7 once for the integration module."""
    return {f"S{i}": _build_scenario_pair(f"S{i}") for i in range(8)}


def test_package_top_level_exports() -> None:
    """Verify src package exposes __version__ and all declared __all__ symbols."""
    assert src.__version__ == "0.1.0"
    assert hasattr(src, "__all__") and len(src.__all__) >= 25
    for name in src.__all__:
        assert hasattr(src, name), f"Missing top-level export {name!r} in src"


@pytest.mark.parametrize(
    "scenario,expected_base_label,base_metrics,expected_full_pol,full_metrics",
    [
        (
            "S3",
            "L(1,3)",
            (0.0233, 0.0658, 0.7779, 1.6032),
            ((0, 1), 3, {(1, 1)}, {(1, 0), (0, 1)}),  # R2
            (0.0297, 0.0326, 0.7831, 1.3740),
        ),
        (
            "S4",
            "L(1,3)",
            (0.0460, 0.0693, 0.7779, 1.8612),
            ((0, 1), 3, {(1, 0), (1, 1)}, {(0, 1)}),  # R3
            (0.0485, 0.0385, 0.7617, 1.5938),
        ),
        (
            "S6",
            "L(1,3)",
            (0.0345, 0.0651, 0.7779, 1.7084),
            ((0, 1), 3, {(1, 1)}, {(1, 0), (0, 1)}),  # R2
            (0.0432, 0.0275, 0.7843, 1.4635),
        ),
    ],
)
def test_remaining_table6_scenarios_s3_s4_s6_end_to_end(
    all_scenario_pmfs: dict[str, tuple[np.ndarray, np.ndarray]],
    scenario: str,
    expected_base_label: str,
    base_metrics: tuple[float, float, float, float],
    expected_full_pol: tuple[tuple[int, ...], int, set[tuple[int, ...]], set[tuple[int, ...]]],
    full_metrics: tuple[float, float, float, float],
) -> None:
    """Reproduce remaining Table 5 & Table 6 rows (S3, S4 Student-t5, S6 Gumbel) to 4 decimals."""
    q1, q0 = all_scenario_pmfs[scenario]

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


def test_figure2_independence_misspecification_six_of_eight_violations(
    all_scenario_pmfs: dict[str, tuple[np.ndarray, np.ndarray]],
) -> None:
    """Reproduce Figure 2 & p. 23: S0-selected R1 violates M <= 0.05 in 6 of 8 scenarios."""
    q1_s0, q0_s0 = all_scenario_pmfs["S0"]
    s0_opt = solve_global_optimal_policy(
        q1_s0, q0_s0, COSTS, OMEGA, objective="J", alpha=ALPHA, beta=BETA, ell_m=ELL_M, ell_b=ELL_B
    )
    assert s0_opt.status == "OPTIMAL"
    assert isinstance(s0_opt.policy, SelectiveVerificationPolicy)
    r1 = s0_opt.policy

    violated: list[str] = []
    feasible: list[str] = []
    r1_evals: dict[str, float] = {}
    r1_j: dict[str, float] = {}

    for scen in [f"S{i}" for i in range(8)]:
        q1, q0 = all_scenario_pmfs[scen]
        m_r1 = r1.evaluate_metrics(q1, q0, COSTS, OMEGA, ELL_M, ELL_B)
        r1_evals[scen] = m_r1.M
        r1_j[scen] = m_r1.J
        if m_r1.M > ALPHA:
            violated.append(scen)
        else:
            feasible.append(scen)

        # Every dependence-aware DAPOA policy remains feasible and outperforms baseline
        base = solve_optimal_baseline(
            q1, q0, COSTS, OMEGA, objective="J", alpha=ALPHA, beta=BETA, ell_m=ELL_M, ell_b=ELL_B
        )
        full = solve_global_optimal_policy(
            q1, q0, COSTS, OMEGA, objective="J", alpha=ALPHA, beta=BETA, ell_m=ELL_M, ell_b=ELL_B
        )
        assert base.status == "OPTIMAL" and base.metrics is not None
        assert full.status == "OPTIMAL" and full.metrics is not None
        assert full.metrics.M <= ALPHA + 1e-7
        assert full.metrics.B <= BETA + 1e-7
        assert full.metrics.J <= base.metrics.J + 1e-12

    assert violated == ["S1", "S2", "S4", "S5", "S6", "S7"]
    assert feasible == ["S0", "S3"]
    assert r1_evals["S0"] == pytest.approx(0.0342, abs=1e-4)
    assert r1_evals["S5"] == pytest.approx(0.0905, abs=1e-4)
    assert r1_j["S3"] == pytest.approx(1.4918, abs=1e-4)


def test_proposition31_monotone_comparative_statics_all_families() -> None:
    """Proposition 3.1: stronger positive dependence increases M & K and decreases B for layered rules."""
    policies = [LayeredPolicy((0, 1)), LayeredPolicy((0, 2, 3)), LayeredPolicy((1, 2, 0))]

    family_grids = [
        ("Gaussian", [GaussianCopula(equicorrelation_matrix(4, tau_to_elliptical_rho(t))) for t in (0.0, 0.2, 0.4, 0.6)], 1e-10),
        ("Clayton", [ClaytonCopula(4, tau_to_clayton_theta(t)) for t in (0.0, 0.2, 0.4, 0.6)], 1e-10),
        ("Gumbel", [GumbelCopula(4, tau_to_gumbel_theta(t)) for t in (0.0, 0.2, 0.4, 0.6)], 1e-10),
        ("StudentT5", [StudentTCopula(equicorrelation_matrix(4, tau_to_elliptical_rho(t)), df=5) for t in (0.1, 0.4)], 1e-5),
    ]

    for _, copulas, tol in family_grids:
        pmfs = [
            (copula_to_pattern_pmf(c, P1_BLOCK), copula_to_pattern_pmf(c, P0_BLOCK))
            for c in copulas
        ]
        for pol in policies:
            seq_metrics = [
                pol.evaluate_metrics(q1, q0, COSTS, OMEGA, ELL_M, ELL_B) for q1, q0 in pmfs
            ]
            for prev, nxt in zip(seq_metrics, seq_metrics[1:]):
                assert nxt.M >= prev.M - tol
                assert nxt.B <= prev.B + tol
                assert nxt.K >= prev.K - tol


def test_theorem34_thresholds_match_unconstrained_eq38_optimizer() -> None:
    """Theorem 3.4 likelihood-ratio threshold rule agrees with Eq. (3.8) unconstrained optimizer."""
    p1_f = np.array([0.82, 0.90])
    p0_f = np.array([0.04, 0.14])
    kappa_1 = 0.95
    kappa_0 = 0.04
    omega_test = 0.25
    ell_m = 40.0
    ell_b = 12.0

    clay = ClaytonCopula(2, tau_to_clayton_theta(0.40))
    q1_f = copula_to_pattern_pmf(clay, p1_f)
    q0_f = copula_to_pattern_pmf(clay, p0_f)

    # Product extension with conditionally independent reviewer D_2
    q1 = np.empty((2, 2, 2), dtype=float)
    q0 = np.empty((2, 2, 2), dtype=float)
    q1[..., 0] = q1_f * (1.0 - kappa_1)
    q1[..., 1] = q1_f * kappa_1
    q0[..., 0] = q0_f * (1.0 - kappa_0)
    q0[..., 1] = q0_f * kappa_0

    s1, _ = first_stage_and_reviewer_probs(q1, (0, 1), 2)
    s0, _ = first_stage_and_reviewer_probs(q0, (0, 1), 2)

    # Case 1: reviewer cost strictly below Theorem 3.4 bound (referral interval non-empty)
    c_h_low = 1.5
    th_low = likelihood_ratio_thresholds(kappa_1, kappa_0, c_h_low, ell_m, ell_b)
    assert th_low["referral_viable"] is True
    opt_low = solve_unconstrained_selective_for_pair(
        q1, q0, (0, 1), 2, [0.1, 0.2, c_h_low], omega_test, ell_m, ell_b
    )
    assert isinstance(opt_low.policy, SelectiveVerificationPolicy)
    for w in generate_patterns(2):
        ratio = (omega_test * s1[w]) / ((1.0 - omega_test) * s0[w])
        expected = (
            RouteAction.ACCEPT
            if ratio < float(th_low["lambda_A"])
            else (RouteAction.REVIEW if ratio <= float(th_low["lambda_B"]) else RouteAction.REJECT)
        )
        assert opt_low.policy.action_for(w) == expected

    # Case 2: reviewer cost strictly above Theorem 3.4 bound (referral collapses completely)
    c_h_high = float(th_low["cost_bound"]) + 0.5
    th_high = likelihood_ratio_thresholds(kappa_1, kappa_0, c_h_high, ell_m, ell_b)
    assert th_high["referral_viable"] is False
    opt_high = solve_unconstrained_selective_for_pair(
        q1, q0, (0, 1), 2, [0.1, 0.2, c_h_high], omega_test, ell_m, ell_b
    )
    assert isinstance(opt_high.policy, SelectiveVerificationPolicy)
    assert opt_high.policy.refer_set == frozenset()


def test_pool_size_scaling_and_hierarchy_m1_to_m5() -> None:
    """Verify end-to-end scaling for m = 1, 2, 3, and 5 safeguard pools."""
    # Combinatorial identity verification across m = 1, 2, 3, 5
    assert count_policy_space(1)["total"] == len(enumerate_layered_policies(1))
    for m in (2, 3):
        counts = count_policy_space(m)
        assert counts["layered"] == len(enumerate_layered_policies(m))
        assert counts["selective_pairs"] == len(enumerate_selective_pairs(m))

    # m = 1 degenerate single-safeguard pool
    q1_1d = np.array([0.04, 0.96], dtype=float)
    q0_1d = np.array([0.97, 0.03], dtype=float)
    res_1d = solve_global_optimal_policy(
        q1_1d, q0_1d, [0.5], omega=0.10, objective="J", alpha=0.05, beta=0.05, ell_m=100.0, ell_b=10.0
    )
    assert res_1d.status == "OPTIMAL"
    assert isinstance(res_1d.policy, LayeredPolicy)
    assert res_1d.policy.order == (0,)

    # m = 5 heterogeneous Clayton pool: verify hierarchy J_full <= J_baseline <= J_layered
    p1_5 = np.array([0.82, 0.88, 0.91, 0.94, 0.97])
    p0_5 = np.array([0.04, 0.10, 0.06, 0.03, 0.02])
    c_5 = np.array([0.15, 0.30, 0.50, 0.90, 2.10])
    clay5 = ClaytonCopula(5, tau_to_clayton_theta(0.30))
    q1_5 = copula_to_pattern_pmf(clay5, p1_5)
    q0_5 = copula_to_pattern_pmf(clay5, p0_5)

    lay5 = solve_optimal_layered(
        q1_5, q0_5, c_5, omega=0.10, objective="J", alpha=0.05, beta=0.10, ell_m=100.0, ell_b=10.0
    )
    base5 = solve_optimal_baseline(
        q1_5, q0_5, c_5, omega=0.10, objective="J", alpha=0.05, beta=0.10, ell_m=100.0, ell_b=10.0
    )
    full5 = solve_global_optimal_policy(
        q1_5, q0_5, c_5, omega=0.10, objective="J", alpha=0.05, beta=0.10, ell_m=100.0, ell_b=10.0
    )
    assert lay5.status == "OPTIMAL" and lay5.metrics is not None
    assert base5.status == "OPTIMAL" and base5.metrics is not None
    assert full5.status == "OPTIMAL" and full5.metrics is not None
    assert full5.metrics.J <= base5.metrics.J + 1e-12
    assert base5.metrics.J <= lay5.metrics.J + 1e-12


def test_edge_cases_degenerate_margin_boundary_priors_and_admissible_restrictions(
    all_scenario_pmfs: dict[str, tuple[np.ndarray, np.ndarray]],
) -> None:
    """Verify zero-miss degenerate safeguards, omega in {0, 1}, and subset/pair restrictions."""
    # Degenerate zero-miss fourth safeguard (like Sonnet in Table 9)
    p1_deg = np.array([0.84, 0.92, 0.90, 1.0])
    p0_deg = np.array([0.03, 0.12, 0.05, 0.02])
    gauss = GaussianCopula(equicorrelation_matrix(4, tau_to_elliptical_rho(0.30)))
    q1_deg = copula_to_pattern_pmf(gauss, p1_deg)
    q0_deg = copula_to_pattern_pmf(gauss, p0_deg)

    deg_res = solve_global_optimal_policy(
        q1_deg, q0_deg, COSTS, omega=0.50, objective="J", alpha=0.05, beta=0.10, ell_m=100.0, ell_b=10.0
    )
    assert deg_res.status == "OPTIMAL" and deg_res.metrics is not None
    assert np.isfinite(deg_res.metrics.J)

    q1, q0 = all_scenario_pmfs["S1"]
    # Boundary priors omega = 0.0 and omega = 1.0
    res_w0 = solve_global_optimal_policy(
        q1, q0, COSTS, omega=0.0, objective="J", alpha=0.10, beta=0.10, ell_m=100.0, ell_b=10.0
    )
    res_w1 = solve_global_optimal_policy(
        q1, q0, COSTS, omega=1.0, objective="J", alpha=0.05, beta=0.10, ell_m=100.0, ell_b=10.0
    )
    assert res_w0.status == "OPTIMAL" and res_w0.metrics is not None
    assert res_w1.status == "OPTIMAL" and res_w1.metrics is not None
    assert res_w0.metrics.J == pytest.approx(res_w0.metrics.K + 10.0 * res_w0.metrics.B, abs=1e-12)
    assert res_w1.metrics.J == pytest.approx(res_w1.metrics.K + 100.0 * res_w1.metrics.M, abs=1e-12)

    # Admissible subsets / pairs filtering restricts DAPOA strictly inside permitted sets
    res_restricted = solve_global_optimal_policy(
        q1,
        q0,
        COSTS,
        OMEGA,
        objective="J",
        alpha=ALPHA,
        beta=BETA,
        ell_m=ELL_M,
        ell_b=ELL_B,
        admissible_subsets=[[0, 2]],
        admissible_pairs=[((0, 2), 3)],
    )
    assert res_restricted.status == "OPTIMAL"
    assert isinstance(res_restricted, OptimizationResult)
    if isinstance(res_restricted.policy, LayeredPolicy):
        assert res_restricted.policy.subset == frozenset({0, 2})
    elif isinstance(res_restricted.policy, SelectiveVerificationPolicy):
        assert (res_restricted.policy.first_stage, res_restricted.policy.reviewer) == ((0, 2), 3)


def test_deterministic_reproducibility_end_to_end() -> None:
    """Running Gaussian & Student-t5 copula -> pattern -> DAPOA pipelines twice is bitwise identical."""
    rho = tau_to_elliptical_rho(0.30)
    corr = equicorrelation_matrix(4, rho)

    for cop_cls in (lambda: GaussianCopula(corr), lambda: StudentTCopula(corr, df=5)):
        q1_a = copula_to_pattern_pmf(cop_cls(), P1_BLOCK)
        q0_a = copula_to_pattern_pmf(cop_cls(), P0_BLOCK)
        res_a = solve_global_optimal_policy(
            q1_a, q0_a, COSTS, OMEGA, objective="J", alpha=ALPHA, beta=BETA, ell_m=ELL_M, ell_b=ELL_B
        )

        q1_b = copula_to_pattern_pmf(cop_cls(), P1_BLOCK)
        q0_b = copula_to_pattern_pmf(cop_cls(), P0_BLOCK)
        res_b = solve_global_optimal_policy(
            q1_b, q0_b, COSTS, OMEGA, objective="J", alpha=ALPHA, beta=BETA, ell_m=ELL_M, ell_b=ELL_B
        )

        assert np.array_equal(q1_a, q1_b)
        assert np.array_equal(q0_a, q0_b)
        assert res_a.policy == res_b.policy
        assert res_a.metrics == res_b.metrics
