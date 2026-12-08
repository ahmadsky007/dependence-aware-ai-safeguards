"""Independent Python implementation of dependence-aware AI-agent safeguard design."""

from __future__ import annotations

from src.copulas import (
    ClaytonCopula,
    Copula,
    GaussianCopula,
    GumbelCopula,
    IndependenceCopula,
    StudentTCopula,
    equicorrelation_matrix,
    factor_correlation_matrix,
    tau_to_clayton_theta,
    tau_to_elliptical_rho,
    tau_to_gumbel_theta,
)
from src.metrics import (
    MetricResult,
    empirical_metrics_from_decisions,
    layered_metrics,
    likelihood_ratio_thresholds,
    selective_metrics,
    total_expected_cost,
)
from src.patterns import (
    all_subset_allow_probs,
    copula_to_pattern_pmf,
    first_stage_and_reviewer_probs,
    generate_patterns,
    subset_allow_prob,
)
from src.policies import (
    LayeredPolicy,
    OptimizationResult,
    RouteAction,
    SelectiveVerificationPolicy,
    check_supermodularity,
    count_policy_space,
    enumerate_all_selective_policies,
    enumerate_full_policy_space,
    policy_space_breakdown,
    solve_global_optimal_policy,
    solve_optimal_baseline,
    solve_optimal_layered,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "Copula",
    "IndependenceCopula",
    "GaussianCopula",
    "StudentTCopula",
    "ClaytonCopula",
    "GumbelCopula",
    "tau_to_elliptical_rho",
    "tau_to_clayton_theta",
    "tau_to_gumbel_theta",
    "equicorrelation_matrix",
    "factor_correlation_matrix",
    "generate_patterns",
    "copula_to_pattern_pmf",
    "subset_allow_prob",
    "all_subset_allow_probs",
    "first_stage_and_reviewer_probs",
    "MetricResult",
    "total_expected_cost",
    "layered_metrics",
    "selective_metrics",
    "likelihood_ratio_thresholds",
    "empirical_metrics_from_decisions",
    "RouteAction",
    "LayeredPolicy",
    "SelectiveVerificationPolicy",
    "OptimizationResult",
    "count_policy_space",
    "enumerate_all_selective_policies",
    "enumerate_full_policy_space",
    "policy_space_breakdown",
    "check_supermodularity",
    "solve_optimal_layered",
    "solve_optimal_baseline",
    "solve_global_optimal_policy",
]
