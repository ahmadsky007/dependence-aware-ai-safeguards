"""Unit, boundary, axiom, and numerical cross-check tests for src/copulas.py."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import chi2, norm, t as student_t

from src.copulas import (
    ClaytonCopula,
    GaussianCopula,
    GumbelCopula,
    IndependenceCopula,
    StudentTCopula,
    equicorrelation_matrix,
    factor_correlation_matrix,
    tau_to_clayton_theta,
    tau_to_elliptical_rho,
    tau_to_gumbel_theta,
    validate_correlation_matrix,
    validate_u,
)


def _all_families_4d():
    rho = tau_to_elliptical_rho(0.30)
    corr = equicorrelation_matrix(4, rho)
    return [
        IndependenceCopula(4),
        GaussianCopula(corr),
        StudentTCopula(corr, df=5.0),
        ClaytonCopula(4, theta=tau_to_clayton_theta(0.30)),
        GumbelCopula(4, theta=tau_to_gumbel_theta(0.30)),
    ]


@pytest.mark.parametrize("copula", _all_families_4d(), ids=lambda c: type(c).__name__)
def test_copula_axioms_and_frechet_bounds(copula) -> None:
    """Check groundedness, all-ones, uniform margins, and Frechet-Hoeffding bounds."""
    assert copula.cdf([1.0, 1.0, 1.0, 1.0]) == pytest.approx(1.0, abs=1e-12)
    assert copula.cdf([0.0, 0.5, 0.8, 0.9]) == 0.0
    assert copula.cdf([0.7, 0.0, 0.0, 1.0]) == 0.0

    # Uniform margins: C(1, ..., u_j, ..., 1) == u_j
    for j in range(4):
        u = np.ones(4)
        u[j] = 0.23
        assert copula.cdf(u) == pytest.approx(0.23, abs=1e-12)

    # Frechet-Hoeffding bounds across test points (including Table 3 Y=1 allow margins)
    for u in ([0.16, 0.08, 0.10, 0.035], [0.5, 0.5, 0.5, 0.5], [0.97, 0.88, 0.95, 0.975]):
        val = copula.cdf(u)
        lower = max(0.0, float(np.sum(u)) - 3.0)
        upper = float(np.min(u))
        assert lower - 1e-12 <= val <= upper + 1e-12


def test_tau_conversions_match_table_4() -> None:
    """Verify Kendall's tau parameter mappings from Section 4 (p. 21)."""
    assert tau_to_elliptical_rho(0.10) == pytest.approx(np.sin(0.05 * np.pi), abs=1e-12)
    assert tau_to_elliptical_rho(0.30) == pytest.approx(np.sin(0.15 * np.pi), abs=1e-12)
    assert tau_to_elliptical_rho(0.50) == pytest.approx(np.sqrt(2.0) / 2.0, abs=1e-12)
    assert tau_to_clayton_theta(0.30) == pytest.approx(6.0 / 7.0, abs=1e-12)
    assert tau_to_gumbel_theta(0.30) == pytest.approx(10.0 / 7.0, abs=1e-12)


def test_factor_correlation_matrix_scenario_s7() -> None:
    """Verify Scenario S7 Sigma_0 and Sigma_1 structure (p. 21)."""
    b0 = np.array([0.80, 0.70, 0.30, 0.55])
    b1 = np.array([0.35, 0.85, 0.75, 0.45])
    s0 = factor_correlation_matrix(b0)
    s1 = factor_correlation_matrix(b1)
    assert np.allclose(np.diag(s0), 1.0)
    assert np.allclose(np.diag(s1), 1.0)
    assert s0[0, 1] == pytest.approx(0.560, abs=1e-12)
    assert s1[1, 2] == pytest.approx(0.6375, abs=1e-12)


@pytest.mark.parametrize(
    "bad_u",
    [
        [-0.01, 0.5],
        [0.5, 1.01],
        [np.nan, 0.5],
        [0.5],
        [[0.5, 0.5]],
    ],
)
def test_invalid_u_rejected(bad_u) -> None:
    with pytest.raises(ValueError):
        validate_u(bad_u, dim=2)


def test_invalid_correlation_matrices_rejected() -> None:
    # Asymmetric
    with pytest.raises(ValueError):
        validate_correlation_matrix([[1.0, 0.2], [0.1, 1.0]])
    # Non-unit diagonal
    with pytest.raises(ValueError):
        validate_correlation_matrix([[0.9, 0.2], [0.2, 1.0]])
    # Off-diagonal == 1.0 (singular)
    with pytest.raises(ValueError):
        validate_correlation_matrix([[1.0, 1.0], [1.0, 1.0]])
    # Non-PD 4x4 equicorrelated (rho <= -1/3)
    with pytest.raises(ValueError):
        equicorrelation_matrix(4, -0.4)
    # Invalid factor loading >= 1
    with pytest.raises(ValueError):
        factor_correlation_matrix([0.5, 1.0, 0.2])
    # NaN entry
    with pytest.raises(ValueError):
        validate_correlation_matrix([[1.0, np.nan], [np.nan, 1.0]])


def test_invalid_copula_parameters_rejected() -> None:
    corr2 = equicorrelation_matrix(2, 0.3)
    with pytest.raises(ValueError):
        StudentTCopula(corr2, df=0.0)
    with pytest.raises(ValueError):
        StudentTCopula(corr2, df=-3.0)
    with pytest.raises(ValueError):
        ClaytonCopula(2, theta=-0.1)
    with pytest.raises(ValueError):
        GumbelCopula(2, theta=0.99)
    with pytest.raises(ValueError):
        IndependenceCopula(0)


def test_independence_limits_and_stability() -> None:
    u = np.array([0.16, 0.08, 0.10, 0.035])
    ind = IndependenceCopula(4).cdf(u)
    assert GaussianCopula(np.eye(4)).cdf(u) == pytest.approx(ind, abs=1e-9)
    assert ClaytonCopula(4, theta=0.0).cdf(u) == pytest.approx(ind, abs=1e-12)
    assert ClaytonCopula(4, theta=1e-8).cdf(u) == pytest.approx(ind, abs=1e-7)
    assert GumbelCopula(4, theta=1.0).cdf(u) == pytest.approx(ind, abs=1e-12)

    # Extreme small probabilities remain valid and finite
    u_tiny = np.array([1e-6, 1e-6, 1e-6, 1e-6])
    for cop in _all_families_4d():
        val = cop.cdf(u_tiny)
        assert np.isfinite(val) and 0.0 <= val <= 1e-6


def test_hand_calculations_and_lower_orthant_monotonicity() -> None:
    """Verify analytical 2D tail asymmetry and Table 2 ordering."""
    u2 = [0.16, 0.08]
    assert IndependenceCopula(2).cdf(u2) == pytest.approx(0.0128, abs=1e-12)
    assert GumbelCopula(2, theta=tau_to_gumbel_theta(0.30)).cdf(u2) == pytest.approx(0.02846, abs=1e-4)
    assert ClaytonCopula(2, theta=tau_to_clayton_theta(0.30)).cdf(u2) == pytest.approx(0.05240, abs=1e-4)

    # Table 2 lower-orthant monotonicity: larger dependence => larger C(u)
    u4 = [0.16, 0.08, 0.10, 0.035]
    g_vals = [GaussianCopula(equicorrelation_matrix(4, tau_to_elliptical_rho(t))).cdf(u4) for t in (0.0, 0.1, 0.3, 0.5)]
    t_vals = [StudentTCopula(equicorrelation_matrix(4, tau_to_elliptical_rho(t)), df=5.0).cdf(u4) for t in (0.0, 0.1, 0.3, 0.5)]
    c_vals = [ClaytonCopula(4, tau_to_clayton_theta(t)).cdf(u4) for t in (0.0, 0.1, 0.3, 0.5)]
    gu_vals = [GumbelCopula(4, tau_to_gumbel_theta(t)).cdf(u4) for t in (0.0, 0.1, 0.3, 0.5)]
    for vals in (g_vals, t_vals, c_vals, gu_vals):
        assert all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))


def test_gaussian_and_student_t_against_exact_1d_factor_integrals() -> None:
    """Cross-check 4D MVN/MVT copula CDFs against exact 1D quadrature factor integrals."""
    u = np.array([0.16, 0.08, 0.10, 0.035])

    # 1. Gaussian Scenario S1 (equicorrelated rho) and S7 (factor loadings b1)
    rho_s1 = tau_to_elliptical_rho(0.30)
    b_s1 = np.full(4, np.sqrt(rho_s1))
    b_s7 = np.array([0.35, 0.85, 0.75, 0.45])

    for b in (b_s1, b_s7):
        z = norm.ppf(u)
        denom = np.sqrt(1.0 - b**2)
        exact_gauss, _ = quad(
            lambda x: np.prod(norm.cdf((z - b * x) / denom)) * norm.pdf(x),
            -10.0,
            10.0,
            epsabs=1e-11,
            epsrel=1e-11,
        )
        cop_gauss = GaussianCopula(factor_correlation_matrix(b))
        assert cop_gauss.cdf(u) == pytest.approx(exact_gauss, abs=1e-6)
        # Repeat call is strictly deterministic
        assert cop_gauss.cdf(u) == cop_gauss.cdf(u)

    # 2. Student-t Scenario S4 (equicorrelated rho_s1, df=5) via chi2 mixing:
    # T_j = sqrt(nu / W) * Z_j, where W ~ chi2(nu) and Z_j = b_j X + sqrt(1-b_j^2) E_j
    nu = 5.0
    x_t = student_t.ppf(u, df=nu)
    denom_s1 = np.sqrt(1.0 - b_s1**2)

    def inner_given_w(w: float) -> float:
        scale = np.sqrt(w / nu)
        val, _ = quad(
            lambda x: np.prod(norm.cdf((x_t * scale - b_s1 * x) / denom_s1)) * norm.pdf(x),
            -10.0,
            10.0,
            epsabs=1e-9,
            epsrel=1e-9,
        )
        return val * chi2.pdf(w, df=nu)

    exact_t, _ = quad(inner_given_w, 1e-4, 50.0, epsabs=1e-7, epsrel=1e-7)
    cop_t = StudentTCopula(equicorrelation_matrix(4, rho_s1), df=nu)
    assert cop_t.cdf(u) == pytest.approx(exact_t, abs=1e-4)
