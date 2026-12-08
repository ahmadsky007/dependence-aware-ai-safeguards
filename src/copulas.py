"""Copula models, correlation utilities, and Kendall's tau conversions.

Implements the five copula families analyzed in Li, Xu, & Zhao (2026),
*Dependence-Aware Risk Assessment and Optimal Design of AI-Agent Safeguard Systems*
(arXiv:2611.00386v1, Sections 2.2, 3.1, and 4; Tables 2 and 4):
- Independence copula (Scenario S0)
- Gaussian copula (Scenarios S1-S3, S7; Section 5)
- Student-t copula (Scenario S4; Section 5)
- Clayton copula (Scenario S5)
- Gumbel copula (Scenario S6)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np
from scipy.stats import multivariate_normal, multivariate_t, norm, t as student_t


def validate_u(u: Sequence[float] | np.ndarray, dim: int | None = None) -> np.ndarray:
    """Validate a probability vector u in [0, 1]^dim."""
    arr = np.asarray(u, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D probability vector, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError("Probability vector cannot be empty.")
    if dim is not None and arr.size != dim:
        raise ValueError(f"Expected dimension {dim}, got {arr.size}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Probability vector contains NaN or Inf.")
    if np.any(arr < 0.0) or np.any(arr > 1.0):
        raise ValueError(f"Probabilities must lie in [0, 1]; got min={arr.min()}, max={arr.max()}.")
    return arr


def validate_correlation_matrix(corr: Sequence[Sequence[float]] | np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Validate symmetry, unit diagonal, off-diagonals in (-1, 1), and positive definiteness."""
    mat = np.asarray(corr, dtype=float)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] == 0:
        raise ValueError(f"Expected non-empty square matrix, got shape {mat.shape}.")
    if not np.all(np.isfinite(mat)):
        raise ValueError("Correlation matrix contains NaN or Inf.")
    if not np.allclose(mat, mat.T, atol=tol, rtol=0.0):
        raise ValueError("Correlation matrix must be symmetric.")
    # Symmetrize floating-point noise before Cholesky check
    mat = 0.5 * (mat + mat.T)
    if not np.allclose(np.diag(mat), 1.0, atol=tol, rtol=0.0):
        raise ValueError("Correlation matrix diagonal entries must equal 1.")
    np.fill_diagonal(mat, 1.0)
    if mat.shape[0] > 1:
        off_mask = ~np.eye(mat.shape[0], dtype=bool)
        if np.any(np.abs(mat[off_mask]) >= 1.0):
            raise ValueError("Off-diagonal correlations must lie strictly in (-1, 1).")
    try:
        np.linalg.cholesky(mat)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Correlation matrix must be strictly positive definite.") from exc
    return mat


def tau_to_elliptical_rho(tau: float) -> float:
    """Convert Kendall's tau in (-1, 1) to Gaussian/Student-t correlation rho = sin(pi * tau / 2)."""
    if not np.isfinite(tau) or tau <= -1.0 or tau >= 1.0:
        raise ValueError(f"Kendall's tau must lie strictly in (-1, 1), got {tau}.")
    return float(np.sin(0.5 * np.pi * tau))


def tau_to_clayton_theta(tau: float) -> float:
    """Convert Kendall's tau in [0, 1) to Clayton parameter theta = 2 * tau / (1 - tau)."""
    if not np.isfinite(tau) or tau < 0.0 or tau >= 1.0:
        raise ValueError(f"Clayton Kendall's tau must lie in [0, 1), got {tau}.")
    return float(2.0 * tau / (1.0 - tau))


def tau_to_gumbel_theta(tau: float) -> float:
    """Convert Kendall's tau in [0, 1) to Gumbel parameter theta = 1 / (1 - tau)."""
    if not np.isfinite(tau) or tau < 0.0 or tau >= 1.0:
        raise ValueError(f"Gumbel Kendall's tau must lie in [0, 1), got {tau}.")
    return float(1.0 / (1.0 - tau))


def equicorrelation_matrix(dim: int, rho: float) -> np.ndarray:
    """Build and validate a dim x dim equicorrelation matrix (1 - rho) * I + rho * 11^T."""
    if dim < 1:
        raise ValueError(f"Dimension must be >= 1, got {dim}.")
    if not np.isfinite(rho):
        raise ValueError(f"Correlation rho must be finite, got {rho}.")
    mat = np.full((dim, dim), float(rho), dtype=float)
    np.fill_diagonal(mat, 1.0)
    return validate_correlation_matrix(mat)


def factor_correlation_matrix(loadings: Sequence[float] | np.ndarray) -> np.ndarray:
    """Build Scenario S7 factor correlation matrix diag(1 - b_j^2) + b b^T (p. 21)."""
    b = np.asarray(loadings, dtype=float)
    if b.ndim != 1 or b.size == 0:
        raise ValueError(f"Expected non-empty 1D loading vector, got shape {b.shape}.")
    if not np.all(np.isfinite(b)) or np.any(np.abs(b) >= 1.0):
        raise ValueError("Factor loadings must be finite with |b_j| < 1.")
    mat = np.outer(b, b) + np.diag(1.0 - b**2)
    return validate_correlation_matrix(mat)


class Copula(ABC):
    """Abstract base class for m-dimensional copulas C: [0, 1]^m -> [0, 1]."""

    def __init__(self, dim: int) -> None:
        if dim < 1:
            raise ValueError(f"Copula dimension must be >= 1, got {dim}.")
        self._dim = int(dim)

    @property
    def dim(self) -> int:
        """Return the copula dimension m."""
        return self._dim

    @abstractmethod
    def cdf(self, u: Sequence[float] | np.ndarray) -> float:
        """Evaluate copula CDF C(u_1, ..., u_m) in [0, 1]."""

    def _reduce_boundaries(self, u: Sequence[float] | np.ndarray) -> tuple[float | None, np.ndarray]:
        """Apply groundedness and uniform-margin axioms before internal CDF evaluation.

        Returns (exact_value, active_mask). If exact_value is not None, the caller
        can return it directly without evaluating multivariate quantiles or integrals.
        """
        arr = validate_u(u, dim=self._dim)
        if np.any(arr == 0.0):
            return 0.0, np.zeros(self._dim, dtype=bool)
        active = arr < 1.0
        n_active = int(np.sum(active))
        if n_active == 0:
            return 1.0, active
        if n_active == 1:
            return float(arr[active][0]), active
        return None, active


class IndependenceCopula(Copula):
    """Independence copula C^Pi(u) = prod_j u_j (Scenario S0)."""

    def cdf(self, u: Sequence[float] | np.ndarray) -> float:
        arr = validate_u(u, dim=self._dim)
        return float(np.prod(arr))


class GaussianCopula(Copula):
    """Gaussian copula C_Sigma(u) = Phi_{m,Sigma}(Phi^{-1}(u_1), ..., Phi^{-1}(u_m))."""

    def __init__(
        self,
        corr: Sequence[Sequence[float]] | np.ndarray,
        abseps: float = 1e-10,
        releps: float = 1e-10,
        maxpts: int = 1_000_000,
        seed: int = 42,
    ) -> None:
        validated = validate_correlation_matrix(corr)
        super().__init__(dim=validated.shape[0])
        self.corr = validated
        self.abseps = float(abseps)
        self.releps = float(releps)
        self.maxpts = int(maxpts)
        self.seed = int(seed)

    def cdf(self, u: Sequence[float] | np.ndarray) -> float:
        exact, active = self._reduce_boundaries(u)
        if exact is not None:
            return exact
        arr = np.asarray(u, dtype=float)
        u_sub = arr[active]
        z_sub = norm.ppf(u_sub)
        corr_sub = self.corr[np.ix_(active, active)]
        val = float(
            multivariate_normal.cdf(
                z_sub,
                mean=np.zeros(u_sub.size, dtype=float),
                cov=corr_sub,
                abseps=self.abseps,
                releps=self.releps,
                maxpts=self.maxpts,
                rng=np.random.default_rng(self.seed),
            )
        )
        return float(np.clip(val, 0.0, 1.0))


class StudentTCopula(Copula):
    """Student-t copula C_{Sigma, nu}(u) = T_{m,Sigma,nu}(t_nu^{-1}(u_1), ..., t_nu^{-1}(u_m))."""

    def __init__(
        self,
        corr: Sequence[Sequence[float]] | np.ndarray,
        df: float,
        maxpts: int = 200_000,
        seed: int = 42,
    ) -> None:
        validated = validate_correlation_matrix(corr)
        if not np.isfinite(df) or df <= 0.0:
            raise ValueError(f"Degrees of freedom df must be finite and > 0, got {df}.")
        super().__init__(dim=validated.shape[0])
        self.corr = validated
        self.df = float(df)
        self.maxpts = int(maxpts)
        self.seed = int(seed)

    def cdf(self, u: Sequence[float] | np.ndarray) -> float:
        exact, active = self._reduce_boundaries(u)
        if exact is not None:
            return exact
        arr = np.asarray(u, dtype=float)
        u_sub = arr[active]
        x_sub = student_t.ppf(u_sub, df=self.df)
        corr_sub = self.corr[np.ix_(active, active)]
        val = float(
            multivariate_t.cdf(
                x_sub,
                loc=np.zeros(u_sub.size, dtype=float),
                shape=corr_sub,
                df=self.df,
                maxpts=self.maxpts,
                random_state=np.random.default_rng(self.seed),
            )
        )
        return float(np.clip(val, 0.0, 1.0))


class ClaytonCopula(Copula):
    """Exchangeable Clayton copula with parameter theta >= 0 (lower-tail dependent)."""

    def __init__(self, dim: int, theta: float) -> None:
        super().__init__(dim=dim)
        if not np.isfinite(theta) or theta < 0.0:
            raise ValueError(f"Clayton parameter theta must be finite and >= 0, got {theta}.")
        self.theta = float(theta)

    def cdf(self, u: Sequence[float] | np.ndarray) -> float:
        exact, active = self._reduce_boundaries(u)
        if exact is not None:
            return exact
        arr = np.asarray(u, dtype=float)
        u_sub = arr[active]
        if self.theta == 0.0:
            return float(np.prod(u_sub))
        # expm1(-theta * log(u)) == u^(-theta) - 1 without cancellation near theta=0
        excess = float(np.sum(np.expm1(-self.theta * np.log(u_sub))))
        val = float(np.exp(-np.log1p(excess) / self.theta))
        return float(np.clip(val, 0.0, 1.0))


class GumbelCopula(Copula):
    """Exchangeable Gumbel copula with parameter theta >= 1 (upper-tail dependent)."""

    def __init__(self, dim: int, theta: float) -> None:
        super().__init__(dim=dim)
        if not np.isfinite(theta) or theta < 1.0:
            raise ValueError(f"Gumbel parameter theta must be finite and >= 1, got {theta}.")
        self.theta = float(theta)

    def cdf(self, u: Sequence[float] | np.ndarray) -> float:
        exact, active = self._reduce_boundaries(u)
        if exact is not None:
            return exact
        arr = np.asarray(u, dtype=float)
        u_sub = arr[active]
        if self.theta == 1.0:
            return float(np.prod(u_sub))
        neg_log_u = -np.log(u_sub)
        scale = float(np.max(neg_log_u))
        scaled_sum = float(np.sum((neg_log_u / scale) ** self.theta))
        val = float(np.exp(-scale * (scaled_sum ** (1.0 / self.theta))))
        return float(np.clip(val, 0.0, 1.0))
