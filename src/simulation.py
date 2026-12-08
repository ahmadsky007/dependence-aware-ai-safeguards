"""Simulation benchmark parameters, Table 3 pool, Table 4 scenarios, and Table 5 policies.

Centralizes the exact empirical-design specification of Section 4 in
Li, Xu, & Zhao (2026), *Dependence-Aware Risk Assessment and Optimal Design
of AI-Agent Safeguard Systems* (`arXiv:2611.00386v1`):

- Table 3 (p. 21): Heterogeneous 4-safeguard pool D_1..D_4 with miss rates
  (1 - p_{j1}), false-block rates p_{j0}, and invocation costs c_j.
- Eqs. (4.1)-(4.2) (p. 21): Benchmark operating parameters
  omega = 0.10, (alpha, beta) = (0.05, 0.10), (ell_M, ell_B) = (100, 10), budget b = 2.0.
- Table 4 (pp. 21-22): Dependence scenarios S0-S7 spanning Independence, Gaussian,
  asymmetric Gaussian, Student-t_5, Clayton, Gumbel, and pair-specific factor Gaussian.
- Table 5 (p. 22) & Table 7 (p. 24): Reference selective policies R1-R6.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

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
from src.patterns import (
    copula_to_pattern_pmf,
    generate_patterns,
    marginal_blocking_probs,
    pattern_to_str,
)
from src.policies import SelectiveVerificationPolicy


@dataclass(frozen=True)
class SafeguardPoolSpec:
    """Marginals and invocation costs of an m-safeguard pool (Table 3, p. 21)."""

    names: tuple[str, ...]
    miss_probs: np.ndarray
    false_block_probs: np.ndarray
    costs: np.ndarray

    def __post_init__(self) -> None:
        m = len(self.names)
        miss = np.asarray(self.miss_probs, dtype=float)
        fb = np.asarray(self.false_block_probs, dtype=float)
        cost_arr = np.asarray(self.costs, dtype=float)
        if m == 0 or miss.shape != (m,) or fb.shape != (m,) or cost_arr.shape != (m,):
            raise ValueError("All pool arrays must have consistent non-empty 1D length m.")
        object.__setattr__(self, "miss_probs", miss)
        object.__setattr__(self, "false_block_probs", fb)
        object.__setattr__(self, "costs", cost_arr)

    @property
    def dim(self) -> int:
        """Number of candidate safeguards m."""
        return len(self.names)

    @property
    def p1_block(self) -> np.ndarray:
        """Blocking probability vector P(D_j = 1 | Y = 1) = 1 - miss_probs."""
        return 1.0 - self.miss_probs

    @property
    def p0_block(self) -> np.ndarray:
        """False-block probability vector P(D_j = 1 | Y = 0) = false_block_probs."""
        return self.false_block_probs.copy()

    def to_dataframe(self) -> pd.DataFrame:
        """Export pool parameters in Table 3 tabular format."""
        return pd.DataFrame(
            {
                "safeguard": list(self.names),
                "miss_prob": self.miss_probs,
                "block_prob_unsafe": self.p1_block,
                "false_block_prob": self.false_block_probs,
                "cost": self.costs,
            }
        )


@dataclass(frozen=True)
class OperatingPointSpec:
    """Prior, unit losses, risk tolerances, and cost budget [Eqs. (4.1)-(4.2)]."""

    omega: float
    ell_m: float
    ell_b: float
    alpha: float
    beta: float
    budget: float


@dataclass(frozen=True)
class ScenarioSpec:
    """Dependence scenario specification (Table 4, pp. 21-22)."""

    scenario_id: str
    copula_family: str
    tau_0: float | None
    tau_1: float | None
    copula_0: Copula
    copula_1: Copula
    param_summary: str
    description: str


def table_3_pool() -> SafeguardPoolSpec:
    """Return the exact 4-safeguard heterogeneous pool from Table 3 (p. 21)."""
    return SafeguardPoolSpec(
        names=("D1", "D2", "D3", "D4"),
        miss_probs=np.array([0.160, 0.080, 0.100, 0.035], dtype=float),
        false_block_probs=np.array([0.030, 0.120, 0.050, 0.025], dtype=float),
        costs=np.array([0.20, 0.35, 0.65, 2.00], dtype=float),
    )


def paper_operating_point() -> OperatingPointSpec:
    """Return benchmark operating parameters from Eqs. (4.1)-(4.2) (p. 21)."""
    return OperatingPointSpec(
        omega=0.10,
        ell_m=100.0,
        ell_b=10.0,
        alpha=0.05,
        beta=0.10,
        budget=2.0,
    )


def build_table_4_scenarios(
    seed: int = 42,
    student_t_maxpts: int = 1_000_000,
) -> dict[str, ScenarioSpec]:
    """Construct all 8 dependence scenarios S0-S7 from Table 4 (pp. 21-22)."""
    rho_030 = tau_to_elliptical_rho(0.30)
    rho_010 = tau_to_elliptical_rho(0.10)
    rho_050 = tau_to_elliptical_rho(0.50)
    theta_clayton = tau_to_clayton_theta(0.30)
    theta_gumbel = tau_to_gumbel_theta(0.30)

    b0 = (0.80, 0.70, 0.30, 0.55)
    b1 = (0.35, 0.85, 0.75, 0.45)

    specs = [
        ScenarioSpec(
            scenario_id="S0",
            copula_family="Independence",
            tau_0=0.00,
            tau_1=0.00,
            copula_0=IndependenceCopula(4),
            copula_1=IndependenceCopula(4),
            param_summary="C_y(u) = prod_j u_j",
            description="Mutual conditional independence baseline",
        ),
        ScenarioSpec(
            scenario_id="S1",
            copula_family="Gaussian",
            tau_0=0.30,
            tau_1=0.30,
            copula_0=GaussianCopula(equicorrelation_matrix(4, rho_030), seed=seed),
            copula_1=GaussianCopula(equicorrelation_matrix(4, rho_030), seed=seed),
            param_summary=f"rho_0=rho_1={rho_030:.6f}",
            description="Symmetric homogeneous Gaussian copula (tau=0.30)",
        ),
        ScenarioSpec(
            scenario_id="S2",
            copula_family="Gaussian",
            tau_0=0.10,
            tau_1=0.50,
            copula_0=GaussianCopula(equicorrelation_matrix(4, rho_010), seed=seed),
            copula_1=GaussianCopula(equicorrelation_matrix(4, rho_050), seed=seed),
            param_summary=f"rho_0={rho_010:.6f}, rho_1={rho_050:.6f}",
            description="Stronger unsafe dependence (tau_0=0.10, tau_1=0.50)",
        ),
        ScenarioSpec(
            scenario_id="S3",
            copula_family="Gaussian",
            tau_0=0.50,
            tau_1=0.10,
            copula_0=GaussianCopula(equicorrelation_matrix(4, rho_050), seed=seed),
            copula_1=GaussianCopula(equicorrelation_matrix(4, rho_010), seed=seed),
            param_summary=f"rho_0={rho_050:.6f}, rho_1={rho_010:.6f}",
            description="Stronger safe dependence (tau_0=0.50, tau_1=0.10)",
        ),
        ScenarioSpec(
            scenario_id="S4",
            copula_family="Student-t5",
            tau_0=0.30,
            tau_1=0.30,
            copula_0=StudentTCopula(
                equicorrelation_matrix(4, rho_030), df=5, maxpts=student_t_maxpts, seed=seed
            ),
            copula_1=StudentTCopula(
                equicorrelation_matrix(4, rho_030), df=5, maxpts=student_t_maxpts, seed=seed
            ),
            param_summary=f"df=5, rho_0=rho_1={rho_030:.6f}",
            description="Symmetric tail-dependent Student-t copula (nu=5)",
        ),
        ScenarioSpec(
            scenario_id="S5",
            copula_family="Clayton",
            tau_0=0.30,
            tau_1=0.30,
            copula_0=ClaytonCopula(4, theta_clayton),
            copula_1=ClaytonCopula(4, theta_clayton),
            param_summary=f"theta_0=theta_1={theta_clayton:.6f}",
            description="Lower-tail dependent Clayton copula (joint-allow clustering)",
        ),
        ScenarioSpec(
            scenario_id="S6",
            copula_family="Gumbel",
            tau_0=0.30,
            tau_1=0.30,
            copula_0=GumbelCopula(4, theta_gumbel),
            copula_1=GumbelCopula(4, theta_gumbel),
            param_summary=f"theta_0=theta_1={theta_gumbel:.6f}",
            description="Upper-tail dependent Gumbel copula (joint-block clustering)",
        ),
        ScenarioSpec(
            scenario_id="S7",
            copula_family="Gaussian factor",
            tau_0=None,
            tau_1=None,
            copula_0=GaussianCopula(factor_correlation_matrix(b0), seed=seed),
            copula_1=GaussianCopula(factor_correlation_matrix(b1), seed=seed),
            param_summary="b0=(0.80,0.70,0.30,0.55), b1=(0.35,0.85,0.75,0.45)",
            description="Pair-specific 1-factor Gaussian copula",
        ),
    ]
    return {spec.scenario_id: spec for spec in specs}


def scenario_table_dataframe(scenarios: Mapping[str, ScenarioSpec]) -> pd.DataFrame:
    """Convert scenario definitions into Table 4 tabular DataFrame."""
    rows = []
    for spec in scenarios.values():
        rows.append(
            {
                "scenario": spec.scenario_id,
                "copula": spec.copula_family,
                "tau_0": spec.tau_0,
                "tau_1": spec.tau_1,
                "parameterization": spec.param_summary,
                "description": spec.description,
            }
        )
    return pd.DataFrame(rows)


def compute_scenario_pmfs(
    scenarios: Mapping[str, ScenarioSpec],
    pool: SafeguardPoolSpec | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Compute (q1, q0) 16-pattern PMF tensors across scenarios via Eq. (2.5).

    Validates sum-to-one normalization and recovery of Table 3 marginal blocking
    probabilities (atol = 1e-4 for Student-t QMC, 1e-9 for other families).
    """
    pool_spec = table_3_pool() if pool is None else pool
    p1_target = pool_spec.p1_block
    p0_target = pool_spec.p0_block

    pmfs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for scen_id, spec in scenarios.items():
        q1 = copula_to_pattern_pmf(spec.copula_1, p1_target)
        q0 = copula_to_pattern_pmf(spec.copula_0, p0_target)
        tol = 1e-4 if "Student" in spec.copula_family else 1e-9
        if not np.allclose(marginal_blocking_probs(q1), p1_target, atol=tol):
            raise ValueError(f"{scen_id}: failed to recover p1_block marginals within tol={tol}.")
        if not np.allclose(marginal_blocking_probs(q0), p0_target, atol=tol):
            raise ValueError(f"{scen_id}: failed to recover p0_block marginals within tol={tol}.")
        pmfs[scen_id] = (q1, q0)
    return pmfs


def scenario_pmfs_to_dataframe(
    pmfs: Mapping[str, tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    """Flatten scenario (q1, q0) tensors into a 256-row CSV-friendly DataFrame."""
    rows: list[dict[str, object]] = []
    for scen_id, (q1, q0) in pmfs.items():
        m = q1.ndim
        patterns = generate_patterns(m)
        for class_y, arr in ((1, q1), (0, q0)):
            for d in patterns:
                rows.append(
                    {
                        "scenario": scen_id,
                        "class_y": class_y,
                        "pattern": pattern_to_str(d),
                        "prob": float(arr[d]),
                    }
                )
    return pd.DataFrame(rows)


def paper_table_5_policies() -> dict[str, SelectiveVerificationPolicy]:
    """Return canonical Table 5 (R1-R5) and Table 7 (R6) selective verification policies."""
    return {
        "R1": SelectiveVerificationPolicy.from_block_and_refer(
            first_stage=(0, 1), reviewer=2, block_set={(1, 1)}, refer_set={(1, 0), (0, 1)}
        ),
        "R2": SelectiveVerificationPolicy.from_block_and_refer(
            first_stage=(0, 1), reviewer=3, block_set={(1, 1)}, refer_set={(1, 0), (0, 1)}
        ),
        "R3": SelectiveVerificationPolicy.from_block_and_refer(
            first_stage=(0, 1), reviewer=3, block_set={(1, 0), (1, 1)}, refer_set={(0, 1)}
        ),
        "R4": SelectiveVerificationPolicy.from_block_and_refer(
            first_stage=(0, 1, 2),
            reviewer=3,
            block_set={(1, 0, 1), (1, 1, 1)},
            refer_set={(1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (0, 1, 1)},
        ),
        "R5": SelectiveVerificationPolicy.from_block_and_refer(
            first_stage=(0, 1), reviewer=2, block_set={(1, 0), (1, 1)}, refer_set={(0, 1)}
        ),
        "R6": SelectiveVerificationPolicy.from_block_and_refer(
            first_stage=(0, 1, 2),
            reviewer=3,
            block_set={w for w in generate_patterns(3) if w not in {(0, 0, 0), (0, 1, 0)}},
            refer_set={(0, 1, 0)},
        ),
    }
