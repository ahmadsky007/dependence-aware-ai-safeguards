"""Reproduce Example 3.3 & Figure 1 (pp. 18-19) of Li, Xu, & Zhao (arXiv:2611.00386v1).

Verifies Theorem 3.4 likelihood-ratio optimality thresholds and unconstrained
Eq. (3.8) pattern routing across two margin-identical first-stage dependence models
(omega = 0.5, ell_M = ell_B = 1.0, c_h = 0.2, kappa_1 = 0.9, kappa_0 = 0.1):
  - lambda_A = 3/7 (~0.4286), lambda_B = 7/3 (~2.3333), reviewer cost bound = 0.4
  - Normalized losses: phi_A / s_0 = lambda / 2, phi_Q / s_0 = 0.15 * (1 + lambda),
    phi_B / s_0 = 0.5
  - Mass transfer (+-0.09) from Model 1 to Model 2 shifts pattern `01` across
    lambda_A (0.6 -> 3/11 < 3/7), flipping optimal routing from REVIEW to ALLOW.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics import likelihood_ratio_thresholds, selective_pattern_losses
from src.patterns import (
    first_stage_and_reviewer_probs,
    generate_patterns,
    marginal_blocking_probs,
    validate_pattern_pmf,
)
from src.policies import RouteAction, SelectiveVerificationPolicy, solve_unconstrained_selective_for_pair


def build_example_3_3_models(
    kappa_1: float = 0.9,
    kappa_0: float = 0.1,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build 3D PMFs (q1, q0) for Model 1 and Model 2 with identical marginals."""
    specs = {
        "Model 1": (
            {(0, 0): 0.40, (0, 1): 0.20, (1, 0): 0.20, (1, 1): 0.20},
            {(0, 0): 0.08, (0, 1): 0.12, (1, 0): 0.20, (1, 1): 0.60},
        ),
        "Model 2": (
            {(0, 0): 0.49, (0, 1): 0.11, (1, 0): 0.11, (1, 1): 0.29},
            {(0, 0): 0.17, (0, 1): 0.03, (1, 0): 0.11, (1, 1): 0.69},
        ),
    }

    models: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, (s0_map, s1_map) in specs.items():
        q0 = np.zeros((2, 2, 2), dtype=float)
        q1 = np.zeros((2, 2, 2), dtype=float)
        for w, p0 in s0_map.items():
            q0[w + (1,)] = kappa_0 * p0
            q0[w + (0,)] = (1.0 - kappa_0) * p0
        for w, p1 in s1_map.items():
            q1[w + (1,)] = kappa_1 * p1
            q1[w + (0,)] = (1.0 - kappa_1) * p1
        validate_pattern_pmf(q1)
        validate_pattern_pmf(q0)
        if not np.allclose(marginal_blocking_probs(q1), [0.80, 0.72, kappa_1], atol=1e-12):
            raise ValueError(f"{name!r} Y=1 marginals mismatch.")
        if not np.allclose(marginal_blocking_probs(q0), [0.40, 0.40, kappa_0], atol=1e-12):
            raise ValueError(f"{name!r} Y=0 marginals mismatch.")
        models[name] = (q1, q0)
    return models


def run_example_3_3() -> dict[str, object]:
    """Run Example 3.3 verification and return comparison/routing DataFrames."""
    omega = 0.5
    ell_m = 1.0
    ell_b = 1.0
    c_h = 0.2
    kappa_1 = 0.9
    kappa_0 = 0.1
    costs = [0.0, 0.0, c_h]

    models = build_example_3_3_models(kappa_1=kappa_1, kappa_0=kappa_0)
    thresholds = likelihood_ratio_thresholds(kappa_1, kappa_0, c_h, ell_m, ell_b)
    lambda_a = float(thresholds["lambda_A"])
    lambda_b = float(thresholds["lambda_B"])
    cost_bound = float(thresholds["cost_bound"])

    patterns = generate_patterns(2)
    routing_rows: list[dict[str, object]] = []
    policies: dict[str, SelectiveVerificationPolicy] = {}

    paper_lambdas = {
        "Model 1": {(0, 0): 0.08 / 0.40, (0, 1): 0.12 / 0.20, (1, 0): 0.20 / 0.20, (1, 1): 0.60 / 0.20},
        "Model 2": {(0, 0): 17.0 / 49.0, (0, 1): 3.0 / 11.0, (1, 0): 11.0 / 11.0, (1, 1): 69.0 / 29.0},
    }
    paper_actions = {
        "Model 1": {
            (0, 0): RouteAction.ACCEPT,
            (0, 1): RouteAction.REVIEW,
            (1, 0): RouteAction.REVIEW,
            (1, 1): RouteAction.REJECT,
        },
        "Model 2": {
            (0, 0): RouteAction.ACCEPT,
            (0, 1): RouteAction.ACCEPT,
            (1, 0): RouteAction.REVIEW,
            (1, 1): RouteAction.REJECT,
        },
    }

    tol = 1e-12
    comparisons: list[tuple[str, str, float, float]] = [
        ("Theorem 3.4", "lambda_A", 3.0 / 7.0, lambda_a),
        ("Theorem 3.4", "lambda_B", 7.0 / 3.0, lambda_b),
        ("Theorem 3.4", "reviewer_cost_bound", 0.4, cost_bound),
    ]

    for model_name, (q1, q0) in models.items():
        s1, t1 = first_stage_and_reviewer_probs(q1, (0, 1), 2)
        s0, t0 = first_stage_and_reviewer_probs(q0, (0, 1), 2)
        losses = selective_pattern_losses(s1, t1, s0, t0, c_h, omega, ell_m, ell_b)
        opt_res = solve_unconstrained_selective_for_pair(q1, q0, (0, 1), 2, costs, omega, ell_m, ell_b)
        assert isinstance(opt_res.policy, SelectiveVerificationPolicy)
        pol = opt_res.policy
        policies[model_name] = pol

        for w in patterns:
            w_bits = "".join(str(b) for b in w)
            lam = float(s1[w] / s0[w])
            norm_a = float(losses[w]["A"] / s0[w])
            norm_q = float(losses[w]["Q"] / s0[w])
            norm_b = float(losses[w]["B"] / s0[w])

            action_opt = pol.action_for(w)
            action_th = (
                RouteAction.ACCEPT
                if lam < lambda_a
                else (RouteAction.REVIEW if lam <= lambda_b else RouteAction.REJECT)
            )
            assert action_opt == action_th == paper_actions[model_name][w]

            comparisons.extend(
                [
                    (model_name, f"lambda({w_bits})", paper_lambdas[model_name][w], lam),
                    (model_name, f"phi_A/s0({w_bits})", 0.5 * lam, norm_a),
                    (model_name, f"phi_Q/s0({w_bits})", 0.15 * (1.0 + lam), norm_q),
                    (model_name, f"phi_B/s0({w_bits})", 0.5, norm_b),
                ]
            )

            routing_rows.append(
                {
                    "model": model_name,
                    "pattern": w_bits,
                    "s0": s0[w],
                    "s1": s1[w],
                    "lambda": lam,
                    "phi_A_norm": norm_a,
                    "phi_Q_norm": norm_q,
                    "phi_B_norm": norm_b,
                    "optimal_action": action_opt.value,
                }
            )

    # Quantify suboptimality of applying Model 1 policy on Model 2 distribution
    q1_m2, q0_m2 = models["Model 2"]
    m1_on_m2 = policies["Model 1"].evaluate_metrics(q1_m2, q0_m2, costs, omega, ell_m, ell_b)
    m2_on_m2 = policies["Model 2"].evaluate_metrics(q1_m2, q0_m2, costs, omega, ell_m, ell_b)

    df_rows = []
    for case_name, metric_name, paper_val, repro_val in comparisons:
        abs_err = abs(float(repro_val) - float(paper_val))
        df_rows.append(
            {
                "example": "Example 3.3",
                "case": case_name,
                "metric": metric_name,
                "paper_value": float(paper_val),
                "reproduced_value": float(repro_val),
                "abs_error": abs_err,
                "tolerance": tol,
                "passed": bool(abs_err <= tol),
            }
        )

    return {
        "df": pd.DataFrame(df_rows),
        "routing_df": pd.DataFrame(routing_rows),
        "thresholds": thresholds,
        "m1_on_m2": m1_on_m2,
        "m2_on_m2": m2_on_m2,
    }


def plot_figure_1(out: dict[str, object], fig_path: Path) -> None:
    """Reproduce Figure 1 (p. 19): normalized pattern losses vs. likelihood ratio lambda."""
    routing_df: pd.DataFrame = out["routing_df"]  # type: ignore[assignment]
    thresholds: dict[str, object] = out["thresholds"]  # type: ignore[assignment]
    lambda_a = float(thresholds["lambda_A"])  # type: ignore[arg-type]
    lambda_b = float(thresholds["lambda_B"])  # type: ignore[arg-type]

    lam_grid = np.linspace(0.0, 3.25, 400)
    loss_a = 0.5 * lam_grid
    loss_q = 0.15 * (1.0 + lam_grid)
    loss_b = np.full_like(lam_grid, 0.5)

    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=150)
    ax.axvspan(0.0, lambda_a, color="#dff2df", alpha=0.45, label="ALLOW region")
    ax.axvspan(lambda_a, lambda_b, color="#fff3cd", alpha=0.45, label="REVIEW region")
    ax.axvspan(lambda_b, 3.25, color="#f8d7da", alpha=0.45, label="BLOCK region")

    ax.plot(lam_grid, loss_a, lw=2.0, color="#1f77b4", label=r"$\varphi_{\mathcal{A}}/s_0 = \lambda / 2$")
    ax.plot(lam_grid, loss_q, lw=2.0, color="#d62728", label=r"$\varphi_{\mathcal{Q}}/s_0 = 0.15(1+\lambda)$")
    ax.plot(lam_grid, loss_b, lw=2.0, color="#2ca02c", label=r"$\varphi_{\mathcal{B}}/s_0 = 0.5$")

    ax.axvline(lambda_a, ls="--", lw=1.2, color="#444444")
    ax.axvline(lambda_b, ls="--", lw=1.2, color="#444444")
    ax.text(lambda_a + 0.04, 1.08, r"$\lambda_A = 3/7$", fontsize=9)
    ax.text(lambda_b + 0.04, 1.08, r"$\lambda_B = 7/3$", fontsize=9)

    for model_name, marker, color, dy in [
        ("Model 1", "o", "#111111", 0.05),
        ("Model 2", "s", "#9467bd", -0.10),
    ]:
        sub = routing_df[routing_df["model"] == model_name]
        xs = sub["lambda"].to_numpy(dtype=float)
        ys = np.minimum.reduce(
            [
                sub["phi_A_norm"].to_numpy(dtype=float),
                sub["phi_Q_norm"].to_numpy(dtype=float),
                sub["phi_B_norm"].to_numpy(dtype=float),
            ]
        )
        ax.scatter(xs, ys, marker=marker, color=color, s=45, zorder=5, label=model_name)
        for pat, x_val, y_val in zip(sub["pattern"], xs, ys):
            ax.annotate(f"{pat}", (x_val, y_val + dy), fontsize=8, ha="center", color=color)

    ax.set_xlim(0.0, 3.25)
    ax.set_ylim(0.0, 1.65)
    ax.set_xlabel(r"Likelihood ratio $\lambda(\mathbf{w}) = s_1(\mathbf{w}) / s_0(\mathbf{w})$")
    ax.set_ylabel(r"Normalized pattern loss $\varphi(\mathbf{w}) / s_0(\mathbf{w})$")
    ax.set_title("Reproduction of Figure 1 (Example 3.3): Optimal Threshold Routing")
    ax.legend(loc="upper left", ncol=2, fontsize=8, frameon=True)
    ax.grid(alpha=0.25)

    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)


def main() -> None:
    out = run_example_3_3()
    df: pd.DataFrame = out["df"]  # type: ignore[assignment]
    routing_df: pd.DataFrame = out["routing_df"]  # type: ignore[assignment]
    m1_on_m2 = out["m1_on_m2"]
    m2_on_m2 = out["m2_on_m2"]

    csv_path = PROJECT_ROOT / "results" / "reproduction" / "example_3_3.csv"
    fig_path = PROJECT_ROOT / "results" / "figures" / "figure_1_example_3_3.png"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    plot_figure_1(out, fig_path)

    print("=== Example 3.3 Reproduction (pp. 18-19) ===")
    print("Thresholds:", out["thresholds"])
    print("\n--- Pattern Likelihood Ratios & Optimal Routing ---")
    print(routing_df.to_string(index=False))
    print(f"\nModel 1 policy evaluated on Model 2: {m1_on_m2}")
    print(f"Model 2 optimal policy on Model 2:    {m2_on_m2}")
    print("\n--- Paper Comparison Checks ---")
    print(df.to_string(index=False))
    print(f"\nSaved comparison CSV to: {csv_path}")
    print(f"Saved Figure 1 plot to:  {fig_path}")

    if not bool(df["passed"].all()):
        raise AssertionError("One or more Example 3.3 assertions exceeded tolerance.")


if __name__ == "__main__":
    main()
