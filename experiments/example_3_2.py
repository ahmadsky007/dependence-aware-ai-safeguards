"""Reproduce Example 3.2 (p. 14) of Li, Xu, & Zhao (arXiv:2611.00386v1).

Demonstrates Corollary 3.3 under the flag-to-review cascade C(1, 2; 3) with
G(d1, d2, h) = h * (d1 v d2): two distinct supermodular mass transfers
(eps = 0.025 preserving all univariate marginals at 0.5) shift M and B in
strictly opposite directions while never increasing referrals or screening cost:
  - Uniform baseline:  P(W in Q) = 0.750, M = 0.625, B = 0.375, Delta_K = 0
  - D1-D2 transfer:    P(W in Q) = 0.725, M = 0.650, B = 0.350, Delta_K = -0.025 c_h
  - D1-H transfer:     P(W in Q) = 0.750, M = 0.600, B = 0.400, Delta_K = 0
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.patterns import marginal_blocking_probs, validate_pattern_pmf
from src.policies import SelectiveVerificationPolicy


def build_example_3_2_distributions(eps: float = 0.025) -> dict[str, np.ndarray]:
    """Construct Uniform baseline, D1-D2 transfer, and D1-H transfer PMFs on {0, 1}^3."""
    base = np.full((2, 2, 2), 0.125, dtype=float)

    d1_d2 = base.copy()
    d1_d2[(0, 0, 1)] += eps
    d1_d2[(1, 1, 1)] += eps
    d1_d2[(1, 0, 1)] -= eps
    d1_d2[(0, 1, 1)] -= eps

    d1_h = base.copy()
    d1_h[(0, 0, 0)] += eps
    d1_h[(1, 0, 1)] += eps
    d1_h[(1, 0, 0)] -= eps
    d1_h[(0, 0, 1)] -= eps

    dists = {
        "Uniform baseline": base,
        "D1-D2 transfer": d1_d2,
        "D1-H transfer": d1_h,
    }
    for name, pmf in dists.items():
        validate_pattern_pmf(pmf)
        if not np.allclose(marginal_blocking_probs(pmf), 0.5, atol=1e-12):
            raise ValueError(f"{name!r} failed to preserve marginal probabilities at 0.5.")
    return dists


def run_example_3_2(
    eps: float = 0.025,
    c_h: float = 1.0,
    omega_grid: tuple[float, ...] = (0.0, 0.1, 0.5, 1.0),
) -> dict[str, object]:
    """Run Example 3.2 evaluation across all three distributions and compare with p. 14."""
    dists = build_example_3_2_distributions(eps=eps)
    policy = SelectiveVerificationPolicy.flag_to_review(first_stage=(0, 1), reviewer=2)
    costs = np.array([0.0, 0.0, float(c_h)], dtype=float)
    ell_m = 1.0
    ell_b = 1.0

    # Evaluate each distribution under the symmetric prior class model P_0 = P_1
    summary: dict[str, dict[str, float]] = {}
    delta_k_by_omega: dict[str, dict[float, float]] = {name: {} for name in dists}

    base_pmf = dists["Uniform baseline"]
    base_metrics_by_w = {
        w: policy.evaluate_metrics(base_pmf, base_pmf, costs, w, ell_m, ell_b) for w in omega_grid
    }

    for name, pmf in dists.items():
        s_first = pmf.sum(axis=2)
        ref_prob = float(sum(s_first[w] for w in policy.refer_set))
        m_mid = policy.evaluate_metrics(pmf, pmf, costs, 0.5, ell_m, ell_b)
        for w in omega_grid:
            m_w = policy.evaluate_metrics(pmf, pmf, costs, w, ell_m, ell_b)
            delta_k_by_omega[name][w] = (m_w.K - base_metrics_by_w[w].K) / float(c_h)

        summary[name] = {
            "referral_prob": ref_prob,
            "M": m_mid.M,
            "B": m_mid.B,
            "delta_k_over_ch": delta_k_by_omega[name][0.5],
        }

    # Verify Corollary 3.3 opposite-direction comparative statics
    assert summary["D1-D2 transfer"]["M"] > summary["Uniform baseline"]["M"] > summary["D1-H transfer"]["M"]
    assert summary["D1-D2 transfer"]["B"] < summary["Uniform baseline"]["B"] < summary["D1-H transfer"]["B"]
    assert summary["D1-D2 transfer"]["referral_prob"] <= summary["Uniform baseline"]["referral_prob"]
    assert summary["D1-H transfer"]["referral_prob"] <= summary["Uniform baseline"]["referral_prob"] + 1e-12

    paper_table = {
        "Uniform baseline": {"referral_prob": 0.750, "M": 0.625, "B": 0.375, "delta_k_over_ch": 0.0},
        "D1-D2 transfer": {"referral_prob": 0.725, "M": 0.650, "B": 0.350, "delta_k_over_ch": -0.025},
        "D1-H transfer": {"referral_prob": 0.750, "M": 0.600, "B": 0.400, "delta_k_over_ch": 0.0},
    }
    metric_labels = [
        ("referral_prob", "Referral prob"),
        ("M", "M"),
        ("B", "B"),
        ("delta_k_over_ch", "Delta_K / c_h"),
    ]

    tol = 1e-12
    rows = []
    for dist_name, expected_dict in paper_table.items():
        for key, label in metric_labels:
            paper_val = float(expected_dict[key])
            repro_val = float(summary[dist_name][key])
            abs_err = abs(repro_val - paper_val)
            rows.append(
                {
                    "example": "Example 3.2",
                    "case": dist_name,
                    "metric": label,
                    "paper_value": paper_val,
                    "reproduced_value": repro_val,
                    "abs_error": abs_err,
                    "tolerance": tol,
                    "passed": bool(abs_err <= tol),
                }
            )
    df = pd.DataFrame(rows)

    summary_df = pd.DataFrame.from_dict(summary, orient="index").reset_index(names="distribution")
    return {"df": df, "summary_df": summary_df, "delta_k_by_omega": delta_k_by_omega}


def main() -> None:
    out = run_example_3_2()
    df: pd.DataFrame = out["df"]  # type: ignore[assignment]
    summary_df: pd.DataFrame = out["summary_df"]  # type: ignore[assignment]
    out_path = PROJECT_ROOT / "results" / "reproduction" / "example_3_2.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print("=== Example 3.2 Reproduction (p. 14) ===")
    print(summary_df.to_string(index=False))
    print("\nDelta_K / c_h across omega:", out["delta_k_by_omega"])
    print("\n=== Paper Comparison Table ===")
    print(df.to_string(index=False))
    print(f"\nSaved comparison CSV to: {out_path}")

    if not bool(df["passed"].all()):
        raise AssertionError("One or more Example 3.2 assertions exceeded tolerance.")


if __name__ == "__main__":
    main()
