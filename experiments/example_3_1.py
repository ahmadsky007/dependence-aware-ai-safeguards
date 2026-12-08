"""Reproduce Example 3.1 (p. 13) of Li, Xu, & Zhao (arXiv:2611.00386v1).

Verifies Theorem 3.2 and Corollary 3.3 on the 3-safeguard distribution transfer
(D_1, D_2 first stage; H = D_3 reviewer) with baseline uniform PMF P^(1) = 1/8
and supermodular mass transfer P^(2) (eps = 0.025 preserving all marginals at 0.5):
  - Case 1 (Supermodular policy Q = {(1, 1)}): both G_pi and r_pi are supermodular;
    BLOCK increases 0.125 -> 0.150, referral increases 0.250 -> 0.275,
    M decreases 0.875 -> 0.850, B increases 0.125 -> 0.150, Delta K = +0.025 c_h.
  - Case 2 (Flag-to-review cascade C(1, 2; 3)): r_pi is submodular (referral drops
    0.750 -> 0.725, Delta K = -0.025 c_h), whereas G_pi is neither supermodular nor
    submodular (Delta_12 G(h=1) = -1, Delta_1H G(d_2=0) = +1).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics import false_block_probability_from_decisions, miss_probability_from_decisions
from src.patterns import marginal_blocking_probs, validate_pattern_pmf
from src.policies import SelectiveVerificationPolicy, check_supermodularity


def build_example_3_1_distributions(eps: float = 0.025) -> tuple[np.ndarray, np.ndarray]:
    """Build P^(1) (uniform 1/8) and P^(2) (+eps on (0,0,1),(1,1,1); -eps on (1,0,1),(0,1,1))."""
    p1 = np.full((2, 2, 2), 0.125, dtype=float)
    p2 = p1.copy()
    p2[(0, 0, 1)] += eps
    p2[(1, 1, 1)] += eps
    p2[(1, 0, 1)] -= eps
    p2[(0, 1, 1)] -= eps

    validate_pattern_pmf(p1)
    validate_pattern_pmf(p2)
    if not (
        np.allclose(marginal_blocking_probs(p1), 0.5, atol=1e-12)
        and np.allclose(marginal_blocking_probs(p2), 0.5, atol=1e-12)
    ):
        raise ValueError("Example 3.1 mass transfer failed to preserve marginal probabilities at 0.5.")
    return p1, p2


def _referral_prob(pmf: np.ndarray, refer_set: frozenset[tuple[int, ...]]) -> float:
    """Compute P(W in Q) for first stage F = (0, 1) on 3D PMF (D_0, D_1, H)."""
    s_prob = pmf.sum(axis=2)
    return float(sum(s_prob[w] for w in refer_set))


def run_example_3_1(
    eps: float = 0.025,
    c_h: float = 1.0,
    omega_grid: tuple[float, ...] = (0.0, 0.1, 0.5, 1.0),
) -> dict[str, object]:
    """Run Example 3.1 checks and return structured summary plus comparison DataFrame."""
    p1, p2 = build_example_3_1_distributions(eps=eps)
    costs = np.array([0.0, 0.0, float(c_h)], dtype=float)
    ell_m = 1.0
    ell_b = 1.0

    # Case 1: Supermodular policy G_pi(d1, d2, h) = d1 * d2 * h
    pol_sup = SelectiveVerificationPolicy.from_block_and_refer(
        first_stage=(0, 1), reviewer=2, block_set=set(), refer_set={(1, 1)}
    )
    g_sup, _ = pol_sup.decision_and_invocation_tensors(3)
    r_sup = pol_sup.referral_tensor()
    assert check_supermodularity(g_sup) == "supermodular"
    assert check_supermodularity(r_sup) == "supermodular"

    block_sup_1 = false_block_probability_from_decisions(p1, g_sup)
    block_sup_2 = false_block_probability_from_decisions(p2, g_sup)
    ref_sup_1 = _referral_prob(p1, pol_sup.refer_set)
    ref_sup_2 = _referral_prob(p2, pol_sup.refer_set)
    m_sup_1 = miss_probability_from_decisions(p1, g_sup)
    m_sup_2 = miss_probability_from_decisions(p2, g_sup)

    delta_k_sup_over_ch: dict[float, float] = {}
    for w in omega_grid:
        met_1 = pol_sup.evaluate_metrics(p1, p1, costs, w, ell_m, ell_b)
        met_2 = pol_sup.evaluate_metrics(p2, p2, costs, w, ell_m, ell_b)
        delta_k_sup_over_ch[w] = (met_2.K - met_1.K) / float(c_h)

    # Case 2: Flag-to-review cascade C(1, 2; 3): G_F(d1, d2, h) = (d1 v d2) * h
    pol_f2r = SelectiveVerificationPolicy.flag_to_review(first_stage=(0, 1), reviewer=2)
    g_f2r, _ = pol_f2r.decision_and_invocation_tensors(3)
    r_f2r = pol_f2r.referral_tensor()
    assert check_supermodularity(r_f2r) == "submodular"
    assert check_supermodularity(g_f2r) == "neither"

    delta_12_h1 = float(g_f2r[0, 0, 1] + g_f2r[1, 1, 1] - g_f2r[1, 0, 1] - g_f2r[0, 1, 1])
    delta_1h_d20 = float(g_f2r[0, 0, 0] + g_f2r[1, 0, 1] - g_f2r[1, 0, 0] - g_f2r[0, 0, 1])

    ref_f2r_1 = _referral_prob(p1, pol_f2r.refer_set)
    ref_f2r_2 = _referral_prob(p2, pol_f2r.refer_set)
    m_f2r_1 = miss_probability_from_decisions(p1, g_f2r)
    m_f2r_2 = miss_probability_from_decisions(p2, g_f2r)
    b_f2r_1 = false_block_probability_from_decisions(p1, g_f2r)
    b_f2r_2 = false_block_probability_from_decisions(p2, g_f2r)

    delta_k_f2r_over_ch: dict[float, float] = {}
    for w in omega_grid:
        met_1 = pol_f2r.evaluate_metrics(p1, p1, costs, w, ell_m, ell_b)
        met_2 = pol_f2r.evaluate_metrics(p2, p2, costs, w, ell_m, ell_b)
        delta_k_f2r_over_ch[w] = (met_2.K - met_1.K) / float(c_h)

    tol = 1e-12
    comparisons = [
        ("Example 3.1", "Case 1 (Supermodular)", "BLOCK prob P^(1)", 0.125, block_sup_1),
        ("Example 3.1", "Case 1 (Supermodular)", "BLOCK prob P^(2)", 0.150, block_sup_2),
        ("Example 3.1", "Case 1 (Supermodular)", "Referral prob P^(1)", 0.250, ref_sup_1),
        ("Example 3.1", "Case 1 (Supermodular)", "Referral prob P^(2)", 0.275, ref_sup_2),
        ("Example 3.1", "Case 1 (Supermodular)", "M^(1)", 0.875, m_sup_1),
        ("Example 3.1", "Case 1 (Supermodular)", "M^(2)", 0.850, m_sup_2),
        ("Example 3.1", "Case 1 (Supermodular)", "B^(1)", 0.125, block_sup_1),
        ("Example 3.1", "Case 1 (Supermodular)", "B^(2)", 0.150, block_sup_2),
        ("Example 3.1", "Case 1 (Supermodular)", "Delta_K / c_h (omega=0.5)", 0.025, delta_k_sup_over_ch[0.5]),
        ("Example 3.1", "Case 2 (Flag-to-review)", "Referral prob P^(1)", 0.750, ref_f2r_1),
        ("Example 3.1", "Case 2 (Flag-to-review)", "Referral prob P^(2)", 0.725, ref_f2r_2),
        ("Example 3.1", "Case 2 (Flag-to-review)", "Delta_K / c_h (omega=0.5)", -0.025, delta_k_f2r_over_ch[0.5]),
        ("Example 3.1", "Case 2 (Flag-to-review)", "Delta_12 G(h=1)", -1.0, delta_12_h1),
        ("Example 3.1", "Case 2 (Flag-to-review)", "Delta_1H G(d2=0)", 1.0, delta_1h_d20),
        ("Example 3.1", "Case 2 (Flag-to-review)", "M^(1)", 0.625, m_f2r_1),
        ("Example 3.1", "Case 2 (Flag-to-review)", "M^(2)", 0.650, m_f2r_2),
        ("Example 3.1", "Case 2 (Flag-to-review)", "B^(1)", 0.375, b_f2r_1),
        ("Example 3.1", "Case 2 (Flag-to-review)", "B^(2)", 0.350, b_f2r_2),
    ]
    rows = []
    for example_name, case_name, metric_name, paper_val, repro_val in comparisons:
        abs_err = abs(float(repro_val) - float(paper_val))
        rows.append(
            {
                "example": example_name,
                "case": case_name,
                "metric": metric_name,
                "paper_value": float(paper_val),
                "reproduced_value": float(repro_val),
                "abs_error": abs_err,
                "tolerance": tol,
                "passed": bool(abs_err <= tol),
            }
        )
    df = pd.DataFrame(rows)

    return {
        "df": df,
        "delta_k_sup_over_ch": delta_k_sup_over_ch,
        "delta_k_f2r_over_ch": delta_k_f2r_over_ch,
        "classifications": {
            "case1_decision": check_supermodularity(g_sup),
            "case1_referral": check_supermodularity(r_sup),
            "case2_decision": check_supermodularity(g_f2r),
            "case2_referral": check_supermodularity(r_f2r),
        },
    }


def main() -> None:
    out = run_example_3_1()
    df: pd.DataFrame = out["df"]  # type: ignore[assignment]
    out_path = PROJECT_ROOT / "results" / "reproduction" / "example_3_1.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print("=== Example 3.1 Reproduction (p. 13) ===")
    print("Structural classifications:", out["classifications"])
    print("Case 1 Delta_K / c_h across omega:", out["delta_k_sup_over_ch"])
    print("Case 2 Delta_K / c_h across omega:", out["delta_k_f2r_over_ch"])
    print()
    print(df.to_string(index=False))
    print(f"\nSaved comparison CSV to: {out_path}")

    if not bool(df["passed"].all()):
        raise AssertionError("One or more Example 3.1 assertions exceeded tolerance.")


if __name__ == "__main__":
    main()
