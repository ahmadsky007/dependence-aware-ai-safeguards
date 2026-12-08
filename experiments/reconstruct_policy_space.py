"""Reconstruct and verify the full 27,388-policy search space (Section 4.1, p. 22)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.policies import (
    LayeredPolicy,
    SelectiveVerificationPolicy,
    count_policy_space,
    enumerate_full_policy_space,
    policy_space_breakdown,
)
from src.simulation import paper_table_5_policies


def main() -> None:
    m = 4
    counts = count_policy_space(m)
    assert counts == {
        "layered": 64,
        "selective_pairs": 28,
        "selective_rules": 27324,
        "total": 27388,
    }

    t0 = time.perf_counter()
    full_policies = list(enumerate_full_policy_space(m))
    unique_policies = set(full_policies)
    elapsed = time.perf_counter() - t0

    layered = [p for p in full_policies if isinstance(p, LayeredPolicy)]
    selective = [p for p in full_policies if isinstance(p, SelectiveVerificationPolicy)]
    cascades = [p for p in selective if p.is_flag_to_review()]

    assert len(layered) == 64
    assert len(selective) == 27324
    assert len(full_policies) == 27388
    assert len(unique_policies) == 27388
    assert len(cascades) == 28

    # Verify reference policies R1-R6 and paper baselines belong to the full space
    ref_policies: list[LayeredPolicy | SelectiveVerificationPolicy] = list(
        paper_table_5_policies().values()
    ) + [
        LayeredPolicy((0, 2)),
        LayeredPolicy((3,)),
        LayeredPolicy((0, 3)),
        SelectiveVerificationPolicy.flag_to_review((0, 1), 3),
    ]
    for ref in ref_policies:
        assert ref in unique_policies, f"Missing reference policy {ref.label()} from full space."

    breakdown_df = pd.DataFrame(policy_space_breakdown(m))
    out_path = PROJECT_ROOT / "results" / "simulations" / "policy_space_breakdown.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    breakdown_df.to_csv(out_path, index=False)

    print("=== Policy Space Reconstruction (m = 4, Section 4.1) ===")
    print(breakdown_df.to_string(index=False))
    print(
        f"\nMaterialized {len(full_policies):,} policies "
        f"({len(layered)} layered + {len(selective):,} selective, "
        f"{len(cascades)} cascades, {len(unique_policies):,} unique) in {elapsed:.3f}s."
    )
    print(f"Verified all {len(ref_policies)} reference policies (R1-R6, baselines) present.")
    print(f"Saved breakdown CSV to: {out_path}")


if __name__ == "__main__":
    main()
