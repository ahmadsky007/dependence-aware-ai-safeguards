"""Reconstruct Table 3, Eqs. (4.1)-(4.2), Table 4 scenarios S0-S7, and pattern PMFs."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.patterns import marginal_blocking_probs
from src.simulation import (
    build_table_4_scenarios,
    compute_scenario_pmfs,
    paper_operating_point,
    scenario_pmfs_to_dataframe,
    scenario_table_dataframe,
    table_3_pool,
)


def main() -> None:
    pool = table_3_pool()
    op = paper_operating_point()
    scenarios = build_table_4_scenarios()
    pmfs = compute_scenario_pmfs(scenarios, pool)

    pool_df = pool.to_dataframe()
    scen_df = scenario_table_dataframe(scenarios)
    pmf_df = scenario_pmfs_to_dataframe(pmfs)

    diag_rows = []
    for scen_id, (q1, q0) in pmfs.items():
        m1_err = float(np.max(np.abs(marginal_blocking_probs(q1) - pool.p1_block)))
        m0_err = float(np.max(np.abs(marginal_blocking_probs(q0) - pool.p0_block)))
        diag_rows.append(
            {
                "scenario": scen_id,
                "sum_q1": float(np.sum(q1)),
                "sum_q0": float(np.sum(q0)),
                "max_p1_marginal_err": m1_err,
                "max_p0_marginal_err": m0_err,
            }
        )
    diag_df = pd.DataFrame(diag_rows)

    out_dir = PROJECT_ROOT / "results" / "simulations"
    out_dir.mkdir(parents=True, exist_ok=True)
    pool_df.to_csv(out_dir / "table_3_pool.csv", index=False)
    scen_df.to_csv(out_dir / "table_4_scenarios.csv", index=False)
    pmf_df.to_csv(out_dir / "scenario_pattern_pmfs.csv", index=False)

    print("=== Operating Point (Eqs. 4.1-4.2) ===")
    print(op)
    print("\n=== Table 3: Heterogeneous Safeguard Pool ===")
    print(pool_df.to_string(index=False))
    print("\n=== Table 4: Dependence Scenarios S0-S7 ===")
    print(scen_df.to_string(index=False))
    print("\n=== Eq. (2.5) 16-Pattern PMF Normalization & Marginal Recovery ===")
    print(diag_df.to_string(index=False))
    print(f"\nExported CSV artifacts to: {out_dir}")


if __name__ == "__main__":
    main()
