"""Compile master numerical comparison across Examples 3.1, 3.2, and 3.3."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.example_3_1 import run_example_3_1
from experiments.example_3_2 import run_example_3_2
from experiments.example_3_3 import run_example_3_3


def compile_example_comparisons() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Examples 3.1, 3.2, and 3.3 live and return (combined_df, summary_df)."""
    df_1: pd.DataFrame = run_example_3_1()["df"]  # type: ignore[assignment]
    df_2: pd.DataFrame = run_example_3_2()["df"]  # type: ignore[assignment]
    df_3: pd.DataFrame = run_example_3_3()["df"]  # type: ignore[assignment]

    combined = pd.concat([df_1, df_2, df_3], ignore_index=True)
    summary = (
        combined.groupby("example", sort=False)
        .agg(
            checks=("passed", "size"),
            passed=("passed", "sum"),
            max_abs_error=("abs_error", "max"),
            tolerance=("tolerance", "max"),
        )
        .reset_index()
    )
    return combined, summary


def main() -> None:
    combined, summary = compile_example_comparisons()
    out_path = PROJECT_ROOT / "results" / "reproduction" / "example_comparison.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_path, index=False)

    print("=== Master Comparison Summary (Examples 3.1, 3.2, 3.3) ===")
    print(summary.to_string(index=False))
    print(
        f"\nTotal checks: {len(combined)}, Passed: {int(combined['passed'].sum())}, "
        f"Overall max_abs_error: {float(combined['abs_error'].max()):.3e}"
    )
    print(f"Saved combined comparison CSV to: {out_path}")

    if not bool(combined["passed"].all()):
        raise AssertionError("One or more checks in example_comparison.csv failed.")


if __name__ == "__main__":
    main()
