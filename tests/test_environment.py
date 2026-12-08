"""Environment and repository structure smoke tests."""

from pathlib import Path
import sys


def test_python_version() -> None:
    """Verify Python 3.12+ is active."""
    assert sys.version_info >= (3, 12)


def test_core_dependencies_importable() -> None:
    """Verify core numerical, optimization, plotting, and package imports."""
    import matplotlib  # noqa: F401
    import numpy  # noqa: F401
    import pandas  # noqa: F401
    import scipy  # noqa: F401
    from scipy.optimize import milp  # noqa: F401
    import src  # noqa: F401

    assert src.__version__ == "0.1.0"


def test_project_structure_present() -> None:
    """Verify core repository directories and packaging files exist."""
    root = Path(__file__).resolve().parents[1]
    for rel in ("src", "tests", "experiments", "README.md", "pyproject.toml"):
        assert (root / rel).exists(), f"Missing repository path: {rel}"
