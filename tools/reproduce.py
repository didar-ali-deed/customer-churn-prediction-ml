"""Run the complete Python workflow, lint checks, and automated tests."""

import logging
import subprocess
import sys

from src.config import ROOT

LOGGER = logging.getLogger(__name__)
RUNNERS = [
    "01_audit.py",
    "02_clean.py",
    "03_eda.py",
    "04_features.py",
    "05_baseline.py",
    "06_train.py",
    "07_evaluate.py",
    "08_explain.py",
    "09_summary.py",
]


def run(command: list[str]) -> None:
    """Execute a command from the repository root and fail on errors."""
    LOGGER.info("Running: %s", " ".join(command))
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    """Run every analysis stage, then enforce lint and test checks."""
    for runner in RUNNERS:
        run([sys.executable, str(ROOT / "scripts" / runner)])
    run([sys.executable, "-m", "ruff", "check", "."])
    run([sys.executable, "-m", "pytest", "-q"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
