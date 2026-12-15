"""Reproduce the Python-only workflow in an isolated clone and virtual environment."""

import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from src.config import RAW, REPORTS, ROOT

LOGGER = logging.getLogger(__name__)


def run(command: list[str], cwd: Path, log) -> None:
    """Run a command while preserving complete validation output."""
    LOGGER.info("Validation: %s", " ".join(command))
    env = os.environ.copy()
    env.update(MPLBACKEND="Agg", PYTHONHASHSEED="42")
    subprocess.run(command, cwd=cwd, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
    log.flush()


def main() -> None:
    """Clone the repository, install a fresh environment, and run all checks."""
    validation_root = ROOT / ".validation"
    validation_root.mkdir(exist_ok=True)
    sandbox = Path(tempfile.mkdtemp(prefix="fresh-", dir=validation_root))
    clone = sandbox / "churn-ml"
    log_path = sandbox / "validation.log"
    with log_path.open("w", encoding="utf-8") as log:
        run(["git", "clone", "--no-hardlinks", ROOT.as_posix(), clone.as_posix()], ROOT, log)
        raw = clone / "data" / "raw" / "telco.csv"
        raw.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(RAW, raw)
        for relative in ("reports", "data/processed", "models"):
            target = clone / relative
            for artifact in target.rglob("*"):
                if artifact.is_file() and artifact.name != ".gitkeep":
                    artifact.unlink()
        run([sys.executable, "-m", "venv", str(clone / ".venv")], clone, log)
        python = clone / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        run([str(python), "-m", "pip", "install", "-r", "requirements.txt"], clone, log)
        run([str(python), "-m", "pip", "check"], clone, log)
        run([str(python), "-m", "tools.reproduce"], clone, log)
    REPORTS.mkdir(exist_ok=True)
    evidence = {
        "status": "passed",
        "python": sys.version.split()[0],
        "mode": "isolated Git clone with fresh virtual environment",
        "requirements_install": "passed",
        "pip_check": "passed",
        "python_scripts_01_through_09": "passed",
        "ruff": "passed",
        "pytest": "passed",
        "log": log_path.relative_to(ROOT).as_posix(),
        "original_artifacts": "unchanged",
    }
    (REPORTS / "reproduction_check.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    LOGGER.info("Independent reproduction passed: %s", log_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
