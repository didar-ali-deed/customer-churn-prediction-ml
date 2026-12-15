"""Check that all project workflow stages have Python entry points."""

import ast
from pathlib import Path

from src.config import ROOT

EXPECTED_RUNNERS = (
    "01_audit.py",
    "02_clean.py",
    "03_eda.py",
    "04_features.py",
    "05_baseline.py",
    "06_train.py",
    "07_evaluate.py",
    "08_explain.py",
    "09_summary.py",
)


def test_all_workflow_stages_have_executable_python_runners() -> None:
    """Require nine syntactically valid Python entry points with main functions."""
    scripts = ROOT / "scripts"
    for filename in EXPECTED_RUNNERS:
        path = scripts / filename
        assert path.is_file(), filename
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        functions = {node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
        assert "main" in functions, filename


def test_notebook_files_are_not_part_of_the_python_first_project() -> None:
    """Guard against accidentally reintroducing Jupyter notebooks."""
    assert not list(ROOT.rglob("*.ipynb"))
    assert not list((ROOT / "notebooks").glob("*")) if (ROOT / "notebooks").exists() else True
