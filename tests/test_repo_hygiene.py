from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_no_source_import_or_path_touches_references():
    for folder in (ROOT / "src", ROOT / "app"):
        for path in folder.rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            assert "references/" not in source, path
            tree = ast.parse(source, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    modules = [node.module or ""]
                else:
                    continue
                assert not any("references" in module.split(".") for module in modules), path


def test_training_does_not_read_synthetic_ground_truth():
    source = (ROOT / "src" / "detect" / "train.py").read_text(encoding="utf-8")
    assert "ground_truth" not in source
    assert "true_model" not in source


def test_required_docs_exist_and_audit_rows_have_evidence():
    required = (
        ROOT / "README.md",
        ROOT / "docs" / "SLIDE_CLAIM_AUDIT.md",
        ROOT / "docs" / "NUMBER_AUDIT.md",
        ROOT / "docs" / "BACKTEST.md",
        ROOT / "docs" / "REAL_DATA_ADAPTER.md",
        ROOT / "docs" / "THIRD_PARTY.md",
    )
    assert all(path.is_file() for path in required)
    audit = required[1].read_text(encoding="utf-8")
    assert "## Slide claims" in audit
    assert "## Project-added items and limitations (not slide claims)" in audit
    assert audit.count("| claim | status | evidence | note |") == 2
    valid_statuses = {
        "Implemented",
        "Implemented differently",
        "Not implemented",
        "Not supported by synthetic data",
    }
    rows = [
        row
        for row in audit.splitlines()
        if row.startswith("|") and not row.startswith("| claim")
        and not row.startswith("|---")
    ]
    assert rows
    for row in rows:
        cells = [cell.strip() for cell in row.strip("|").split("|")]
        assert len(cells) >= 4
        assert cells[1] in valid_statuses
        assert cells[2] and cells[3]
        evidence_paths = re.findall(r"`([^`]+)`", cells[2])
        assert evidence_paths, cells[2]
        for evidence_path in evidence_paths:
            assert (ROOT / evidence_path).is_file(), evidence_path


def test_readme_commands_reference_existing_entry_points():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "python -m src.pipeline run_all --seed 42" in readme
    assert "python -m pytest -q" in readme
    assert "streamlit run app/dashboard.py" in readme
    assert (ROOT / "src" / "pipeline.py").is_file()
    assert (ROOT / "app" / "dashboard.py").is_file()


def test_removed_modeling_packages_are_not_direct_dependencies():
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "dice-ml" not in requirements
    assert "shap==" not in requirements
    assert "lightgbm" not in requirements
