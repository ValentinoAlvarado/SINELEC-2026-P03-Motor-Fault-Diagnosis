"""Contract tests for the single experiment notebook."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_single_notebook_is_valid_orchestrator_without_placeholders() -> None:
    notebooks = list((ROOT / "notebooks").glob("*.ipynb"))
    assert [path.name for path in notebooks] == ["01_experimentation.ipynb"]
    notebook = json.loads(notebooks[0].read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    code = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    assert "NotImplementedError" not in code
    assert "leave_one_group_out" in code
    assert "validate_feature_table" in code
    assert "RUN_AUTOGLUON = False" in code
    assert "run_autogluon_experiments" in code
