"""Verify the notebook runs from a fresh local kernel without saved outputs."""

import json
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def test_notebook_executes_in_fresh_project_kernel(tmp_path: Path) -> None:
    """Run the notebook on a safe fixture and verify its local run; no return value."""
    root = Path(__file__).resolve().parent.parent
    notebook_path = root / "notebooks" / "experiment.ipynb"
    notebook = nbformat.read(notebook_path, as_version=4)
    nbformat.validate(notebook)
    assert all(
        not cell.get("outputs") and cell.get("execution_count") is None
        for cell in notebook.cells
        if cell.cell_type == "code"
    )
    source = tmp_path / "source.csv"
    source.write_text(
        "school;address;higher;internet\nGP;U;yes;yes\nMS;R;no;no\n",
        encoding="utf-8",
    )
    injected = nbformat.v4.new_code_cell(
        "import sys\n"
        "assert Path(sys.prefix).resolve() == (PROJECT_ROOT / '.venv').resolve()\n"
        f"WORKSPACE = Path({str(tmp_path)!r})\n"
        f"SOURCE_CSV = Path({str(source)!r})\n"
        "SAMPLE_SIZE = 4\n"
    )
    configuration_cells = [
        index
        for index, cell in enumerate(notebook.cells)
        if cell.cell_type == "code"
        and "PROJECT_ROOT = Path(cbs_synth.__file__)" in cell.source
        and "CONFIRMED_SCHEMA =" in cell.source
    ]
    assert len(configuration_cells) == 1
    notebook.cells.insert(configuration_cells[0] + 1, injected)
    client = NotebookClient(
        notebook,
        timeout=90,
        kernel_name="python3",
        resources={"metadata": {"path": str(root)}},
    )
    client.execute()
    assert any(
        "image/png" in output.get("data", {})
        for cell in notebook.cells
        if cell.cell_type == "code"
        for output in cell.get("outputs", [])
    ), "Notebook must produce at least one PNG figure"
    manifests = list((tmp_path / "experiments").glob("*/*/chow_liu/manifest.json"))
    assert len(manifests) == 1
    assert json.loads(manifests[0].read_text())["status"] == "complete"
    assert (manifests[0].parent / "model.json").exists()
    unchanged = nbformat.read(notebook_path, as_version=4)
    assert all(
        not cell.get("outputs") for cell in unchanged.cells if cell.cell_type == "code"
    )
