"""Run the research notebook on a synthetic numeric fixture in a fresh kernel."""

import json
from pathlib import Path

import nbformat
import pandas as pd
from nbclient import NotebookClient
from pandas.testing import assert_frame_equal


def test_numeric_notebook_in_fresh_project_kernel(tmp_path: Path) -> None:
    """Execute an in-memory notebook copy and verify numeric run artifacts."""
    root = Path(__file__).resolve().parent.parent
    notebook_path = root / "notebooks" / "experiment.ipynb"
    notebook = nbformat.read(notebook_path, as_version=4)
    nbformat.validate(notebook)
    source = tmp_path / "source.csv"
    source.write_text(
        "score;constant;group\n0;7;a\n2;7;a\n4;7;b\n6;7;b\n",
        encoding="utf-8",
    )
    injected = nbformat.v4.new_code_cell(
        "import sys\n"
        "assert Path(sys.prefix).resolve() == (PROJECT_ROOT / '.venv').resolve()\n"
        f"WORKSPACE = Path({str(tmp_path)!r})\n"
        f"SOURCE_CSV = Path({str(source)!r})\n"
        "SELECTED_COLUMNS = ('score', 'constant', 'group')\n"
        "NUMERIC_COLUMNS = ('score', 'constant')\n"
        "CONFIRMED_SCHEMA = (\n"
        "    ColumnSchema('score', 'float64', 'numeric', ('feature',)),\n"
        "    ColumnSchema('constant', 'float64', 'numeric', ('feature',)),\n"
        "    ColumnSchema('group', 'string', 'categorical', ('feature',)),\n"
        ")\n"
        "SAMPLE_SIZE = 8\n"
        "BIN_COUNT = 3\n"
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
    NotebookClient(
        notebook,
        timeout=90,
        kernel_name="python3",
        resources={"metadata": {"path": str(root)}},
    ).execute()
    assert any(
        "image/png" in output.get("data", {})
        for cell in notebook.cells
        if cell.cell_type == "code"
        for output in cell.get("outputs", [])
    ), "Notebook must produce at least one PNG figure"
    manifests = list((tmp_path / "experiments").glob("*/*/chow_liu/manifest.json"))
    assert len(manifests) == 1
    run = manifests[0].parent
    assert json.loads(manifests[0].read_text(encoding="utf-8"))["status"] == "complete"
    assert json.loads((run / "binning.json").read_text(encoding="utf-8")) == {
        "bin_count": 3,
        "edges": {"score": [0.0, 2.0, 4.0, 6.0], "constant": [7.0, 7.0]},
    }
    expected = pd.DataFrame(
        {
            "score": ["bin_0", "bin_1", "bin_2", "bin_2"],
            "constant": ["bin_0"] * 4,
            "group": ["a", "a", "b", "b"],
        },
        dtype="string",
    )
    assert_frame_equal(pd.read_csv(run / "grouped.csv", dtype="string"), expected)
    unchanged = nbformat.read(notebook_path, as_version=4)
    assert all(
        not cell.get("outputs") and cell.get("execution_count") is None
        for cell in unchanged.cells
        if cell.cell_type == "code"
    )
