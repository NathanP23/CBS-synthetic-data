"""Check notebook research diagnostics against small known-answer fixtures."""

from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient


@pytest.mark.parametrize("single_feature", [True, False], ids=["single", "three"])
def test_notebook_research_known_answers(tmp_path: Path, single_feature: bool) -> None:
    """Execute a fresh kernel and verify MI, tree plots and sampled model factors."""
    root = Path(__file__).resolve().parent.parent
    notebook = nbformat.read(root / "notebooks" / "experiment.ipynb", as_version=4)
    nbformat.validate(notebook)
    source = tmp_path / "source.csv"
    if single_feature:
        source.write_text("a\nx\ny\n", encoding="utf-8")
        names = ("a",)
    else:
        source.write_text("a;b;c\nx;u;x\nx;v;x\ny;u;y\ny;v;y\n", encoding="utf-8")
        names = ("a", "b", "c")
    injected = nbformat.v4.new_code_cell(
        "import sys\n"
        "assert Path(sys.prefix).resolve() == (PROJECT_ROOT / '.venv').resolve()\n"
        f"WORKSPACE = Path({str(tmp_path)!r})\n"
        f"SOURCE_CSV = Path({str(source)!r})\n"
        f"SELECTED_COLUMNS = {names!r}\n"
        "NUMERIC_COLUMNS = ()\n"
        "CONFIRMED_SCHEMA = tuple(\n"
        "    ColumnSchema(name, 'string', 'categorical', ('feature',))\n"
        "    for name in SELECTED_COLUMNS\n"
        ")\n"
        "SAMPLE_SIZE = 8\n"
    )
    configuration = [
        index
        for index, cell in enumerate(notebook.cells)
        if cell.cell_type == "code"
        and "PROJECT_ROOT = Path(cbs_synth.__file__)" in cell.source
        and "CONFIRMED_SCHEMA =" in cell.source
    ]
    assert len(configuration) == 1
    notebook.cells.insert(configuration[0] + 1, injected)
    verification = nbformat.v4.new_code_cell(
        "import math\n"
        f"single_feature = {single_feature!r}\n"
        "assert model.root == 'a'\n"
        "assert math.isclose(model.mutual_information.loc['a', 'a'], math.log(2), abs_tol=1e-12)\n"
        "assert len(model.edges) == (0 if single_feature else 2)\n"
        "assert len(one_draw) == 1\n"
        "assert list(factor_table['feature']) == ['a'] + [child for parent, child in model.edges]\n"
        "assert math.isclose(float(factor_table.iloc[0]['probability']), 0.5, abs_tol=1e-12)\n"
        "for parent, child in model.edges:\n"
        "    factor = float(factor_table.loc[factor_table['feature'] == child, 'probability'].iloc[0])\n"
        "    expected = 1.0 if child == 'c' else 0.5\n"
        "    assert math.isclose(factor, expected, abs_tol=1e-12)\n"
        "    observed = model.conditional_probabilities[child].loc[one_draw.iloc[0][parent], one_draw.iloc[0][child]]\n"
        "    assert math.isclose(factor, float(observed), abs_tol=1e-12)\n"
        "assert math.isclose(float(factor_table['probability'].prod()), 0.5 if single_feature else 0.25, abs_tol=1e-12)\n"
        "if not single_feature:\n"
        "    assert math.isclose(model.mutual_information.loc['a', 'b'], 0.0, abs_tol=1e-12)\n"
        "    assert math.isclose(model.mutual_information.loc['a', 'c'], math.log(2), abs_tol=1e-12)\n"
        "    assert ('a', 'c') in model.edges\n"
    )
    notebook.cells.append(verification)
    NotebookClient(
        notebook,
        timeout=90,
        kernel_name="python3",
        resources={"metadata": {"path": str(root)}},
    ).execute()
    for plot_call in ("plot_mutual_information(", "plot_chow_liu_tree("):
        cells = [
            cell
            for cell in notebook.cells
            if cell.cell_type == "code" and plot_call in cell.source
        ]
        assert len(cells) == 1
        assert any(
            "image/png" in output.get("data", {}) for output in cells[0].outputs
        ), f"Missing PNG from {plot_call}"
