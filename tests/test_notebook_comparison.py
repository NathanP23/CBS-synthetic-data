"""Check notebook comparisons against a deterministic constant fixture."""

from pathlib import Path

import nbformat
from nbclient import NotebookClient


def test_notebook_comparison_known_answers(tmp_path: Path) -> None:
    """Verify empirical comparison outputs and figures in a fresh kernel."""
    root = Path(__file__).resolve().parent.parent
    notebook = nbformat.read(root / "notebooks" / "experiment.ipynb", as_version=4)
    nbformat.validate(notebook)
    source = tmp_path / "source.csv"
    source.write_text("a;b\nx;u\nx;u\nx;u\nx;u\n", encoding="utf-8")
    injected = nbformat.v4.new_code_cell(
        "import sys\n"
        "assert Path(sys.prefix).resolve() == (PROJECT_ROOT / '.venv').resolve()\n"
        f"WORKSPACE = Path({str(tmp_path)!r})\n"
        f"SOURCE_CSV = Path({str(source)!r})\n"
        "SELECTED_COLUMNS = ('a', 'b')\n"
        "NUMERIC_COLUMNS = ()\n"
        "CONFIRMED_SCHEMA = (\n"
        "    ColumnSchema('a', 'string', 'categorical', ('feature',)),\n"
        "    ColumnSchema('b', 'string', 'categorical', ('feature',)),\n"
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
        "assert set(divergence_summary.columns) >= {'feature', 'kl_nats', 'js_nats', 'missing_source_mass'}\n"
        "assert set(divergence_summary['feature']) == {'a', 'b'}\n"
        "assert len(divergence_summary) == 2\n"
        "for column in ('kl_nats', 'js_nats', 'missing_source_mass'):\n"
        "    assert all(math.isclose(float(value), 0.0, abs_tol=1e-12) for value in divergence_summary[column])\n"
        "assert len(joint_comparison) == 1\n"
        "assert int(joint_comparison.iloc[0]['source_count']) == 4\n"
        "assert int(joint_comparison.iloc[0]['generated_count']) == 8\n"
        "assert float(joint_comparison.iloc[0]['source_frequency']) == 1.0\n"
        "assert float(joint_comparison.iloc[0]['generated_frequency']) == 1.0\n"
        "assert result.matches.source_rows == 4\n"
        "assert result.matches.synthetic_rows == 8\n"
        "assert result.matches.matching_rows == 8\n"
        "assert all(tuple(row) == ('x', 'u') for row in result.synthetic_data.itertuples(index=False, name=None))\n"
    )
    notebook.cells.append(verification)
    NotebookClient(
        notebook,
        timeout=90,
        kernel_name="python3",
        resources={"metadata": {"path": str(root)}},
    ).execute()
    comparison_cells = []
    in_comparison = False
    for cell in notebook.cells:
        if cell.cell_type == "markdown" and cell.source.startswith("## "):
            in_comparison = cell.source.startswith(("## 8.", "## 9.", "## 10."))
        elif cell.cell_type == "code" and in_comparison:
            comparison_cells.append(cell)
    assert comparison_cells, "Comparison sections 8–10 must contain code"
    assert any(
        "image/png" in output.get("data", {})
        for cell in comparison_cells
        for output in cell.get("outputs", [])
    ), "Comparison sections must display at least one PNG figure"


def test_notebook_nonconstant_comparison_known_answers(tmp_path: Path) -> None:
    """Compare independently specified P and R, including missing joint support."""
    root = Path(__file__).resolve().parent.parent
    notebook = nbformat.read(root / "notebooks" / "experiment.ipynb", as_version=4)
    nbformat.validate(notebook)
    source = tmp_path / "source.csv"
    source.write_text("a;b\nx;u\nx;u\nx;v\ny;u\n", encoding="utf-8")
    settings = nbformat.v4.new_code_cell(
        "import sys\n"
        "assert Path(sys.prefix).resolve() == (PROJECT_ROOT / '.venv').resolve()\n"
        f"WORKSPACE = Path({str(tmp_path)!r})\n"
        f"SOURCE_CSV = Path({str(source)!r})\n"
        "SELECTED_COLUMNS = ('a', 'b')\n"
        "NUMERIC_COLUMNS = ()\n"
        "CONFIRMED_SCHEMA = (\n"
        "    ColumnSchema('a', 'string', 'categorical', ('feature',)),\n"
        "    ColumnSchema('b', 'string', 'categorical', ('feature',)),\n"
        ")\n"
        "SAMPLE_SIZE = 4\n"
    )
    configuration = [
        index
        for index, cell in enumerate(notebook.cells)
        if cell.cell_type == "code"
        and "PROJECT_ROOT = Path(cbs_synth.__file__)" in cell.source
        and "CONFIRMED_SCHEMA =" in cell.source
    ]
    assert len(configuration) == 1
    notebook.cells.insert(configuration[0] + 1, settings)
    comparison = [
        index
        for index, cell in enumerate(notebook.cells)
        if cell.cell_type == "markdown" and cell.source.startswith("## 8.")
    ]
    assert len(comparison) == 1
    fixture = nbformat.v4.new_code_cell(
        "from dataclasses import replace\n"
        "from cbs_synth.evaluation import count_exact_matches\n"
        "original_result = result\n"
        "specified_r = pd.DataFrame({'a': ['x', 'y', 'y', 'y'], 'b': ['u', 'v', 'v', 'v']}, dtype='string')\n"
        "result = replace(result, synthetic_data=specified_r, matches=count_exact_matches(training_categories, specified_r))\n"
    )
    notebook.cells.insert(comparison[0] + 1, fixture)
    verification = nbformat.v4.new_code_cell(
        "import math\n"
        "expected_kl = 0.5 * math.log(3.0)\n"
        "expected_js = 0.75 * math.log(1.5) + 0.25 * math.log(0.5)\n"
        "assert set(divergence_summary['feature']) == {'a', 'b'}\n"
        "assert len(divergence_summary) == 2\n"
        "for row in divergence_summary.itertuples(index=False):\n"
        "    assert math.isclose(row.kl_nats, expected_kl, abs_tol=1e-12)\n"
        "    assert math.isclose(row.js_nats, expected_js, abs_tol=1e-12)\n"
        "    assert row.missing_source_mass == 0.0\n"
        "assert pqr_comparison['source_frequency'].tolist() == [0.5, 0.25, 0.25, 0.0]\n"
        "assert all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(pqr_comparison['model_probability'], [0.5, 0.25, 0.25, 0.0], strict=True))\n"
        "assert all(math.isclose(value, 0.0, abs_tol=1e-12) for value in pqr_comparison['model_minus_source'])\n"
        "assert all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(pqr_comparison['sample_minus_model'], [-0.25, -0.25, -0.25, 0.75], strict=True))\n"
        "assert math.isclose(remaining_model_mass, 0.0, abs_tol=1e-12)\n"
        "assert len(joint_comparison) == 4\n"
        "assert sorted(joint_comparison['source_count'].tolist()) == [0, 1, 1, 2]\n"
        "assert sorted(joint_comparison['generated_count'].tolist()) == [0, 0, 1, 3]\n"
        "assert len(joint_divergence_summary) == 1\n"
        "joint_metrics = joint_divergence_summary.iloc[0]\n"
        "expected_joint_js = 0.25 * math.log(4 / 3) + 0.125 * math.log(2 / 3) + 0.625 * math.log(2)\n"
        "assert math.isinf(joint_metrics['kl_nats']) and joint_metrics['kl_nats'] > 0\n"
        "assert math.isclose(joint_metrics['js_nats'], expected_joint_js, abs_tol=1e-12)\n"
        "assert math.isclose(joint_metrics['missing_source_mass'], 0.5, abs_tol=1e-12)\n"
        "new_cell = joint_comparison.loc[joint_comparison['source_count'] == 0].iloc[0]\n"
        "assert new_cell['generated_count'] == 3\n"
        "assert math.isclose(new_cell['absolute_difference'], 0.75, abs_tol=1e-12)\n"
        "assert pd.isna(new_cell['relative_difference'])\n"
        "dep = dependence_comparison.iloc[0]\n"
        "assert (dep['feature_left'], dep['feature_right']) == ('a', 'b')\n"
        "expected_source_mi = 0.5 * math.log(8 / 9) + 0.5 * math.log(4 / 3)\n"
        "expected_r_mi = -0.25 * math.log(0.25) - 0.75 * math.log(0.75)\n"
        "assert math.isclose(dep['source_mi_nats'], expected_source_mi, abs_tol=1e-12)\n"
        "assert math.isclose(dep['synthetic_mi_nats'], expected_r_mi, abs_tol=1e-12)\n"
        "assert len(missing_joint_cells) == 2\n"
        "assert math.isclose(missing_joint_cells['source_frequency'].sum(), 0.5, abs_tol=1e-12)\n"
        "assert result.matches.matching_rows == 1\n"
        "assert result.matches.source_rows == result.matches.synthetic_rows == 4\n"
        "assert math.isclose(float(combination_diagnostics.iloc[0]['matching_synthetic_rate']), 0.25, abs_tol=1e-12)\n"
    )
    replay_cells = [
        index
        for index, cell in enumerate(notebook.cells)
        if cell.cell_type == "code" and "replayed = restored.sample(" in cell.source
    ]
    assert len(replay_cells) == 1
    notebook.cells.insert(replay_cells[0], verification)
    notebook.cells.insert(
        replay_cells[0] + 1, nbformat.v4.new_code_cell("result = original_result")
    )
    NotebookClient(
        notebook,
        timeout=90,
        kernel_name="python3",
        resources={"metadata": {"path": str(root)}},
    ).execute()
