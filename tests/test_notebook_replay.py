"""Exercise a saved-run notebook replay in a fresh kernel."""

import json
from functools import partial
from pathlib import Path
from unittest.mock import patch

import nbformat
import pytest
from cbs_synth.data import ColumnSchema
from cbs_synth.experiment import ExperimentConfig, run_experiment
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError


def execute_saved_replay(run: Path, assertions: str) -> None:
    """Execute section 11 alone with fitting disabled and check fixture assertions.

    Read a trusted run directory in a fresh kernel. Return nothing and surface
    cell failures as CellExecutionError so rejection paths can be tested.
    """
    root = Path(__file__).resolve().parent.parent
    notebook = nbformat.read(root / "notebooks" / "experiment.ipynb", as_version=4)
    cells = [cell for cell in notebook.cells if cell.get("id") == "saved-run-replay"]
    assert len(cells) == 1
    cell_source = cells[0].source
    marker = "run = result.run_directory"
    assert cell_source.count(marker) == 1
    cell_source = cell_source.replace(marker, f"run = Path({str(run)!r})")
    guard = nbformat.v4.new_code_cell(
        "from cbs_synth.chow_liu import ChowLiuModel\n"
        "from unittest.mock import patch\n"
        "fit_guard = patch.object(ChowLiuModel, 'fit', side_effect=AssertionError('refit'))\n"
        "fit_guard.start()\n"
        "from cbs_synth.preprocessing import EqualWidthBinner\n"
        "patch.object(EqualWidthBinner, 'fit', side_effect=AssertionError('refit')).start()\n"
    )
    check = nbformat.v4.new_code_cell(assertions)
    replay = nbformat.v4.new_notebook(
        cells=[guard, nbformat.v4.new_code_cell(cell_source), check]
    )
    NotebookClient(
        replay,
        timeout=90,
        kernel_name="python3",
        resources={"metadata": {"path": str(root)}},
    ).execute()


def assert_replay_rejected(run: Path, message: str) -> None:
    """Require the fresh kernel to reject a run with the exact ValueError message."""
    with pytest.raises(CellExecutionError) as error:
        execute_saved_replay(run, "")
    assert error.value.ename == "ValueError"
    assert error.value.evalue == message


def test_saved_run_replay_without_refitting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reopen a complete trusted fixture, rejecting incomplete and altered inputs."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    source = tmp_path / "input.csv"
    source.write_text("a;b\nx;u\nx;u\nx;v\ny;u\n", encoding="utf-8")
    schema = (
        ColumnSchema("a", "string", "categorical", ("feature",)),
        ColumnSchema("b", "string", "categorical", ("feature",)),
    )
    result = run_experiment(
        ExperimentConfig(tmp_path, source, ";", ("a", "b"), 4, 13), schema, {}
    )
    run = result.run_directory
    execute_saved_replay(
        run,
        "assert len(analysis) == 4 and len(saved_sample) == 4\n"
        "assert replayed.equals(saved_sample)\n"
        "assert reopened_joint['source_count'].sum() == 4\n"
        "assert reopened_joint['generated_count'].sum() == 4\n",
    )
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["status"] = "incomplete"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert_replay_rejected(run, "Reopen a complete run only.")
    manifest["status"] = "complete"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    (run / "source.csv").write_text("a;b\nx;changed\n", encoding="utf-8")
    assert_replay_rejected(run, "Source snapshot differs from the saved digest.")


def test_saved_numeric_binning_replays_without_refitting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reopen known numeric bin edges and labels in a standalone fresh kernel."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    source = tmp_path / "input.csv"
    source.write_text("score\n0\n2\n4\n6\n", encoding="utf-8")
    schema = (ColumnSchema("score", "float64", "numeric", ("feature",)),)
    config = ExperimentConfig(
        tmp_path,
        source,
        ",",
        ("score",),
        4,
        13,
        numeric_columns=("score",),
        bin_count=3,
    )
    run = run_experiment(config, schema, {}).run_directory
    execute_saved_replay(
        run,
        "assert saved_bins['edges'] == {'score': [0.0, 2.0, 4.0, 6.0]}\n"
        "assert comparison_input['score'].tolist() == ['bin_0', 'bin_1', 'bin_2', 'bin_2']\n"
        "assert analysis['score'].tolist() == [0.0, 2.0, 4.0, 6.0]\n"
        "assert replayed.equals(saved_sample)\n",
    )
    for artifact, message in (
        ("synthetic.csv", "Replayed sample differs from saved sample."),
        ("analysis.csv", "Source selection differs from saved analysis."),
        ("grouped.csv", "Replayed grouping differs from saved grouping."),
    ):
        path = run / artifact
        original = path.read_bytes()
        path.write_text("score\n1\n", encoding="utf-8")
        assert_replay_rejected(run, message)
        path.write_bytes(original)


@pytest.mark.parametrize(
    ("ename", "evalue"),
    [("RuntimeError", "Reopen a complete run only."), ("ValueError", "wrong message")],
)
def test_replay_rejection_checks_error_fields(
    tmp_path: Path, ename: str, evalue: str
) -> None:
    """Reject a misleading traceback when kernel error type or message differs."""
    expected = "Reopen a complete run only."
    error = CellExecutionError(f"Source contains: {expected}", ename, evalue)
    with (
        patch(f"{__name__}.execute_saved_replay", side_effect=error),
        pytest.raises(AssertionError),
    ):
        assert_replay_rejected(tmp_path, expected)
