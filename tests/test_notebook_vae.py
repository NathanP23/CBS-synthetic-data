"""Exercise the continuous VAE notebook workflow in a fresh kernel."""

import json
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def test_vae_notebook_runs_and_replays_in_original_units(tmp_path: Path) -> None:
    """Run synthetic numeric input, inspect VAE artifacts and replay trusted state."""
    root = Path(__file__).resolve().parent.parent
    notebook_path = root / "notebooks" / "experiment.ipynb"
    notebook = nbformat.read(notebook_path, as_version=4)
    nbformat.validate(notebook)
    source = tmp_path / "source.csv"
    source.write_text("score;grade\n0;10\n2;14\n4;18\n6;22\n", encoding="utf-8")
    setup = nbformat.v4.new_code_cell(
        "import sys\n"
        "assert Path(sys.prefix).resolve() == (PROJECT_ROOT / '.venv').resolve()\n"
        f"WORKSPACE = Path({str(tmp_path)!r})\n"
        f"SOURCE_CSV = Path({str(source)!r})\n"
        "DATASET = 'student_dropout'\n"
        "MODEL = 'vae'\n"
        "SELECTED_COLUMNS = ('score', 'grade')\n"
        "NUMERIC_COLUMNS = SELECTED_COLUMNS\n"
        "CONFIRMED_SCHEMA = tuple(ColumnSchema(name, 'float64', 'numeric', ('feature',)) for name in SELECTED_COLUMNS)\n"
        "FIT_SEED = 4300\n"
        "SAMPLE_SEED = 13\n"
        "EPOCHS = 2\n"
        "LEARNING_RATE = 0.001\n"
        "LATENT_DIM = 3\n"
        "BATCH_SIZE = 6\n"
        "SIGMA = 0.35\n"
        "SAMPLE_SIZE = 5\n"
    )
    configuration = [
        index
        for index, cell in enumerate(notebook.cells)
        if cell.cell_type == "code"
        and "PROJECT_ROOT = Path(cbs_synth.__file__)" in cell.source
        and "CONFIRMED_SCHEMA =" in cell.source
    ]
    assert len(configuration) == 1
    notebook.cells.insert(configuration[0] + 1, setup)
    verify = nbformat.v4.new_code_cell(
        "from cbs_synth.experiments.vae_run import VAEExperimentResult\n"
        "from cbs_synth.experiments.vae_checkpoint import load_vae\n"
        "assert isinstance(result, VAEExperimentResult)\n"
        "assert result.source_data['score'].tolist() == [0.0, 2.0, 4.0, 6.0]\n"
        "assert result.synthetic_data.shape == (5, 2)\n"
        "assert list(result.synthetic_data.columns) == ['score', 'grade']\n"
        "assert len(result.history) == 2\n"
        "from cbs_synth.research_metrics import continuous_summary, pearson_matrix\n"
        "from pandas.testing import assert_frame_equal\n"
        "assert_frame_equal(source_moments, continuous_summary(result.source_data))\n"
        "assert_frame_equal(synthetic_moments, continuous_summary(result.synthetic_data))\n"
        "assert_frame_equal(source_pearson, pearson_matrix(result.source_data))\n"
        "assert_frame_equal(synthetic_pearson, pearson_matrix(result.synthetic_data))\n"
        "assert_frame_equal(pearson_delta, synthetic_pearson - source_pearson)\n"
        "assert abs(source_moments.loc['score', 'mean'] - 3.0) < 1e-12\n"
        "assert abs(source_moments.loc['score', 'variance'] - 5.0) < 1e-12\n"
        "assert abs(source_moments.loc['grade', 'mean'] - 16.0) < 1e-12\n"
        "assert abs(source_moments.loc['grade', 'variance'] - 20.0) < 1e-12\n"
        "assert abs(source_pearson.loc['score', 'grade'] - 1.0) < 1e-12\n"
        "model_check, scaler_check, history_check = load_vae(result.run_directory / 'model.npz', columns=SELECTED_COLUMNS)\n"
        "assert model_check.latent_dim == 3 and model_check.sigma == 0.35\n"
        "assert len(history_check) == 2\n"
        "assert scaler_check.inverse_transform(model_check.sample_prior(5, seed=SAMPLE_SEED)).equals(result.synthetic_data)\n"
    )
    notebook.cells.append(verify)
    NotebookClient(
        notebook,
        timeout=120,
        kernel_name="python3",
        resources={"metadata": {"path": str(root)}},
    ).execute()
    manifests = list((tmp_path / "experiments").glob("*/*/vae/manifest.json"))
    assert len(manifests) == 1
    run = manifests[0].parent
    fit_cells = [
        cell
        for cell in notebook.cells
        if cell.cell_type == "code" and "result = run_experiment(" in cell.source
    ]
    assert len(fit_cells) == 1
    rendered = [
        output.get("data", {}).get("text/plain", "")
        for output in fit_cells[0].get("outputs", [])
    ]
    destination_position = rendered.index(repr(tmp_path / "experiments"))
    run_position = rendered.index(repr(run))
    assert destination_position < run_position
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    assert manifest["status"] == "complete" and manifest["model"] == "vae"
    assert (run / "model.npz").is_file() and (run / "synthetic.csv").is_file()
    assert not list((tmp_path / "experiments").glob("*/*/chow_liu"))
    for cell_id in ("vae-results", "vae-diagnostics", "saved-run-replay"):
        cells = [cell for cell in notebook.cells if cell.get("id") == cell_id]
        assert len(cells) == 1 and cells[0].get("outputs")
    replay_cells = [
        cell for cell in notebook.cells if cell.get("id") == "saved-run-replay"
    ]
    assert len(replay_cells) == 1
    marker = "run = result.run_directory"
    assert replay_cells[0].source.count(marker) == 1
    replay_source = replay_cells[0].source.replace(marker, f"run = Path({str(run)!r})")
    guard = nbformat.v4.new_code_cell(
        "from unittest.mock import patch\n"
        "from cbs_synth.preprocessing.standardization import Standardizer\n"
        "from cbs_synth.models.vae import GaussianVAE\n"
        "patch.object(Standardizer, 'fit', side_effect=AssertionError('refit')).start()\n"
        "patch('cbs_synth.models.vae.train_vae', side_effect=AssertionError('retrain')).start()\n"
    )
    check = nbformat.v4.new_code_cell(
        "assert replayed.equals(vae_saved)\n"
        "assert len(replayed) == 5\n"
        "assert isinstance(displayed_settings, dict)\n"
        "assert displayed_settings['model'] == 'vae'\n"
        "assert displayed_settings['epochs'] == 2\n"
        "assert displayed_settings['sample_size'] == 5\n"
        "assert displayed_settings['fit_seed'] == 4300\n"
        "assert 'missing_values' not in displayed_settings\n"
        "assert 'source_relative_path' not in displayed_settings\n"
    )
    standalone = nbformat.v4.new_notebook(
        cells=[guard, nbformat.v4.new_code_cell(replay_source), check]
    )
    NotebookClient(
        standalone,
        timeout=120,
        kernel_name="python3",
        resources={"metadata": {"path": str(root)}},
    ).execute()
    unchanged = nbformat.read(notebook_path, as_version=4)
    assert all(
        not cell.get("outputs") and cell.get("execution_count") is None
        for cell in unchanged.cells
        if cell.cell_type == "code"
    )


def test_fit_cell_displays_output_locations_before_and_after_run() -> None:
    """Show experiment root before fitting and the reserved run path afterwards."""
    root = Path(__file__).resolve().parent.parent
    notebook = nbformat.read(root / "notebooks" / "experiment.ipynb", as_version=4)
    cells = [
        cell
        for cell in notebook.cells
        if cell.cell_type == "code" and "result = run_experiment(" in cell.source
    ]
    assert len(cells) == 1
    source = cells[0].source
    before = 'display("Experiment destination", WORKSPACE / "experiments")'
    call = "result = run_experiment("
    after = "display(result.run_directory)"
    assert before in source and after in source
    assert source.index(before) < source.index(call) < source.index(after)
