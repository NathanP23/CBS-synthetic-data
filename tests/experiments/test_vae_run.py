"""Integration tests for continuous VAE experiments and replay."""

import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest.mock import patch

import matplotlib.image as mpimg
import pandas as pd
import pytest
from cbs_synth.data import ColumnSchema
from cbs_synth.experiment import (
    ExperimentConfig,
    ExperimentFailure,
    reserve_run,
    run_experiment,
)
from cbs_synth.experiments.vae_checkpoint import load_vae
from cbs_synth.experiments.vae_run import VAEExperimentResult, fit_vae_run
from pandas.testing import assert_frame_equal


def test_vae_experiment_saves_and_replays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fit continuous features, reopen the checkpoint and replay the sample in source units."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    source = tmp_path / "input.csv"
    source.write_text("a;b\n0;10\n2;14\n4;18\n6;22\n", encoding="utf-8")
    schema = tuple(
        ColumnSchema(name, "float64", "numeric", ("feature",)) for name in ("a", "b")
    )
    config = ExperimentConfig(
        tmp_path,
        source,
        ";",
        ("a", "b"),
        5,
        13,
        model="vae",
        numeric_columns=("a", "b"),
        fit_seed=4300,
        epochs=2,
        latent_dim=3,
        learning_rate=0.001,
        batch_size=6,
        sigma=0.35,
    )
    result = run_experiment(config, schema, {})
    assert isinstance(result, VAEExperimentResult)
    run = result.run_directory
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["report"] == [
        "continuous_summary.json",
        "pearson.json",
        "distribution_0.png",
        "distribution_1.png",
        "training.png",
    ]
    assert "report" not in manifest.get("unavailable", {})
    report = run / "report"
    for name in ("distribution_0.png", "distribution_1.png", "training.png"):
        assert mpimg.imread(report / name).size > 0
    summary = json.loads(
        (report / "continuous_summary.json").read_text(encoding="utf-8")
    )
    assert [(row["dataset"], row["feature"]) for row in summary] == [
        ("source", "a"),
        ("source", "b"),
        ("synthetic", "a"),
        ("synthetic", "b"),
    ]
    assert all(row["ddof"] == 0 for row in summary)
    assert summary[0]["count"] == 4 and summary[0]["mean"] == pytest.approx(3.0)
    assert summary[0]["variance"] == pytest.approx(5.0)
    assert summary[1]["mean"] == pytest.approx(16.0) and summary[1][
        "variance"
    ] == pytest.approx(20.0)
    pearson = json.loads((report / "pearson.json").read_text(encoding="utf-8"))
    assert [(row["feature_left"], row["feature_right"]) for row in pearson] == [
        ("a", "a"),
        ("a", "b"),
        ("b", "a"),
        ("b", "b"),
    ]
    assert pearson[1]["source"] == pytest.approx(1.0)
    for row in pearson:
        assert row["delta"] == pytest.approx(row["synthetic"] - row["source"])
    assert {
        "model.npz",
        "settings.json",
        "source.csv",
        "analysis.csv",
        "synthetic.csv",
        "schema.json",
        "metrics.json",
        "manifest.json",
        "logs",
    }.issubset({p.name for p in run.iterdir()})
    settings = json.loads((run / "settings.json").read_text(encoding="utf-8"))
    assert settings["fit_seed"] == 4300 and settings["sample_seed"] == 13
    assert settings["epochs"] == 2 and settings["latent_dim"] == 3
    assert settings["batch_size"] == 6 and settings["sigma"] == pytest.approx(0.35)
    assert settings["learning_rate"] == pytest.approx(0.001)
    restored, scaler, history = load_vae(run / "model.npz", columns=("a", "b"))
    assert restored.latent_dim == 3 and restored.sigma == pytest.approx(0.35)
    assert len(history) == len(result.history) == 2
    replay = scaler.inverse_transform(restored.sample_prior(5, seed=13))
    assert_frame_equal(replay, result.synthetic_data, check_exact=True)
    assert len(result.source_data) == 4 and len(result.synthetic_data) == 5
    source_rows = set(result.source_data.itertuples(index=False, name=None))
    expected_matches = sum(
        row in source_rows
        for row in result.synthetic_data.itertuples(index=False, name=None)
    )
    assert result.matches.matching_rows == expected_matches


def numeric_fixture(
    root: Path, *, epochs: int = 1, sigma: float = 0.2
) -> tuple[ExperimentConfig, tuple[ColumnSchema, ...]]:
    """Write two numeric rows under root and return their VAE config and schema."""
    source = root / "input.csv"
    source.write_text("a\n0\n2\n", encoding="utf-8")
    schema = (ColumnSchema("a", "float64", "numeric", ("feature",)),)
    config = ExperimentConfig(
        root,
        source,
        ",",
        ("a",),
        2,
        13,
        model="vae",
        numeric_columns=("a",),
        fit_seed=4300,
        epochs=epochs,
        sigma=sigma,
    )
    return config, schema


@pytest.mark.parametrize(
    "changes",
    [
        {"fit_seed": -1},
        {"fit_seed": 13},
        {"sample_seed": 2**32},
        {"epochs": 0},
        {"batch_size": 0},
        {"latent_dim": 0},
        {"learning_rate": 0.0},
        {"sigma": 0.0},
        {"bin_count": 3},
        {"model": "chow_liu"},
    ],
)
def test_vae_invalid_config_is_rejected_before_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changes: dict[str, object]
) -> None:
    """Reject unsupported training settings before creating an experiment directory."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    source = tmp_path / "input.csv"
    source.write_text("a\n0\n2\n", encoding="utf-8")
    schema = (ColumnSchema("a", "float64", "numeric", ("feature",)),)
    config = ExperimentConfig(
        tmp_path,
        source,
        ",",
        ("a",),
        2,
        13,
        model="vae",
        numeric_columns=("a",),
        fit_seed=4300,
    )
    with pytest.raises(ValueError):
        run_experiment(replace(config, **changes), schema, {})
    assert not (tmp_path / "experiments").exists()


def test_vae_rejects_categorical_before_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject categorical features rather than silently switching model or preprocessing."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    source = tmp_path / "input.csv"
    source.write_text("a\nx\ny\n", encoding="utf-8")
    schema = (ColumnSchema("a", "string", "categorical", ("feature",)),)
    config = ExperimentConfig(
        tmp_path, source, ",", ("a",), 2, 13, model="vae", fit_seed=4300
    )
    with pytest.raises(ValueError):
        run_experiment(config, schema, {})
    assert not (tmp_path / "experiments").exists()


@pytest.mark.parametrize("failure", ["save", "load", "mismatch"])
def test_vae_failure_records_status_and_sanitized_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """Mark a failed checkpoint write without exposing the raw error in the journal."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    config, schema = numeric_fixture(tmp_path)
    target = "save_vae" if failure == "save" else "load_vae"
    failure_error = None if failure == "mismatch" else OSError("private failure")
    with (
        patch(
            f"cbs_synth.experiments.vae_run.{target}",
            side_effect=failure_error,
            return_value=(None, None, []),
        ),
        pytest.raises(ExperimentFailure) as error,
    ):
        run_experiment(config, schema, {})
    run = error.value.run_directory
    assert error.value.status_saved
    assert (
        json.loads((run / "manifest.json").read_text(encoding="utf-8"))["status"]
        == "failed"
    )
    journal = (tmp_path / "FAILED_EXPERIMENTS.md").read_text(encoding="utf-8")
    assert (
        str(run.relative_to(tmp_path)) in journal and "private failure" not in journal
    )
    assert "Model: vae" in journal


def test_reserve_run_rejects_model_path_traversal(tmp_path: Path) -> None:
    """Reject an invalid model identifier before creating a run directory."""
    with pytest.raises(ValueError):
        reserve_run(tmp_path, tmp_path, "../escape")
    assert not (tmp_path / "experiments").exists()


def test_constant_vae_failure_records_model_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Record VAE training metadata when constant inputs prevent standardization."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    source = tmp_path / "input.csv"
    source.write_text("a\n1\n1\n", encoding="utf-8")
    schema = (ColumnSchema("a", "float64", "numeric", ("feature",)),)
    config = ExperimentConfig(
        tmp_path,
        source,
        ",",
        ("a",),
        2,
        13,
        model="vae",
        numeric_columns=("a",),
        fit_seed=4300,
        epochs=1,
    )
    with pytest.raises(ExperimentFailure) as error:
        run_experiment(config, schema, {})
    manifest = json.loads(
        (error.value.run_directory / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["status"] == "failed"
    assert manifest["fit_seed"] == 4300
    assert "Chow" not in str(
        manifest.get("unavailable", {}).get("training_history", "")
    )


def test_vae_effective_sigma_large_integer_replays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Persist and replay the effective floating sigma for a rounded large integer."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    source = tmp_path / "input.csv"
    source.write_text("a\n0\n2\n", encoding="utf-8")
    schema = (ColumnSchema("a", "float64", "numeric", ("feature",)),)
    sigma = 2**53 + 1
    config = ExperimentConfig(
        tmp_path,
        source,
        ",",
        ("a",),
        2,
        13,
        model="vae",
        numeric_columns=("a",),
        fit_seed=4300,
        epochs=1,
        sigma=sigma,
    )
    result = run_experiment(config, schema, {})
    assert isinstance(result, VAEExperimentResult)
    settings = json.loads(
        (result.run_directory / "settings.json").read_text(encoding="utf-8")
    )
    assert isinstance(settings["sigma"], float) and settings["sigma"] == float(sigma)
    restored, scaler, _ = load_vae(result.run_directory / "model.npz", columns=("a",))
    assert_frame_equal(
        scaler.inverse_transform(restored.sample_prior(2, seed=13)),
        result.synthetic_data,
    )


def test_direct_vae_run_rejects_invalid_directory_before_write(tmp_path: Path) -> None:
    """Reject a non-reserved directory without creating settings or artifacts."""
    run = tmp_path / "unrelated"
    run.mkdir()
    config, schema = numeric_fixture(tmp_path)
    with pytest.raises(ValueError):
        fit_vae_run(
            run,
            config,
            pd.DataFrame({"a": ["0", "2"]}, dtype="string"),
            schema,
            {},
            {},
            {},
        )
    assert list(run.iterdir()) == []


@pytest.mark.parametrize("marker_name", ["settings.json", "SETTINGS.JSON"])
def test_direct_vae_run_preserves_existing_settings(
    tmp_path: Path, marker_name: str
) -> None:
    """Reject an existing settings file and preserve it, including case aliases."""
    run = tmp_path / "vae"
    run.mkdir()
    marker = run / marker_name
    marker.write_text("preserve me", encoding="utf-8")
    if marker_name != "settings.json" and not (run / "settings.json").exists():
        pytest.skip("Filesystem is case-sensitive; upper-case name is not an alias")
    config, schema = numeric_fixture(tmp_path)
    with pytest.raises(ValueError):
        fit_vae_run(
            run,
            config,
            pd.DataFrame({"a": ["0", "2"]}, dtype="string"),
            schema,
            {},
            {},
            {},
        )
    assert marker.read_text(encoding="utf-8") == "preserve me"
    assert {path.name for path in run.iterdir()} == {marker_name}


def test_vae_singleton_report_uses_null_for_undefined_statistics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Serialize undefined single-draw shape and correlation values as JSON null."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    config, schema = numeric_fixture(tmp_path)
    result = run_experiment(replace(config, sample_size=1), schema, {})
    report = result.run_directory / "report"
    summary = json.loads(
        (report / "continuous_summary.json").read_text(encoding="utf-8")
    )
    synthetic = next(row for row in summary if row["dataset"] == "synthetic")
    assert synthetic["count"] == 1
    assert synthetic["skewness"] is None and synthetic["excess_kurtosis"] is None
    correlations = json.loads((report / "pearson.json").read_text(encoding="utf-8"))
    assert correlations[0]["synthetic"] is None and correlations[0]["delta"] is None


@pytest.mark.parametrize("writer", ["save_continuous_report", "save_report_figure"])
def test_vae_report_failure_records_failed_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writer: str
) -> None:
    """Report an interrupted table or figure save as failed without leaking its raw error."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    config, schema = numeric_fixture(tmp_path)
    with (
        patch(
            f"cbs_synth.experiment.{writer}",
            side_effect=OSError("private report"),
        ),
        pytest.raises(ExperimentFailure) as error,
    ):
        run_experiment(config, schema, {})
    run = error.value.run_directory
    assert error.value.status_saved
    assert (
        json.loads((run / "manifest.json").read_text(encoding="utf-8"))["status"]
        == "failed"
    )
    journal = (tmp_path / "FAILED_EXPERIMENTS.md").read_text(encoding="utf-8")
    assert str(run.relative_to(tmp_path)) in journal and "private report" not in journal
