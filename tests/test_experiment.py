"""Exercise local experiment persistence using small synthetic CSV inputs."""

import json
import logging
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import pytest
from cbs_synth.chow_liu import ChowLiuModel
from cbs_synth.data import ColumnSchema, load_csv
from cbs_synth.experiment import (
    ExperimentConfig,
    ExperimentFailure,
    append_failed_experiment,
    check_output_path,
    project_directory,
    reserve_run,
    run_experiment,
    validate_config,
    write_json,
)
from pandas.testing import assert_frame_equal


def test_experiment_saves_and_reopens_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Save one local run, reload model and verify seeded replay; no return value."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    source = tmp_path / "source.csv"
    raw = b"code;label\n001;a\n002;b\n001;a\n002;b\n"
    source.write_bytes(raw)
    columns = (
        ColumnSchema("code", "string", "categorical", ("feature",)),
        ColumnSchema("label", "string", "categorical", ("feature",)),
    )
    config = ExperimentConfig(tmp_path, source, ";", ("code", "label"), 20, 42)
    result = run_experiment(config, columns, {})
    run = result.run_directory
    assert run.is_relative_to(tmp_path / "experiments")
    assert (run / "source.csv").read_bytes() == raw
    assert json.loads((run / "manifest.json").read_text())["status"] == "complete"
    assert json.loads((run / "settings.json").read_text())["sample_seed"] == 42
    metrics = json.loads((run / "metrics.json").read_text())
    assert metrics["matching_rows"] == 20
    state = json.loads((run / "model.json").read_text())
    restored = ChowLiuModel.from_state(state)
    assert_frame_equal(restored.sample(20, seed=42), result.synthetic_data)
    reopened = pd.read_csv(run / "synthetic.csv", dtype="string", keep_default_na=False)
    assert_frame_equal(reopened, result.synthetic_data)
    assert (run / "logs" / "cbs_synth.log").exists()


def test_experiment_never_overwrites_an_earlier_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reserve distinct directories for repeated identical requests; no return value."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    source = tmp_path / "source.csv"
    source.write_text("code\na\nb\n", encoding="utf-8")
    schema = (ColumnSchema("code", "string", "categorical", ("feature",)),)
    config = ExperimentConfig(tmp_path, source, ",", ("code",), 2, 7)
    first = run_experiment(config, schema, {})
    second = run_experiment(config, schema, {})
    assert first.run_directory != second.run_directory
    assert (first.run_directory / "manifest.json").exists()
    assert (second.run_directory / "manifest.json").exists()


def test_failed_run_is_visible_and_journaled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Record a safe failed input without exposing its values; no return value."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    source = tmp_path / "source.csv"
    source.write_text("secret_column\nsecret_value\n", encoding="utf-8")
    schema = (ColumnSchema("expected", "string", "categorical", ("feature",)),)
    config = ExperimentConfig(tmp_path, source, ",", ("expected",), 2, 7)
    with pytest.raises(ExperimentFailure) as error:
        run_experiment(config, schema, {})
    run = error.value.run_directory
    assert json.loads((run / "manifest.json").read_text())["status"] == "failed"
    journal = (tmp_path / "FAILED_EXPERIMENTS.md").read_text()
    assert "secret_value" not in journal
    assert "secret_value" not in str(error.value)
    assert run.name == "chow_liu"


def test_experiment_rejects_unapproved_workspace_before_fitting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject an external workspace before creating an experiment; no return value."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    source = tmp_path / "source.csv"
    source.write_text("code\na\n", encoding="utf-8")
    schema = (ColumnSchema("code", "string", "categorical", ("feature",)),)
    config = ExperimentConfig(tmp_path.parent, source, ",", ("code",), 2, 7)
    with pytest.raises(ValueError, match="workspace"):
        run_experiment(config, schema, {})
    assert not (tmp_path / "experiments").exists()


@pytest.mark.parametrize(
    "change",
    [
        {"model": "unknown"},
        {"sample_size": 0},
        {"sample_size": True},
        {"sample_seed": True},
        {"selected_columns": ()},
        {"selected_columns": ("other",)},
    ],
)
def test_invalid_config_is_rejected_before_reserving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: dict[str, object]
) -> None:
    """Reject invalid configuration before creating a run directory; no return value."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    source = tmp_path / "source.csv"
    source.write_text("code\na\n", encoding="utf-8")
    schema = (ColumnSchema("code", "string", "categorical", ("feature",)),)
    config = ExperimentConfig(tmp_path, source, ",", ("code",), 2, 7)
    with pytest.raises((ValueError, TypeError)):
        run_experiment(replace(config, **change), schema, {})  # type: ignore[arg-type]
    assert not (tmp_path / "experiments").exists()


def test_output_symlink_is_rejected_before_fitting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject an output directory symlink before fitting or writing outside root; no return value."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    source = tmp_path / "source.csv"
    source.write_text("code\na\n", encoding="utf-8")
    (tmp_path / "experiments").symlink_to(tmp_path.parent, target_is_directory=True)
    schema = (ColumnSchema("code", "string", "categorical", ("feature",)),)
    config = ExperimentConfig(tmp_path, source, ",", ("code",), 2, 7)
    with pytest.raises(ValueError, match="symbolic"):
        run_experiment(config, schema, {})


def test_timestamp_collision_creates_new_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use a suffix when two run timestamps collide, preserving both runs; no return value."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    source = tmp_path / "source.csv"
    source.write_text("code\na\nb\n", encoding="utf-8")
    schema = (ColumnSchema("code", "string", "categorical", ("feature",)),)
    config = ExperimentConfig(tmp_path, source, ",", ("code",), 2, 7)
    frozen = datetime(2020, 1, 2, 3, 4, 5, 123456, tzinfo=UTC)
    with patch("cbs_synth.experiment.datetime") as clock:
        clock.now.return_value.astimezone.return_value = frozen
        first = run_experiment(config, schema, {})
        second = run_experiment(config, schema, {})
    assert first.run_directory.parent.name == "03-04-05-123456"
    assert second.run_directory.parent.name == "03-04-05-123456-1"


def fail_journal_for_test(root: Path, run: Path, revision: str | None) -> None:
    """Simulate an unwritable failure journal; arguments are unused and no value is returned."""
    raise OSError("test failure")


def test_failure_to_record_journal_is_explicit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Expose a failure when the sanitized journal cannot be written; no return value."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    monkeypatch.setattr(
        "cbs_synth.experiment.append_failed_experiment", fail_journal_for_test
    )
    source = tmp_path / "source.csv"
    source.write_text("wrong\nvalue\n", encoding="utf-8")
    schema = (ColumnSchema("code", "string", "categorical", ("feature",)),)
    config = ExperimentConfig(tmp_path, source, ",", ("code",), 2, 7)
    with pytest.raises(ExperimentFailure) as error:
        run_experiment(config, schema, {})
    assert not error.value.status_saved
    assert "could not be fully saved" in str(error.value)


def test_code_revision_unavailable_is_explicit(tmp_path: Path) -> None:
    """Return unavailable values when Git cannot run without leaking errors; no return value."""
    from cbs_synth.experiment import code_revision

    with patch("cbs_synth.experiment.subprocess.run", side_effect=OSError("hidden")):
        assert code_revision(tmp_path) == (None, None)


def test_config_rejects_wrong_types_missing_source_and_schema(tmp_path: Path) -> None:
    """Reject invalid config, path and schema inputs without reserving a run; no return value."""
    source = tmp_path / "source.csv"
    source.write_text("code\na\n", encoding="utf-8")
    schema = (ColumnSchema("code", "string", "categorical", ("feature",)),)
    config = ExperimentConfig(tmp_path, source, ",", ("code",), 2, 7)
    with pytest.raises(TypeError, match="configuration"):
        validate_config(None, schema, tmp_path)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="paths"):
        validate_config(replace(config, workspace="bad"), schema, tmp_path)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Input CSV"):
        validate_config(
            replace(config, input_csv=tmp_path / "missing.csv"), schema, tmp_path
        )
    with pytest.raises(TypeError, match="schema"):
        validate_config(config, (None,), tmp_path)  # type: ignore[arg-type]
    assert not (tmp_path / "experiments").exists()


def test_path_helpers_reject_escaped_paths(tmp_path: Path) -> None:
    """Reject output outside the supplied root and journal symlinks; no return value."""
    assert project_directory().is_dir()
    with pytest.raises(ValueError, match="inside the project"):
        check_output_path(tmp_path.parent, tmp_path)
    (tmp_path / "FAILED_EXPERIMENTS.md").symlink_to(tmp_path.parent / "not-written")
    with pytest.raises(OSError, match="symbolic"):
        append_failed_experiment(tmp_path, tmp_path / "run", None)


def test_replay_mismatch_marks_run_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mark an inconsistent model replay failed instead of declaring success; no return value."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    source = tmp_path / "source.csv"
    source.write_text("code\na\n", encoding="utf-8")
    schema = (ColumnSchema("code", "string", "categorical", ("feature",)),)
    config = ExperimentConfig(tmp_path, source, ",", ("code",), 1, 7)
    with patch("cbs_synth.experiment.ChowLiuModel.from_state") as restore:
        restore.return_value.sample.return_value = pd.DataFrame({"code": ["wrong"]})
        with pytest.raises(ExperimentFailure) as error:
            run_experiment(config, schema, {})
    assert error.value.status_saved
    manifest = json.loads((error.value.run_directory / "manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert "wrong" not in (tmp_path / "FAILED_EXPERIMENTS.md").read_text()


@pytest.mark.parametrize("corrupt", ["synthetic", "analysis"])
def test_csv_reload_mismatch_marks_run_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corrupt: str
) -> None:
    """Reject a changed saved data table and mark the run failed; no return value."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    source = tmp_path / "source.csv"
    source.write_text("code\na\n", encoding="utf-8")
    schema = (ColumnSchema("code", "string", "categorical", ("feature",)),)
    config = ExperimentConfig(tmp_path, source, ",", ("code",), 1, 7)
    good = load_csv(source, ",", ("code",), {})
    bad = replace(
        good, frame=pd.DataFrame({"code": pd.Series(["wrong"], dtype="string")})
    )
    loads = [good, bad] if corrupt == "synthetic" else [good, good, bad]
    with (
        patch("cbs_synth.experiment.load_csv", side_effect=loads),
        pytest.raises(ExperimentFailure) as error,
    ):
        run_experiment(config, schema, {})
    assert error.value.status_saved
    assert (
        json.loads((error.value.run_directory / "manifest.json").read_text())["status"]
        == "failed"
    )


def test_snapshot_hash_mismatch_marks_run_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Detect a changed source fingerprint before declaring success; no return value."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    source = tmp_path / "source.csv"
    source.write_text("code\na\n", encoding="utf-8")
    schema = (ColumnSchema("code", "string", "categorical", ("feature",)),)
    config = ExperimentConfig(tmp_path, source, ",", ("code",), 1, 7)
    first, second = Mock(), Mock()
    first.hexdigest.return_value = "first"
    second.hexdigest.return_value = "second"
    with (
        patch("cbs_synth.experiment.hashlib.sha256", side_effect=[first, second]),
        pytest.raises(ExperimentFailure) as error,
    ):
        run_experiment(config, schema, {})
    assert error.value.status_saved
    assert (
        json.loads((error.value.run_directory / "manifest.json").read_text())["status"]
        == "failed"
    )


def empty_log_for_test(directory: Path) -> logging.Logger:
    """Create an empty project-local log for a failure test and return a silent logger."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "cbs_synth.log").write_text("", encoding="utf-8")
    return logging.getLogger("test-empty-experiment-log")


def test_empty_log_marks_run_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject an unreadable or empty operation log before completing; no return value."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    monkeypatch.setattr("cbs_synth.experiment.configure_logging", empty_log_for_test)
    source = tmp_path / "source.csv"
    source.write_text("code\na\n", encoding="utf-8")
    schema = (ColumnSchema("code", "string", "categorical", ("feature",)),)
    with pytest.raises(ExperimentFailure) as error:
        run_experiment(
            ExperimentConfig(tmp_path, source, ",", ("code",), 1, 7), schema, {}
        )
    assert error.value.status_saved


def corrupt_complete_manifest_for_test(path: Path, value: object) -> None:
    """Corrupt only a completed manifest and delegate other writes; return no value."""
    if (
        path.name == "manifest.json"
        and isinstance(value, dict)
        and value.get("status") == "complete"
    ):
        path.write_text("{}", encoding="utf-8")
    else:
        write_json(path, value)


def test_manifest_reload_mismatch_marks_run_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Detect a damaged final status rather than report success; no return value."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    monkeypatch.setattr(
        "cbs_synth.experiment.write_json", corrupt_complete_manifest_for_test
    )
    source = tmp_path / "source.csv"
    source.write_text("code\na\n", encoding="utf-8")
    schema = (ColumnSchema("code", "string", "categorical", ("feature",)),)
    with pytest.raises(ExperimentFailure) as error:
        run_experiment(
            ExperimentConfig(tmp_path, source, ",", ("code",), 1, 7), schema, {}
        )
    assert error.value.status_saved
    assert (
        json.loads((error.value.run_directory / "manifest.json").read_text())["status"]
        == "failed"
    )


def existing_run_for_test(
    path: Path, mode: int = 0o777, parents: bool = False, exist_ok: bool = False
) -> None:
    """Simulate exhausted unique names; arguments control only mkdir semantics, no return value."""
    if not exist_ok:
        raise FileExistsError("occupied")


def test_exhausted_run_ids_are_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject exhausted run identifiers without overwriting any path; no return value."""
    monkeypatch.setattr(Path, "mkdir", existing_run_for_test)
    with pytest.raises(OSError, match="unique"):
        reserve_run(tmp_path, tmp_path)


def test_save_error_preserves_previous_run_and_records_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulate a CSV write error under tmp_path and verify recovery evidence.

    Use monkeypatch to isolate the journal. Check that the earlier successful
    run remains intact and the failure is visible without raw error text.
    Return nothing.
    """
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    source = tmp_path / "fixture.csv"
    source.write_text("code\na\nb\n", encoding="utf-8")
    schema = (ColumnSchema("code", "string", "categorical", ("feature",)),)
    config = ExperimentConfig(tmp_path, source, ",", ("code",), 4, 7)
    previous = run_experiment(config, schema, {}).run_directory
    original = (previous / "synthetic.csv").read_bytes()
    with (
        patch.object(
            pd.DataFrame, "to_csv", side_effect=OSError("write probe")
        ) as write_csv,
        pytest.raises(ExperimentFailure) as error,
    ):
        run_experiment(config, schema, {})
    failed = error.value.run_directory
    write_csv.assert_called_once_with(failed / "analysis.csv", index=False)
    assert failed != previous and error.value.status_saved
    assert json.loads((failed / "manifest.json").read_text())["status"] == "failed"
    journal = (tmp_path / "FAILED_EXPERIMENTS.md").read_text(encoding="utf-8")
    assert str(failed.relative_to(tmp_path)) in journal
    assert "write probe" not in journal
    assert json.loads((previous / "manifest.json").read_text())["status"] == "complete"
    assert (previous / "synthetic.csv").read_bytes() == original
