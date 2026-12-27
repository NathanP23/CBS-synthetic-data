"""Exercise persisted numerical preprocessing in a local experiment."""

import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import pytest
from cbs_synth.data import ColumnSchema
from cbs_synth.experiment import (
    ExperimentConfig,
    ExperimentFailure,
    run_experiment,
    validate_config,
)
from cbs_synth.preprocessing import EqualWidthBinner
from pandas.testing import assert_frame_equal


def test_numeric_experiment_saves_original_values_and_grouping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep numeric source values and replay labels, model and saved artifacts."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    source = tmp_path / "input.csv"
    source.write_text("score;group\n0;a\n2;a\n4;b\n6;b\n", encoding="utf-8")
    columns = (
        ColumnSchema("score", "float64", "numeric", ("feature",), "points"),
        ColumnSchema("group", "string", "categorical", ("feature",)),
    )
    config = ExperimentConfig(
        tmp_path,
        source,
        ";",
        ("score", "group"),
        12,
        13,
        numeric_columns=("score",),
        bin_count=3,
    )
    result = run_experiment(config, columns, {})
    assert result.source_data["score"].tolist() == [0.0, 2.0, 4.0, 6.0]
    assert result.grouped_data is not None
    assert result.grouped_data["score"].tolist() == ["bin_0", "bin_1", "bin_2", "bin_2"]
    assert set(result.synthetic_data["score"]).issubset({"bin_0", "bin_1", "bin_2"})
    assert result.binner is not None
    assert result.binner.to_state()["edges"] == {"score": [0.0, 2.0, 4.0, 6.0]}
    assert (
        json.loads((result.run_directory / "metrics.json").read_text())[
            "comparison_basis"
        ]
        == "grouped categories"
    )
    assert (result.run_directory / "analysis.csv").exists()
    assert (result.run_directory / "grouped.csv").exists()
    assert (result.run_directory / "binning.json").exists()
    settings = json.loads((result.run_directory / "settings.json").read_text())
    assert settings["numeric_columns"] == ["score"]
    assert settings["bin_count"] == 3


@pytest.mark.parametrize(
    "changes",
    [
        {"numeric_columns": ("missing",)},
        {"numeric_columns": ("score", "score")},
        {"bin_count": 0},
        {"bin_count": True},
    ],
)
def test_numeric_configuration_rejected_before_run(
    tmp_path: Path, changes: dict[str, object]
) -> None:
    """Reject invalid numeric choices before reserving or writing an experiment."""
    source = tmp_path / "input.csv"
    source.write_text("score\n1\n", encoding="utf-8")
    columns = (ColumnSchema("score", "float64", "numeric", ("feature",)),)
    config = ExperimentConfig(
        tmp_path, source, ",", ("score",), 2, 1, numeric_columns=("score",)
    )
    with pytest.raises((ValueError, TypeError)):
        validate_config(replace(config, **changes), columns, tmp_path)
    assert not (tmp_path / "experiments").exists()


def test_grouped_replay_failure_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mark a run failed when replayed grouped values disagree with saved data."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    source = tmp_path / "input.csv"
    source.write_text("score\n0\n4\n", encoding="utf-8")
    columns = (ColumnSchema("score", "float64", "numeric", ("feature",)),)
    config = ExperimentConfig(
        tmp_path, source, ",", ("score",), 2, 1, numeric_columns=("score",)
    )
    bad_binner = Mock()
    bad_binner.transform.return_value = pd.DataFrame({"score": ["bad", "bad"]})
    with (
        patch(
            "cbs_synth.experiment.EqualWidthBinner.from_state", return_value=bad_binner
        ),
        pytest.raises(ExperimentFailure) as error,
    ):
        run_experiment(config, columns, {})
    manifest = json.loads((error.value.run_directory / "manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert error.value.status_saved


def test_numeric_schema_mismatch_is_rejected(tmp_path: Path) -> None:
    """Reject a selected numeric feature declared as categorical before a run."""
    source = tmp_path / "input.csv"
    source.write_text("score\n1\n", encoding="utf-8")
    schema = (ColumnSchema("score", "string", "categorical", ("feature",)),)
    config = ExperimentConfig(
        tmp_path, source, ",", ("score",), 2, 1, numeric_columns=("score",)
    )
    with pytest.raises(ValueError, match="Numeric columns"):
        validate_config(config, schema, tmp_path)


def test_numeric_with_excluded_source_missing_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Allow a checked source marker on an excluded column during model grouping."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    source = tmp_path / "input.csv"
    source.write_text("score;note\n0;a\n4;b\n", encoding="utf-8")
    schema = (
        ColumnSchema("score", "float64", "numeric", ("feature",)),
        ColumnSchema("note", "string", "categorical", ("excluded",)),
    )
    config = ExperimentConfig(
        tmp_path, source, ";", ("score", "note"), 2, 1, numeric_columns=("score",)
    )
    result = run_experiment(config, schema, {"note": ("NA",)})
    assert list(result.source_data.columns) == ["score"]
    assert list(result.synthetic_data.columns) == ["score"]


def test_multiple_numeric_columns_replay_and_grouped_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replay two numeric groupings and independently count grouped row matches."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    source = tmp_path / "input.csv"
    source.write_text(
        "score;constant;group\n0;7;a\n2;7;a\n4;7;b\n6;7;b\n",
        encoding="utf-8",
    )
    columns = (
        ColumnSchema("score", "float64", "numeric", ("feature",)),
        ColumnSchema("constant", "float64", "numeric", ("feature",)),
        ColumnSchema("group", "string", "categorical", ("feature",)),
    )
    config = ExperimentConfig(
        tmp_path,
        source,
        ";",
        ("score", "constant", "group"),
        20,
        13,
        numeric_columns=("score", "constant"),
        bin_count=3,
    )
    result = run_experiment(config, columns, {})
    state = json.loads((result.run_directory / "binning.json").read_text())
    assert state == {
        "bin_count": 3,
        "edges": {"score": [0.0, 2.0, 4.0, 6.0], "constant": [7.0, 7.0]},
    }
    grouped = pd.read_csv(result.run_directory / "grouped.csv", dtype="string")
    expected = pd.DataFrame(
        {
            "score": ["bin_0", "bin_1", "bin_2", "bin_2"],
            "constant": ["bin_0"] * 4,
            "group": ["a", "a", "b", "b"],
        },
        dtype="string",
    )
    assert_frame_equal(grouped, expected)
    assert_frame_equal(
        EqualWidthBinner.from_state(state).transform(result.source_data), expected
    )
    source_rows = set(expected.itertuples(index=False, name=None))
    expected_matches = sum(
        row in source_rows
        for row in result.synthetic_data.itertuples(index=False, name=None)
    )
    metrics = json.loads((result.run_directory / "metrics.json").read_text())
    assert metrics == {
        "matching_rows": expected_matches,
        "synthetic_rows": 20,
        "source_rows": 4,
        "comparison_basis": "grouped categories",
    }
    assert result.matches.matching_rows == expected_matches
