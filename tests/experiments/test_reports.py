"""Integration checks for internal experiment reports."""

import json
import math
from functools import partial
from pathlib import Path
from unittest.mock import patch

import matplotlib.image as mpimg
import pandas as pd
import pytest
from cbs_synth.data import ColumnSchema
from cbs_synth.experiment import ExperimentConfig, ExperimentFailure, run_experiment
from cbs_synth.experiments.reports import (
    comparison_tables,
    save_report_table,
    source_figure,
)
from matplotlib.figure import Figure


def test_report_known_constant_table_and_png_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reopen safe named files for a constant two-column empirical comparison."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    source = tmp_path / "source.csv"
    source.write_text("a;b\nx;y\nx;y\n", encoding="utf-8")
    schema = tuple(
        ColumnSchema(name, "string", "categorical", ("feature",)) for name in ("a", "b")
    )
    result = run_experiment(
        ExperimentConfig(tmp_path, source, ";", ("a", "b"), 4, 11), schema, {}
    )
    report = result.run_directory / "report"
    manifest = json.loads(
        (result.run_directory / "manifest.json").read_text(encoding="utf-8")
    )
    names = manifest["report"]
    required = {
        "source_0.png",
        "distribution_0.png",
        "tree.png",
        "mutual_information.png",
        "joint_difference.png",
        "pair.json",
        "marginal_0.json",
        "joint.json",
        "divergences.json",
        "joint_divergence.json",
    }
    assert manifest["status"] == "complete"
    assert required.issubset(names)
    assert len(names) == len(set(names))
    assert all(Path(name).name == name and (report / name).is_file() for name in names)
    for name in names:
        if name.endswith(".png"):
            assert mpimg.imread(report / name).size > 0
        elif name.endswith(".json"):
            assert isinstance(
                json.loads((report / name).read_text(encoding="utf-8")), list
            )
    joint = json.loads((report / "joint.json").read_text(encoding="utf-8"))
    assert len(joint) == 1
    assert joint[0]["source_count"] == 2 and joint[0]["generated_count"] == 4
    assert joint[0]["source_frequency"] == joint[0]["generated_frequency"] == 1
    assert joint[0]["absolute_difference"] == joint[0]["relative_difference"] == 0
    metrics = json.loads((report / "joint_divergence.json").read_text(encoding="utf-8"))
    assert (
        metrics[0]["kl_nats"]
        == metrics[0]["js_nats"]
        == metrics[0]["missing_source_mass"]
        == 0
    )


def test_numeric_single_feature_and_infinite_kl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Save numeric grouping and string Infinity when one source bin is unsampled."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    source = tmp_path / "source.csv"
    source.write_text("score\n0\n4\n", encoding="utf-8")
    schema = (ColumnSchema("score", "float64", "numeric", ("feature",)),)
    config = ExperimentConfig(
        tmp_path,
        source,
        ",",
        ("score",),
        1,
        13,
        numeric_columns=("score",),
        bin_count=2,
    )
    result = run_experiment(config, schema, {})
    manifest = json.loads(
        (result.run_directory / "manifest.json").read_text(encoding="utf-8")
    )
    names = manifest["report"]
    assert {"grouping_0.png", "tree.png", "mutual_information.png"}.issubset(names)
    assert "joint_difference.png" not in names and "pair.json" not in names
    assert mpimg.imread(result.run_directory / "report" / "grouping_0.png").size > 0
    metrics = json.loads(
        (result.run_directory / "report" / "divergences.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(metrics) == 1 and metrics[0]["kl_nats"] == "Infinity"
    assert metrics[0]["missing_source_mass"] == pytest.approx(0.5)


def test_report_figure_failure_marks_run_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Expose a figure write failure and retain a failed manifest and journal."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    source = tmp_path / "source.csv"
    source.write_text("a\nx\n", encoding="utf-8")
    schema = (ColumnSchema("a", "string", "categorical", ("feature",)),)
    config = ExperimentConfig(tmp_path, source, ",", ("a",), 1, 13)
    with (
        patch.object(Figure, "savefig", side_effect=OSError("private error")) as save,
        pytest.raises(ExperimentFailure) as error,
    ):
        run_experiment(config, schema, {})
    assert save.called and error.value.status_saved
    run = error.value.run_directory
    assert (
        json.loads((run / "manifest.json").read_text(encoding="utf-8"))["status"]
        == "failed"
    )
    journal = (tmp_path / "FAILED_EXPERIMENTS.md").read_text(encoding="utf-8")
    assert str(run.relative_to(tmp_path)) in journal and "private error" not in journal


def test_reversed_joint_comparison_and_null_serialization(tmp_path: Path) -> None:
    """Check opposite dependence, exact matches and undefined relative gaps."""
    source = pd.DataFrame({"a": ["0", "0", "1", "1"], "b": ["0", "0", "1", "1"]})
    generated = pd.DataFrame({"a": ["0", "0", "1", "1"], "b": ["1", "1", "0", "0"]})
    tables = comparison_tables(source, generated)
    assert tables["pair"]["difference_pp"].tolist() == [-50, -50, 50, 50]
    assert tables["matches"].iloc[0]["matching_synthetic_rows"] == 0
    assert tables["combinations"].iloc[0]["matching_synthetic_rate"] == 0
    assert tables["divergences"]["kl_nats"].tolist() == [0, 0]
    assert tables["joint_divergence"].iloc[0]["kl_nats"] == float("inf")
    path = tmp_path / "joint.json"
    save_report_table(path, tables["joint"])
    records = json.loads(path.read_text(encoding="utf-8"))
    assert [item["relative_difference"] for item in records] == [1, 1, None, None]


def test_report_table_detects_modified_saved_json(tmp_path: Path) -> None:
    """Reject a valid but changed JSON document read back after writing."""
    table = pd.DataFrame([{"feature": "a", "kl_nats": 0.0}])
    with (
        patch.object(Path, "read_text", return_value="[]"),
        pytest.raises(ValueError, match="verification failed"),
    ):
        save_report_table(tmp_path / "table.json", table)


def test_numeric_report_constant_and_pearson(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Save undefined Pearson as null and exact constant bins and empirical MI."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    source = tmp_path / "source.csv"
    source.write_text("score;fixed\n0;7\n2;7\n4;7\n6;7\n", encoding="utf-8")
    schema = tuple(
        ColumnSchema(name, "float64", "numeric", ("feature",))
        for name in ("score", "fixed")
    )
    config = ExperimentConfig(
        tmp_path,
        source,
        ";",
        ("score", "fixed"),
        4,
        13,
        numeric_columns=("score", "fixed"),
        bin_count=2,
    )
    run = run_experiment(config, schema, {}).run_directory
    report = run / "report"
    for name in ("source_summary.json", "comparison_summary.json"):
        records = json.loads((report / name).read_text(encoding="utf-8"))
        assert isinstance(records, list) and records
    counts = json.loads((report / "source_counts_0.json").read_text(encoding="utf-8"))
    assert {row["value"]: row["count"] for row in counts} == {
        0.0: 1,
        2.0: 1,
        4.0: 1,
        6.0: 1,
    }
    grouping = json.loads(
        (report / "grouping_summary.json").read_text(encoding="utf-8")
    )
    by_feature = {row["feature"]: row for row in grouping}
    assert by_feature["score"]["original_distinct_values"] == 4
    assert by_feature["score"]["occupied_groups"] == 2
    assert by_feature["fixed"]["original_distinct_values"] == 1
    assert by_feature["fixed"]["occupied_groups"] == 1
    pearson = json.loads((report / "pearson.json").read_text(encoding="utf-8"))
    assert len(pearson) == 4
    correlations = {
        (row["feature_left"], row["feature_right"]): row["correlation"]
        for row in pearson
    }
    assert correlations[("score", "score")] == pytest.approx(1.0)
    assert correlations[("fixed", "fixed")] is None
    assert correlations[("score", "fixed")] is None
    assert correlations[("fixed", "score")] is None
    intervals = json.loads((report / "intervals_1.json").read_text(encoding="utf-8"))
    assert intervals == [
        {
            "group": "bin_0",
            "lower_bound": 7.0,
            "upper_bound": 7.0,
            "upper_included": True,
            "training_rows": 4,
        }
    ]
    information = json.loads((report / "information.json").read_text(encoding="utf-8"))
    mi = {
        (row["feature_left"], row["feature_right"]): row["mi_nats"]
        for row in information
    }
    assert mi[("score", "score")] == pytest.approx(math.log(2))
    assert mi[("fixed", "fixed")] == pytest.approx(0.0)
    assert mpimg.imread(report / "grouping_1.png").size > 0


def test_report_accepts_dollar_signs_in_categories_and_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Save readable PNGs when literal labels resemble invalid math syntax."""
    monkeypatch.setattr(
        "cbs_synth.experiment.project_directory", partial(Path, tmp_path)
    )
    source = tmp_path / "source.csv"
    source.write_text("$B_$;category\nx;$A_$\ny;normal\n", encoding="utf-8")
    schema = tuple(
        ColumnSchema(name, "string", "categorical", ("feature",))
        for name in ("$B_$", "category")
    )
    result = run_experiment(
        ExperimentConfig(tmp_path, source, ";", ("$B_$", "category"), 4, 13), schema, {}
    )
    manifest = json.loads(
        (result.run_directory / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["status"] == "complete"
    images = [name for name in manifest["report"] if name.endswith(".png")]
    assert images
    for name in images:
        assert mpimg.imread(result.run_directory / "report" / name).size > 0


def test_source_plot_preserves_literal_dollar_category() -> None:
    """Preserve currency text and disable math parsing for the category label."""
    figure = source_figure(pd.Series(["$10-$20"], name="income"), None)
    label = figure.axes[0].get_xticklabels()[0]
    assert label.get_text() == "$10-$20"
    assert label.get_parse_math() is False
