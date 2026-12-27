"""Known-answer and error tests for training-only equal-width bins."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from cbs_synth.data import load_csv
from cbs_synth.preprocessing import EqualWidthBinner, binning


def test_import_source() -> None:
    """Verify pytest imports the source tree belonging to this project."""
    assert (
        Path(binning.__file__).resolve()
        == Path(__file__).resolve().parents[2] / "src/preprocessing/binning.py"
    )


def test_edges_and_no_mutation() -> None:
    """Check exact endpoints, neighboring floats, order, index and input copies."""
    training = pd.DataFrame(
        {"x": [0.0, 1.0, 2.0, 3.0, 4.0], "other": list("abcde")}, index=[9, 8, 7, 6, 5]
    )
    before = training.copy(deep=True)
    model = EqualWidthBinner().fit(training, ("x",))
    result = model.transform(training)
    assert result["x"].tolist() == ["bin_0", "bin_1", "bin_2", "bin_3", "bin_3"]
    assert result["other"].tolist() == list("abcde")
    assert result.index.tolist() == [9, 8, 7, 6, 5]
    pd.testing.assert_frame_equal(training, before)
    near = pd.DataFrame({"x": [np.nextafter(1.0, 0.0), 1.0, np.nextafter(1.0, 2.0)]})
    assert model.transform(near)["x"].tolist() == ["bin_0", "bin_1", "bin_1"]
    assert model.to_state()["edges"] == {"x": [0.0, 1.0, 2.0, 3.0, 4.0]}


def test_constant_and_configurable_state_roundtrip() -> None:
    """Round-trip JSON for constant and nonconstant columns and replay bins."""
    frame = pd.DataFrame({"a": [7.0, 7.0, 7.0], "b": [0.0, 3.0, 6.0]})
    model = EqualWidthBinner(2).fit(frame, ("a", "b"))
    replay = EqualWidthBinner.from_state(json.loads(json.dumps(model.to_state())))
    assert replay.transform(frame).to_dict("list") == {
        "a": ["bin_0"] * 3,
        "b": ["bin_0", "bin_1", "bin_1"],
    }
    with pytest.raises(ValueError):
        model.transform(pd.DataFrame({"a": [np.nextafter(7.0, 8.0)], "b": [0.0]}))


@pytest.mark.parametrize("count", [0, -1, 1.2, True, "4"])
def test_invalid_counts(count: object) -> None:
    """Reject invalid bin count types and values."""
    with pytest.raises((ValueError, TypeError)):
        EqualWidthBinner(count)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite(value: float) -> None:
    """Reject nonfinite training and subsequent observations."""
    with pytest.raises(ValueError):
        EqualWidthBinner().fit(pd.DataFrame({"x": [0.0, value]}), ("x",))
    model = EqualWidthBinner().fit(pd.DataFrame({"x": [0.0, 1.0]}), ("x",))
    with pytest.raises(ValueError):
        model.transform(pd.DataFrame({"x": [value]}))


def test_outside_and_precision() -> None:
    """Reject unseen values outside the range and unrepresentable edges."""
    model = EqualWidthBinner().fit(pd.DataFrame({"x": [0.0, 1.0]}), ("x",))
    for value in [np.nextafter(0.0, -1.0), np.nextafter(1.0, 2.0)]:
        with pytest.raises(ValueError):
            model.transform(pd.DataFrame({"x": [value]}))
    for values in [[1.0, np.nextafter(1.0, 2.0)], [-1e308, 1e308], [2**53, 2**53 + 1]]:
        with pytest.raises(ValueError):
            EqualWidthBinner().fit(pd.DataFrame({"x": values}), ("x",))


def test_invalid_frames_and_columns() -> None:
    """Reject malformed frame, column selection and numeric types."""
    model = EqualWidthBinner()
    with pytest.raises(ValueError):
        model.transform(pd.DataFrame())
    with pytest.raises(ValueError):
        model.to_state()
    with pytest.raises(TypeError):
        model.fit([], ("x",))  # type: ignore[arg-type]
    for columns in [(), ("x", "x"), ("missing",)]:
        with pytest.raises(ValueError):
            model.fit(pd.DataFrame({"x": [1]}), columns)
    with pytest.raises(TypeError):
        model.fit(pd.DataFrame({"x": [1]}), ["x"])  # type: ignore[arg-type]
    for frame in [pd.DataFrame({"x": []}), pd.DataFrame([[1, 2]], columns=["x", "x"])]:
        with pytest.raises(ValueError):
            model.fit(frame, ("x",))
    for values in [["1"], [True], [1 + 2j]]:
        with pytest.raises(TypeError):
            model.fit(pd.DataFrame({"x": values}), ("x",))
    model.fit(pd.DataFrame({"x": [0.0, 1.0]}), ("x",))
    with pytest.raises(TypeError):
        model.transform([])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        model.transform(pd.DataFrame({"y": [0.0]}))
    with pytest.raises(ValueError):
        model.transform(pd.DataFrame([[0.0, 1.0]], columns=["x", "x"]))
    with pytest.raises(TypeError):
        model.transform(pd.DataFrame({"x": ["0"]}))


@pytest.mark.parametrize(
    "state",
    [
        None,
        {},
        {"bin_count": 0, "edges": {}},
        {"bin_count": 4, "edges": {}},
        {"bin_count": 4, "edges": {"x": [0, 1]}},
        {"bin_count": 4, "edges": {"x": [0, 1, 1, 2, 3]}},
        {"bin_count": 1, "edges": {"x": [0, float("inf")]}},
        {"bin_count": 1, "edges": {"x": [False, 1]}},
        {"bin_count": 2, "edges": {"x": [0, 1, 4]}},
        {"bin_count": 1, "edges": {"x": [0, 10**400]}},
        {"bin_count": 1, "edges": {1: [0, 1]}},
        {"bin_count": 1, "edges": {"x": "bad"}},
    ],
)
def test_invalid_state(state: object) -> None:
    """Reject malformed and inconsistent serialized state."""
    with pytest.raises(ValueError):
        EqualWidthBinner.from_state(state)


def test_string_dtype_and_index() -> None:
    """Return explicit pandas string labels while retaining the original index."""
    frame = pd.DataFrame({"x": [0, 2]}, index=[4, 9])
    result = EqualWidthBinner(2).fit(frame, ("x",)).transform(frame)
    assert str(result["x"].dtype) == "string"
    assert result.index.equals(frame.index)


def test_nonconstant_integer_precision_loss() -> None:
    """Reject precision loss among integers even in nonconstant columns."""
    frame = pd.DataFrame({"x": [2**53, 2**53 + 1, 2**53 + 4]})
    with pytest.raises(ValueError, match="float64"):
        EqualWidthBinner(2).fit(frame, ("x",))


def test_outside_integer_after_replay() -> None:
    """Reject a lossy out-of-range integer before and after state replay."""
    model = EqualWidthBinner(2).fit(pd.DataFrame({"x": [2**53 - 4, 2**53]}), ("x",))
    replay = EqualWidthBinner.from_state(json.loads(json.dumps(model.to_state())))
    for binner in (model, replay):
        with pytest.raises(ValueError, match="float64"):
            binner.transform(pd.DataFrame({"x": [2**53 + 1]}))


def test_all_edge_neighbors_after_replay() -> None:
    """Check each internal edge and adjacent floats after JSON replay."""
    model = EqualWidthBinner().fit(pd.DataFrame({"x": [0.0, 4.0]}), ("x",))
    replay = EqualWidthBinner.from_state(json.loads(json.dumps(model.to_state())))
    for edge in (1.0, 2.0, 3.0):
        values = [np.nextafter(edge, -np.inf), edge, np.nextafter(edge, np.inf)]
        labels = [f"bin_{int(edge) - 1}", f"bin_{int(edge)}", f"bin_{int(edge)}"]
        for binner in (model, replay):
            assert binner.transform(pd.DataFrame({"x": values}))["x"].tolist() == labels


def test_csv_roundtrip(tmp_path: Path) -> None:
    """Confirm grouped labels retain dtype and values when loaded from CSV."""
    frame = pd.DataFrame({"x": [0.0, 1.0, 2.0]})
    result = EqualWidthBinner(2).fit(frame, ("x",)).transform(frame)
    path = tmp_path / "bins.csv"
    result.to_csv(path, index=False)
    reopened = load_csv(path, ",", ("x",), {}).frame
    pd.testing.assert_frame_equal(result, reopened)


def test_state_rejects_lossy_integer_edges() -> None:
    """Reject integer edges that collapse during float conversion."""
    state = {"bin_count": 1, "edges": {"x": [2**53, 2**53 + 1]}}
    with pytest.raises(ValueError):
        EqualWidthBinner.from_state(state)
