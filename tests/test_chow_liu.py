"""Known-answer checks for discrete Chow–Liu fitting without sampling."""

import json
import math

import pandas as pd
import pytest
from cbs_synth.chow_liu import (
    ChowLiuModel,
    discrete_mutual_information,
    valid_probabilities,
)
from cbs_synth.data import ColumnSchema, ConfirmedData, confirm_schema
from pandas.testing import assert_frame_equal


def make_confirmed_data(frame: pd.DataFrame) -> ConfirmedData:
    """Confirm each column of the complete categorical frame and return its feature data."""
    columns = tuple(
        ColumnSchema(name, str(frame[name].dtype), "categorical", ("feature",))
        for name in frame.columns
    )
    return confirm_schema(frame, columns, {})


def test_mutual_information_known_binary_tables() -> None:
    """Verify independent, identical and asymmetric counts in nats; no return value."""
    first = pd.Series(["0", "0", "1", "1"])
    identical = pd.Series(["0", "0", "1", "1"])
    independent = pd.Series(["0", "1", "0", "1"])
    asymmetric_left = pd.Series(["0", "0", "0", "1"])
    asymmetric_right = pd.Series(["0", "0", "1", "0"])
    expected = 0.5 * math.log(8 / 9) + 0.5 * math.log(4 / 3)
    assert discrete_mutual_information(first, identical) == pytest.approx(
        math.log(2), abs=1e-12
    )
    assert discrete_mutual_information(first, independent) == pytest.approx(
        0, abs=1e-12
    )
    assert discrete_mutual_information(
        asymmetric_left, asymmetric_right
    ) == pytest.approx(expected, abs=1e-12)


def test_fitted_tree_and_tables_are_known_and_normalized() -> None:
    """Fit a three-column known table and verify its tree and probabilities; no return value."""
    source = pd.DataFrame(
        {
            "x": ["0"] * 4 + ["1"] * 4,
            "y": ["0"] * 4 + ["1"] * 4,
            "z": ["0", "1"] * 4,
        }
    )
    original = source.copy(deep=True)
    model = ChowLiuModel()
    assert model.fit(make_confirmed_data(source)) is model
    assert model.root == "x"
    assert model.edges == (("x", "y"), ("x", "z"))
    assert model.root_probabilities.loc["0"] == pytest.approx(0.5)
    assert model.root_probabilities.loc["1"] == pytest.approx(0.5)
    assert model.root_probabilities.sum() == pytest.approx(1.0)
    y = model.conditional_probabilities["y"]
    z = model.conditional_probabilities["z"]
    assert y.loc["0", "0"] == pytest.approx(1.0)
    assert y.loc["0", "1"] == pytest.approx(0.0)
    assert y.loc["1", "1"] == pytest.approx(1.0)
    assert (z == 0.5).all().all()
    for table in model.conditional_probabilities.values():
        assert table.sum(axis=1).tolist() == pytest.approx([1.0] * len(table))
    assert_frame_equal(source, original)


def test_tree_ties_follow_column_order() -> None:
    """Choose a deterministic tree when every pair is independent; no return value."""
    frame = pd.DataFrame(
        {
            "a": ["0", "0", "1", "1"],
            "b": ["0", "1", "0", "1"],
            "c": ["0", "1", "1", "0"],
        }
    )
    model = ChowLiuModel().fit(make_confirmed_data(frame))
    assert model.edges == (("a", "b"), ("a", "c"))


def test_one_column_tree_is_supported() -> None:
    """Fit a one-variable distribution with no edges or conditionals; no return value."""
    model = ChowLiuModel().fit(
        make_confirmed_data(pd.DataFrame({"a": ["x", "x", "y"]}))
    )
    assert model.root == "a"
    assert model.edges == ()
    assert model.conditional_probabilities == {}
    assert model.root_probabilities.loc["x"] == pytest.approx(2 / 3)


def test_fit_rejects_numeric_schema_without_replacing_previous_state() -> None:
    """Reject noncategorical features while preserving an existing fitted model; no return value."""
    model = ChowLiuModel().fit(make_confirmed_data(pd.DataFrame({"a": ["x", "y"]})))
    numeric = pd.DataFrame({"value": [1.0, 2.0]})
    schema = (ColumnSchema("value", "float64", "numeric", ("feature",)),)
    confirmed = confirm_schema(numeric, schema, {})
    with pytest.raises(ValueError, match="categorical"):
        model.fit(confirmed)
    assert model.root == "a"


def test_rejects_invalid_pair_inputs() -> None:
    """Reject unequal, empty, missing and mixed-type category pairs; no return value."""
    with pytest.raises(ValueError):
        discrete_mutual_information(pd.Series(["x"]), pd.Series(["x", "y"]))
    with pytest.raises(ValueError):
        discrete_mutual_information(
            pd.Series([], dtype="string"), pd.Series([], dtype="string")
        )
    with pytest.raises(ValueError):
        discrete_mutual_information(pd.Series(["x", None]), pd.Series(["x", "y"]))
    with pytest.raises(ValueError):
        discrete_mutual_information(
            pd.Series(["1", 1], dtype=object), pd.Series(["x", "y"])
        )


def test_fit_requires_confirmed_data() -> None:
    """Reject a raw DataFrame to require explicit schema confirmation; no return value."""
    with pytest.raises(TypeError, match="ConfirmedData"):
        ChowLiuModel().fit(pd.DataFrame({"a": ["x"]}))  # type: ignore[arg-type]


def test_model_accepts_confirmed_numeric_category_codes() -> None:
    """Treat integer codes as categorical states without numerical conversion; no return value."""
    frame = pd.DataFrame({"code": [1, 1, 2, 2], "label": ["a", "a", "b", "b"]})
    model = ChowLiuModel().fit(make_confirmed_data(frame))
    assert model.root == "code"
    assert model.edges == (("code", "label"),)
    assert model.root_probabilities.loc[1] == pytest.approx(0.5)


def test_pair_requires_series_objects() -> None:
    """Reject non-Series inputs before estimating an association; no return value."""
    with pytest.raises(TypeError, match="Series"):
        discrete_mutual_information(["x"], pd.Series(["x"]))  # type: ignore[arg-type]


def test_mismatched_confirmed_data_is_rejected() -> None:
    """Reject data whose columns no longer match its confirmed schema; no return value."""
    source = pd.DataFrame({"a": ["x", "y"]})
    confirmed = make_confirmed_data(source)
    confirmed.data.columns = ["changed"]
    with pytest.raises(ValueError, match="match"):
        ChowLiuModel().fit(confirmed)


def test_fit_rejects_dtype_changed_after_confirmation() -> None:
    """Reject data whose dtype changed after schema confirmation; no return value."""
    confirmed = make_confirmed_data(pd.DataFrame({"a": ["x", "y"]}))
    confirmed.data["a"] = pd.Series([1, 2])
    with pytest.raises(ValueError, match="dtype"):
        ChowLiuModel().fit(confirmed)


def test_tree_can_choose_child_of_nonroot() -> None:
    """Choose a strong nonroot edge in a known non-star tree; no return value."""
    frame = pd.DataFrame(
        {
            "x": ["0"] * 4 + ["1"] * 4,
            "y": ["0", "0", "0", "1", "1", "1", "1", "0"],
            "z": ["0", "0", "0", "1", "1", "1", "1", "0"],
        }
    )
    model = ChowLiuModel().fit(make_confirmed_data(frame))
    assert model.edges == (("x", "y"), ("y", "z"))
    assert model.mutual_information.loc["y", "z"] == pytest.approx(math.log(2))
    assert model.mutual_information.loc["x", "y"] == pytest.approx(
        model.mutual_information.loc["y", "x"]
    )


def test_pair_uses_row_order_not_index_labels() -> None:
    """Pair series by row position even when index labels differ; no return value."""
    first = pd.Series(["a", "a", "b", "b"], index=[4, 3, 2, 1])
    second = pd.Series(["x", "x", "y", "y"], index=[8, 7, 6, 5])
    assert discrete_mutual_information(first, second) == pytest.approx(math.log(2))


def test_sampling_replays_seed_and_respects_domains() -> None:
    """Replay a research seed and preserve requested columns, values and dtypes; no return value."""
    frame = pd.DataFrame(
        {"code": [1, 1, 2, 2], "label": pd.Series(["a", "a", "b", "b"], dtype="string")}
    )
    model = ChowLiuModel().fit(make_confirmed_data(frame))
    first = model.sample(100, seed=24)
    second = model.sample(100, seed=24)
    assert_frame_equal(first, second)
    assert first.shape == (100, 2)
    assert first.columns.tolist() == frame.columns.tolist()
    assert first.dtypes.tolist() == frame.dtypes.tolist()
    assert set(first["code"]).issubset({1, 2})
    assert set(first["label"]).issubset({"a", "b"})
    assert all(
        (code == 1 and label == "a") or (code == 2 and label == "b")
        for code, label in zip(first["code"], first["label"], strict=True)
    )


def test_sampling_zero_rows_and_single_category() -> None:
    """Generate empty and single-category samples with the confirmed dtype; no return value."""
    frame = pd.DataFrame({"category": pd.Series(["x", "x"], dtype="string")})
    model = ChowLiuModel().fit(make_confirmed_data(frame))
    empty = model.sample(0, seed=5)
    assert empty.shape == (0, 1)
    assert empty.dtypes.tolist() == frame.dtypes.tolist()
    assert model.sample(4, seed=5)["category"].tolist() == ["x"] * 4


@pytest.mark.parametrize(
    "count,seed", [(-1, 1), (1.5, 1), (True, 1), (1, True), (1, None)]
)
def test_sampling_rejects_invalid_count_and_seed(count: object, seed: object) -> None:
    """Reject invalid sample counts and missing or ambiguous seeds; no return value."""
    model = ChowLiuModel().fit(make_confirmed_data(pd.DataFrame({"a": ["x"]})))
    with pytest.raises((TypeError, ValueError)):
        model.sample(count, seed=seed)  # type: ignore[arg-type]


def test_sampling_requires_fit() -> None:
    """Reject sampling before the tree has been fitted; no return value."""
    with pytest.raises(RuntimeError, match="Fit"):
        ChowLiuModel().sample(1, seed=1)


def test_sampling_nonroot_parent_preserves_known_relation() -> None:
    """Draw through a nonroot parent and preserve a deterministic relation; no return value."""
    frame = pd.DataFrame(
        {
            "x": ["0"] * 4 + ["1"] * 4,
            "y": ["0", "0", "0", "1", "1", "1", "1", "0"],
            "z": ["0", "0", "0", "1", "1", "1", "1", "0"],
        }
    )
    model = ChowLiuModel().fit(make_confirmed_data(frame))
    sample = model.sample(100, seed=13)
    assert sample["y"].equals(sample["z"])


def test_sampling_boolean_categories() -> None:
    """Sample boolean parent labels without confusing them with a mask; no return value."""
    frame = pd.DataFrame(
        {"flag": [True, True, False, False], "label": ["a", "a", "b", "b"]}
    )
    sample = ChowLiuModel().fit(make_confirmed_data(frame)).sample(40, seed=4)
    assert all(
        (flag and label == "a") or (not flag and label == "b")
        for flag, label in zip(sample["flag"], sample["label"], strict=True)
    )


def test_fitted_state_roundtrip_preserves_seeded_samples() -> None:
    """Round-trip a fitted state through JSON and replay the same draw; no return value."""
    frame = pd.DataFrame(
        {"code": [1, 1, 2, 2], "label": pd.Series(["a", "a", "b", "b"], dtype="string")}
    )
    model = ChowLiuModel().fit(make_confirmed_data(frame))
    state = json.loads(json.dumps(model.to_state(), allow_nan=False))
    restored = ChowLiuModel.from_state(state)
    assert restored.root == model.root
    assert restored.edges == model.edges
    assert_frame_equal(restored.mutual_information, model.mutual_information)
    assert_frame_equal(restored.sample(100, seed=12), model.sample(100, seed=12))


def test_fitted_state_roundtrip_preserves_categorical_dtype() -> None:
    """Preserve category domain and order through serialized state; no return value."""
    frame = pd.DataFrame(
        {"a": pd.Categorical(["a", "b"], categories=["b", "a", "c"], ordered=True)}
    )
    model = ChowLiuModel().fit(make_confirmed_data(frame))
    restored = ChowLiuModel.from_state(
        json.loads(json.dumps(model.to_state(), allow_nan=False))
    )
    assert_frame_equal(restored.sample(10, seed=9), model.sample(10, seed=9))


@pytest.mark.parametrize("bad_state", [None, {}, {"format_version": 99}])
def test_fitted_state_rejects_invalid_structure(bad_state: object) -> None:
    """Reject missing or incompatible fitted-state structures; no return value."""
    with pytest.raises(ValueError, match="state"):
        ChowLiuModel.from_state(bad_state)


def test_fitted_state_rejects_invalid_probabilities() -> None:
    """Reject an invalid saved probability instead of silently renormalizing; no return value."""
    frame = pd.DataFrame({"a": ["x", "y"]})
    model = ChowLiuModel().fit(make_confirmed_data(frame))
    state = model.to_state()
    state["root_probabilities"] = [2.0, -1.0]
    with pytest.raises(ValueError, match="state"):
        ChowLiuModel.from_state(state)


@pytest.mark.parametrize(
    "key,replacement",
    [
        ("columns", []),
        ("dtypes", []),
        ("dtypes", [None, None]),
        ("dtypes", [{"kind": "bad"}, {"kind": "bad"}]),
        (
            "dtypes",
            [
                {"kind": "category", "categories": "bad", "ordered": True},
                {"kind": "dtype", "name": "str"},
            ],
        ),
        ("states", {}),
        ("states", {"x": ["a", "a"], "y": ["p", "q"]}),
        ("states", {"x": ["a", 1], "y": ["p", "q"]}),
        ("states", {"x": [1, 2], "y": ["p", "q"]}),
        ("edges", []),
        ("edges", [["x"]]),
        ("edges", [["y", "x"]]),
        ("conditionals", {"y": [[1, 0], [0, 0]]}),
        ("conditionals", {"y": [[1, 0], [0, 1]], "extra": []}),
        ("mutual_information", []),
        ("mutual_information", [[0, 1], [1, -1]]),
        ("mutual_information", [[0, 1], [0, 0]]),
    ],
)
def test_fitted_state_rejects_corrupt_fields(key: str, replacement: object) -> None:
    """Reject malformed dtype, states, tree and matrices without disclosing values; no return value."""
    frame = pd.DataFrame({"x": ["a", "b"], "y": ["p", "q"]})
    state = ChowLiuModel().fit(make_confirmed_data(frame)).to_state()
    state[key] = replacement
    with pytest.raises(ValueError, match="Invalid fitted model state"):
        ChowLiuModel.from_state(state)


def test_probability_total_tolerance_and_invalid_values() -> None:
    """Check the documented 1e-12 sum tolerance and invalid probability values; no return value."""
    assert valid_probabilities([0.5, 0.5 + 5e-13], 2)
    assert not valid_probabilities([0.5, 0.5 + 2e-12], 2)
    assert not valid_probabilities([], 0)
    assert not valid_probabilities([True], 1)
    assert not valid_probabilities([float("nan")], 1)
    assert not valid_probabilities([1.1], 1)


def test_state_export_requires_fit() -> None:
    """Reject exporting an unfitted model state; no return value."""
    with pytest.raises(RuntimeError, match="Fit"):
        ChowLiuModel().to_state()
