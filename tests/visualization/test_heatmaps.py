"""Tests for editable mutual-information heatmaps."""

import pandas as pd
import pytest
from cbs_synth.visualization import plot_joint_difference, plot_mutual_information
from numpy.testing import assert_allclose
from pandas.testing import assert_frame_equal


def test_information_labels_and_values() -> None:
    """Show matrix labels, values and nats in an editable figure; return none."""
    values = pd.DataFrame(
        [[0.7, 0.2], [0.2, 0.5]], index=["a", "b"], columns=["a", "b"]
    )
    figure = plot_mutual_information(values)
    axes = figure.axes[0]
    image_values = axes.images[0].get_array()
    assert image_values is not None
    assert image_values.tolist() == values.values.tolist()
    assert [tick.get_text() for tick in axes.get_yticklabels()] == ["a", "b"]
    assert axes.get_xlabel() == "Feature"
    assert axes.get_ylabel() == "Feature"
    assert figure.axes[1].get_ylabel() == "Mutual information (nats)"


@pytest.mark.parametrize(
    "values",
    [
        pd.DataFrame(),
        pd.DataFrame([[1]], index=["a"], columns=["b"]),
        pd.DataFrame([[float("nan")]], index=["a"], columns=["a"]),
        pd.DataFrame([["bad"]], index=["a"], columns=["a"]),
    ],
)
def test_invalid_information(values: pd.DataFrame) -> None:
    """Reject malformed or nonfinite information matrices; return none."""
    with pytest.raises(ValueError):
        plot_mutual_information(values)


def test_joint_difference_unequal_sizes_and_category_order() -> None:
    """Use each table denominator and keep first-seen and new levels on both axes."""

    source = pd.DataFrame({"r": ["b", "a", "b", "a"], "c": ["y", "x", "y", "x"]})
    generated = pd.DataFrame({"r": ["a", "c"], "c": ["y", "z"]})
    before_source, before_generated = source.copy(), generated.copy()
    figure = plot_joint_difference(source, generated, "r", "c")
    axes = figure.axes[0]
    assert [tick.get_text() for tick in axes.get_yticklabels()] == ["b", "a", "c"]
    assert [tick.get_text() for tick in axes.get_xticklabels()] == ["y", "x", "z"]
    image_values = axes.images[0].get_array()
    assert image_values is not None
    assert_allclose(image_values, [[-50, 0, 0], [50, -50, 0], [0, 0, 50]])
    low, high = axes.images[0].get_clim()
    assert low == pytest.approx(-high) and high >= 50
    assert_frame_equal(source, before_source)
    assert_frame_equal(generated, before_generated)


def test_joint_difference_reveals_reversed_association() -> None:
    """Show opposite dependencies even though each marginal remains identical."""

    source = pd.DataFrame({"a": ["0", "0", "1", "1"], "b": ["0", "0", "1", "1"]})
    generated = pd.DataFrame({"a": ["0", "0", "1", "1"], "b": ["1", "1", "0", "0"]})
    figure = plot_joint_difference(source, generated, "a", "b")
    image_values = figure.axes[0].images[0].get_array()
    assert image_values is not None
    assert_allclose(image_values, [[-50, 50], [50, -50]])


def test_joint_difference_distinguishes_boolean_and_integer() -> None:
    """Keep typed object categories separate when True compares equal to integer 1."""

    source = pd.DataFrame({"a": pd.Series([1], dtype=object), "b": ["x"]})
    generated = pd.DataFrame({"a": pd.Series([True], dtype=object), "b": ["x"]})
    axes = plot_joint_difference(source, generated, "a", "b").axes[0]
    assert len(axes.get_yticklabels()) == 2
    image_values = axes.images[0].get_array()
    assert image_values is not None
    assert_allclose(image_values, [[-100], [100]])


@pytest.mark.parametrize(
    "case", ["empty", "missing", "dtype", "duplicate", "absent", "null"]
)
def test_joint_difference_rejects_invalid_inputs(case: str) -> None:
    """Propagate frame and feature validation failures without returning a figure."""

    source = pd.DataFrame({"a": ["x"], "b": ["y"]})
    generated = source.copy()
    row, column = "a", "b"
    if case == "empty":
        generated = generated.iloc[:0]
    elif case == "missing":
        generated = generated.drop(columns="b")
    elif case == "dtype":
        generated = generated.astype({"a": object})
    elif case == "duplicate":
        column = row
    elif case == "absent":
        column = "absent"
    else:
        generated.loc[0, "a"] = None
    with pytest.raises((ValueError, TypeError)):
        plot_joint_difference(source, generated, row, column)


def test_identical_typed_categories_have_distinct_labels_and_centered_scale() -> None:
    """Show zero differences with separate integer/string labels and a nonzero scale."""
    source = pd.DataFrame(
        {"row": pd.Series([1, "1"], dtype=object), "column": ["x", "x"]}
    )
    axes = plot_joint_difference(source, source.copy(), "row", "column").axes[0]
    image_values = axes.images[0].get_array()
    assert image_values is not None
    assert_allclose(image_values, [[0], [0]])
    labels = [tick.get_text() for tick in axes.get_yticklabels()]
    assert len(labels) == len(set(labels)) == 2
    assert axes.get_ylabel() == "row"
    assert axes.get_xlabel() == "column"
    low, high = axes.images[0].get_clim()
    assert low < 0 < high
    assert low == pytest.approx(-high)
