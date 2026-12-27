"""Tests for editable mutual-information heatmaps."""

import pandas as pd
import pytest
from cbs_synth.visualization import plot_mutual_information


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
