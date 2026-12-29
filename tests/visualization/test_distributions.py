"""Tests for editable distribution plots."""

import numpy as np
import pandas as pd
import pytest
from cbs_synth.visualization import (
    plot_continuous_distribution,
    plot_distribution_comparison,
)
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


def test_distribution_proportions_and_labels() -> None:
    """Show separately normalized category proportions and useful labels; return none."""
    real = pd.Series(["a", "a", "b"])
    synthetic = pd.Series(["b", "c"])
    figure = plot_distribution_comparison(real, synthetic, column_label="Feature")
    assert isinstance(figure, Figure)
    axes = figure.axes[0]
    assert all(isinstance(bar, Rectangle) for bar in axes.patches)
    assert [
        bar.get_height() for bar in axes.patches if isinstance(bar, Rectangle)
    ] == pytest.approx([2 / 3, 1 / 3, 0, 0, 1 / 2, 1 / 2])
    assert [tick.get_text() for tick in axes.get_xticklabels()] == ["a", "b", "c"]
    assert axes.get_xlabel() == "Feature"
    assert axes.get_ylabel() == "Proportion of rows"
    legend = axes.get_legend()
    assert legend is not None
    assert [text.get_text() for text in legend.get_texts()] == [
        "Real",
        "Synthetic",
    ]
    assert real.tolist() == ["a", "a", "b"]


@pytest.mark.parametrize(
    ("real", "synthetic"),
    [
        (pd.Series([], dtype=str), pd.Series(["a"])),
        (pd.Series([None]), pd.Series(["a"])),
        (pd.Series([float("inf")]), pd.Series([1.0])),
    ],
)
def test_invalid_distributions(real: pd.Series, synthetic: pd.Series) -> None:
    """Reject empty and incomplete distributions without returning a figure."""
    with pytest.raises(ValueError):
        plot_distribution_comparison(real, synthetic, column_label="x")


def test_continuous_ecdf_known_values() -> None:
    """Plot tied samples of unequal sizes on a common post-step support."""
    figure = plot_continuous_distribution(
        pd.Series([1.0, 1.0, 3.0]), pd.Series([2.0, 3.0]), column_label="x"
    )
    axes = figure.axes[0]
    assert [line.get_label() for line in axes.lines] == ["Source", "Synthetic"]
    for line in axes.lines:
        np.testing.assert_array_equal(line.get_xdata(), [1, 1, 2, 3])
        assert line.get_drawstyle() == "steps-post"
    np.testing.assert_array_equal(axes.lines[0].get_ydata(), [0, 2 / 3, 2 / 3, 1])
    np.testing.assert_array_equal(axes.lines[1].get_ydata(), [0, 0, 1 / 2, 1])


def test_continuous_ecdf_constant() -> None:
    """Show a unit jump when both samples share one constant value."""
    figure = plot_continuous_distribution(
        pd.Series([2.0, 2.0]), pd.Series([2.0]), column_label="x"
    )
    for line in figure.axes[0].lines:
        np.testing.assert_array_equal(line.get_xdata(), [2, 2])
        np.testing.assert_array_equal(line.get_ydata(), [0, 1])


@pytest.mark.parametrize("values", [[], [float("nan")], [float("inf")]])
def test_invalid_continuous_ecdf(values: list[float]) -> None:
    """Reject empty or nonfinite input on either side."""
    bad = pd.Series(values, dtype=float)
    good = pd.Series([1.0])
    for real, synthetic in ((bad, good), (good, bad)):
        with pytest.raises(ValueError):
            plot_continuous_distribution(real, synthetic, column_label="x")
