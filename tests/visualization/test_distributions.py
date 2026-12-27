"""Tests for editable categorical distribution plots."""

import pandas as pd
import pytest
from cbs_synth.visualization import plot_distribution_comparison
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
