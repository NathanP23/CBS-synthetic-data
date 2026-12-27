"""Regression checks for typed categories in visual comparisons."""

import pandas as pd
from cbs_synth.visualization import plot_distribution_comparison


def test_distinct_scalar_families_are_not_conflated() -> None:
    """Keep text, integer and boolean category labels visibly distinct."""
    real = pd.Series([1, True, "1"], dtype=object)
    generated = pd.Series([True, "1", 1], dtype=object)
    figure = plot_distribution_comparison(real, generated, column_label="value")
    labels = [tick.get_text() for tick in figure.axes[0].get_xticklabels()]
    assert len(labels) == len(set(labels)) == 3
