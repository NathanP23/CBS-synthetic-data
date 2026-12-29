"""Editable plots comparing empirical distributions."""

from collections import Counter

import numpy as np
import pandas as pd
from cbs_synth.data import validate_dataframe
from cbs_synth.evaluation import record_key
from cbs_synth.preprocessing.binning import numeric_values
from matplotlib.figure import Figure


def plot_distribution_comparison(
    real: pd.Series, synthetic: pd.Series, *, column_label: str
) -> Figure:
    """Compare category proportions in two nonempty, complete series.

    Each bar is a count divided by its own series length. Values are treated as
    categories, including numeric values; callers should bin continuous data
    explicitly. Return an editable figure without displaying or saving it.
    Raise ValueError for empty inputs or missing values.
    """
    if real.empty or synthetic.empty or real.isna().any() or synthetic.isna().any():
        raise ValueError("Both distributions must be nonempty and complete")
    validate_dataframe(real.to_frame("value"), {})
    validate_dataframe(synthetic.to_frame("value"), {})
    real_counts = Counter(record_key((value,)) for value in real.tolist())
    synthetic_counts = Counter(record_key((value,)) for value in synthetic.tolist())
    categories = list(dict.fromkeys([*real_counts, *synthetic_counts]))
    labels = [str(category[0][1]) for category in categories]
    if len(set(labels)) != len(labels):
        labels = [f"{category[0][0]}: {category[0][1]}" for category in categories]
    source_frequencies = [real_counts[key] / len(real) for key in categories]
    generated_frequencies = [
        synthetic_counts[key] / len(synthetic) for key in categories
    ]
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    axes = figure.subplots()
    positions = list(range(len(categories)))
    axes.bar(
        [position - 0.2 for position in positions],
        source_frequencies,
        0.4,
        label="Real",
    )
    axes.bar(
        [position + 0.2 for position in positions],
        generated_frequencies,
        0.4,
        label="Synthetic",
    )
    axes.set_xticks(positions, labels, rotation=45, ha="right", parse_math=False)
    axes.set_xlabel(column_label, parse_math=False)
    axes.set_ylabel("Proportion of rows")
    axes.set_title(f"Distribution of {column_label}", parse_math=False)
    axes.legend()
    return figure


def plot_continuous_distribution(
    real: pd.Series, synthetic: pd.Series, *, column_label: str
) -> Figure:
    """Compare complete numeric features in their original units without I/O.

    Return an editable empirical CDF plot. Each right-continuous step gives
    the fraction of that sample at or below x, including ties. Use the union
    of observations to show both curves over the same domain. Raise ValueError
    for empty, missing, nonfinite or lossy integer input and TypeError for
    non-real dtypes. Neither series is modified.
    """
    if real.empty or synthetic.empty:
        raise ValueError("Both samples must be nonempty")
    source = np.sort(numeric_values(real))
    generated = np.sort(numeric_values(synthetic))
    support = np.union1d(source, generated)
    # Include the left limit to show the first jump, even for a point mass.
    x = np.insert(support, 0, support[0])
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    axes = figure.subplots()
    for sample, label, style in (
        (source, "Source", "-"),
        (generated, "Synthetic", "--"),
    ):
        fractions = np.searchsorted(sample, support, side="right") / len(sample)
        axes.step(
            x, np.insert(fractions, 0, 0.0), where="post", label=label, linestyle=style
        )
    axes.set_title("Empirical cumulative distributions")
    axes.set_xlabel(column_label, parse_math=False)
    axes.set_ylabel("Fraction at or below value")
    axes.set_ylim(0, 1)
    axes.grid(axis="y", alpha=0.25)
    axes.legend(loc="lower right")
    return figure
