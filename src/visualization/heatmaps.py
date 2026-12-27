"""Editable heatmaps for research diagnostics."""

import math

import pandas as pd
from matplotlib.figure import Figure


def plot_mutual_information(information: pd.DataFrame) -> Figure:
    """Plot a finite square, identically labeled mutual-information matrix in nats.

    The caller supplies pairwise information; no estimation is performed.
    Return an editable figure without displaying or saving it. Raise ValueError
    when labels or values do not describe a finite square matrix.
    """
    if (
        information.empty
        or not information.index.equals(information.columns)
        or not information.index.is_unique
    ):
        raise ValueError("Information must have matching unique row and column labels")
    try:
        values = information.to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("Information values must be finite numbers") from error
    if not all(math.isfinite(value) for row in values for value in row):
        raise ValueError("Information values must be finite numbers")
    figure = Figure(figsize=(6, 5), layout="constrained")
    axes = figure.subplots()
    image = axes.imshow(values, cmap="viridis")
    labels = [str(label) for label in information.index]
    positions = list(range(len(labels)))
    axes.set_xticks(positions, labels, rotation=45, ha="right")
    axes.set_yticks(positions, labels)
    axes.set_xlabel("Feature")
    axes.set_ylabel("Feature")
    axes.set_title("Pairwise mutual information")
    figure.colorbar(image, ax=axes, label="Mutual information (nats)")
    return figure
