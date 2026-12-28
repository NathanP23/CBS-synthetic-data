"""Editable heatmaps for research diagnostics."""

import math

import pandas as pd
from cbs_synth.research_metrics import aligned_frequencies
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
    axes.set_xticks(positions, labels, rotation=45, ha="right", parse_math=False)
    axes.set_yticks(positions, labels, parse_math=False)
    axes.set_xlabel("Feature")
    axes.set_ylabel("Feature")
    axes.set_title("Pairwise mutual information")
    figure.colorbar(image, ax=axes, label="Mutual information (nats)")
    return figure


def category_labels(levels: list[tuple[str, object]]) -> list[str]:
    """Return axis labels in input order, adding types if text labels collide."""
    labels = [str(value) for _, value in levels]
    if len(set(labels)) != len(labels):
        return [f"{kind}: {value}" for kind, value in levels]
    return labels


def plot_joint_difference(
    source: pd.DataFrame, generated: pd.DataFrame, row: str, column: str
) -> Figure:
    """Return an editable heatmap of synthetic minus source joint percentage points.

    Each complete table supplies its own denominator. Use two distinct categorical
    features and identical fitted bins for grouped data. Preserve first appearance
    in source then generated, with zero for pairs absent from both. Invalid frames
    or features raise the same errors as aligned_frequencies. No display or I/O.
    """
    table = aligned_frequencies(source, generated, [row, column])
    differences = dict(
        zip(
            table["cell"].tolist(),
            100 * (table["generated_frequency"] - table["source_frequency"]).to_numpy(),
            strict=True,
        )
    )
    rows = list(dict.fromkeys(y for y, _ in differences))
    columns = list(dict.fromkeys(x for _, x in differences))
    values = [[differences.get((y, x), 0.0) for x in columns] for y in rows]
    # Identical tables need a nondegenerate scale with zero at its center.
    limit = max(map(abs, differences.values())) or 1.0
    figure = Figure(figsize=(7, 5), layout="constrained")
    axes = figure.subplots()
    image = axes.imshow(
        values, cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest"
    )
    axes.set_yticks(range(len(rows)), category_labels(rows), parse_math=False)
    axes.set_xticks(
        range(len(columns)),
        category_labels(columns),
        rotation=45,
        ha="right",
        parse_math=False,
    )
    axes.set_ylabel(row, parse_math=False)
    axes.set_xlabel(column, parse_math=False)
    axes.set_title("Joint proportions: synthetic minus source")
    figure.colorbar(image, ax=axes, label="Difference (percentage points)")
    return figure
