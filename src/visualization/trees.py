"""Editable visualizations of fitted Chow-Liu trees."""

from cbs_synth.chow_liu import ChowLiuModel
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch


def plot_chow_liu_tree(model: ChowLiuModel) -> Figure:
    """Draw a fitted Chow–Liu tree with edge mutual information in nats.

    The root appears at the top and nodes are placed by depth in edge order.
    Return an editable figure without displaying or saving it. The model must
    have been fitted; an unfitted model raises AttributeError.
    """
    levels: list[list[str]] = [[model.root]]
    for parent, child in model.edges:
        for depth, level in enumerate(levels):
            if parent in level:
                if depth + 1 == len(levels):
                    levels.append([])
                levels[depth + 1].append(child)
                break
    positions = {
        node: (index - (len(level) - 1) / 2, -depth)
        for depth, level in enumerate(levels)
        for index, node in enumerate(level)
    }
    figure = Figure(figsize=(8, 5), layout="constrained")
    axes = figure.subplots()
    for parent, child in model.edges:
        start, end = positions[parent], positions[child]
        axes.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=12,
                shrinkA=12,
                shrinkB=12,
                color="0.5",
                zorder=1,
            )
        )
        weight = model.mutual_information.loc[parent, child]
        axes.text(
            (start[0] + end[0]) / 2, (start[1] + end[1]) / 2, f"{weight:.3g} nats"
        )
    for node, (x, y) in positions.items():
        axes.scatter([x], [y], s=500, color="lightblue", edgecolor="black", zorder=2)
        axes.annotate(
            node,
            (x, y),
            parse_math=False,
            xytext=(18, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1},
        )
    axes.set_title("Chow–Liu tree (edge mutual information in nats)")
    axes.margins(0.2)
    axes.set_axis_off()
    return figure
