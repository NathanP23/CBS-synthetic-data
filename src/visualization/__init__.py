"""Editable figures for local research."""

from .distributions import plot_distribution_comparison
from .heatmaps import plot_joint_difference, plot_mutual_information
from .trees import plot_chow_liu_tree

__all__ = [
    "plot_chow_liu_tree",
    "plot_distribution_comparison",
    "plot_joint_difference",
    "plot_mutual_information",
]
