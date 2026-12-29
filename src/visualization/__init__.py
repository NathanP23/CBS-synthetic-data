"""Editable figures for local research."""

from .distributions import plot_continuous_distribution, plot_distribution_comparison
from .heatmaps import plot_joint_difference, plot_mutual_information
from .training import plot_vae_training
from .trees import plot_chow_liu_tree

__all__ = [
    "plot_chow_liu_tree",
    "plot_continuous_distribution",
    "plot_distribution_comparison",
    "plot_joint_difference",
    "plot_mutual_information",
    "plot_vae_training",
]
