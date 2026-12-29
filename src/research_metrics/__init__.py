"""Empirical distribution summaries and comparisons for research."""

from .continuous import continuous_summary, pearson_matrix
from .divergence import kl_divergence
from .frequencies import aligned_frequencies
from .jensen_shannon import jensen_shannon
from .support import missing_source_mass

__all__ = [
    "aligned_frequencies",
    "continuous_summary",
    "jensen_shannon",
    "kl_divergence",
    "missing_source_mass",
    "pearson_matrix",
]
