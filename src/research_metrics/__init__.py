"""Discrete empirical distribution comparisons for research."""

from .divergence import kl_divergence
from .frequencies import aligned_frequencies

__all__ = ["aligned_frequencies", "kl_divergence"]
