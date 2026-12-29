"""Editable diagnostics for continuous VAE training."""

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

if TYPE_CHECKING:
    from cbs_synth.models.vae import ELBOResult


def plot_vae_training(history: Sequence["ELBOResult"]) -> Figure:
    """Plot the negative ELBO and its two terms in nats per training row.

    Supply row-weighted training averages in epoch order. Each epoch includes
    pre-update batches, not a validation score. Return an editable figure
    without writing files or displaying it. Raise ValueError for empty history,
    non-scalar losses or nonfinite values.
    """
    if not history:
        raise ValueError("Expected at least one training epoch")
    rows = []
    for epoch in history:
        terms = (epoch.total, epoch.reconstruction, epoch.kl)
        if any(term.ndim != 0 or term.is_complex() for term in terms):
            raise ValueError("Expected real scalar training losses")
        values = tuple(float(term.item()) for term in terms)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Expected finite training losses")
        rows.append(values)

    figure = Figure(figsize=(8, 4.5), layout="constrained")
    axes = figure.subplots()
    epochs = range(1, len(rows) + 1)
    for series, label, style in zip(
        zip(*rows, strict=True),
        ("Negative ELBO", "Reconstruction", "Latent KL"),
        ("-", "--", ":"),
        strict=True,
    ):
        axes.plot(
            epochs, series, style, label=label, marker="o" if len(rows) == 1 else None
        )
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    if len(rows) == 1:
        axes.set_xticks([1])
    axes.set_title("VAE training loss")
    axes.set_xlabel("Epoch")
    axes.set_ylabel("Nats per training row")
    axes.grid(axis="y", alpha=0.25)
    axes.legend()
    return figure
