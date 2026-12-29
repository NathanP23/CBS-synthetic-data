"""Tests for the VAE training history figure."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from cbs_synth.models.vae import ELBOResult
from cbs_synth.visualization import plot_vae_training


def test_training_lines_and_singleton_marker() -> None:
    """Plot each nats-per-row component against one-based epochs."""
    history = [
        ELBOResult(torch.tensor(-1.0), torch.tensor(-2.0), torch.tensor(1.0)),
        ELBOResult(torch.tensor(5.0), torch.tensor(4.0), torch.tensor(1.0)),
    ]
    figure = plot_vae_training(history)
    try:
        assert len(figure.axes) == 1
        lines = figure.axes[0].lines
        assert len(lines) == 3
        for line, values in zip(lines, ([-1, 5], [-2, 4], [1, 1]), strict=True):
            np.testing.assert_array_equal(line.get_xdata(), [1, 2])
            np.testing.assert_array_equal(line.get_ydata(), values)
    finally:
        plt.close(figure)
    figure = plot_vae_training(history[:1])
    try:
        assert all(
            line.get_marker() not in (None, "", "None", " ")
            for line in figure.axes[0].lines
        )
    finally:
        plt.close(figure)


@pytest.mark.parametrize(
    "value",
    [torch.tensor(float("nan")), torch.tensor(float("inf")), torch.tensor([1.0, 2.0])],
)
def test_invalid_training_history(value: torch.Tensor) -> None:
    """Reject nonfinite and nonscalar loss components."""
    with pytest.raises(ValueError):
        plot_vae_training([ELBOResult(value, torch.tensor(0.0), torch.tensor(0.0))])


def test_empty_training_history() -> None:
    """Reject a history with no epochs."""
    with pytest.raises(ValueError):
        plot_vae_training([])
