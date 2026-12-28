"""Tests for isolated and reproducible Gaussian VAE training."""

from unittest.mock import patch

import pytest
import torch
from cbs_synth.models.vae import ELBOResult, GaussianVAE, train_vae
from torch import Tensor


def batch_size_loss(
    x: Tensor,
    reconstruction: Tensor,
    mean: Tensor,
    log_variance: Tensor,
    sigma: float = 0.2,
) -> ELBOResult:
    """Return a differentiable synthetic loss equal to the batch row count."""
    del mean, log_variance, sigma
    loss = reconstruction.sum() * 0 + x.shape[0]
    return ELBOResult(total=loss, reconstruction=loss, kl=loss * 0)


def test_training_repeats_without_changing_global_rng() -> None:
    """Replay initialization, shuffling and noise while preserving the caller RNG."""
    x = torch.tensor([[0.0, 1.0], [1.0, 0.0], [-1.0, 0.5], [0.2, -0.2], [0.3, 0.7]])
    x.requires_grad_()
    before = torch.random.get_rng_state().clone()
    first, history = train_vae(x, seed=12, epochs=3, batch_size=2)
    assert torch.equal(torch.random.get_rng_state(), before)
    torch.rand(3)
    changed = torch.random.get_rng_state().clone()
    second, repeated = train_vae(x, seed=12, epochs=3, batch_size=2)
    assert torch.equal(torch.random.get_rng_state(), changed)
    assert x.grad is None
    assert isinstance(first, GaussianVAE) and len(history) == len(repeated) == 3
    for left, right in zip(first.parameters(), second.parameters(), strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    for left, right in zip(history, repeated, strict=True):
        for field in ("total", "reconstruction", "kl"):
            value = getattr(left, field)
            assert value.ndim == 0 and value.dtype == torch.float64
            assert not value.requires_grad and torch.isfinite(value)
            torch.testing.assert_close(value, getattr(right, field), rtol=0, atol=0)


def test_history_weights_singleton_batch_by_rows() -> None:
    """Weight three pre-update batches of sizes 2, 2, 1 as 9/5, not 5/3."""
    x = torch.zeros((5, 2))
    with patch(
        "cbs_synth.models.vae.negative_elbo", side_effect=batch_size_loss
    ) as loss:
        _, history = train_vae(x, seed=12, epochs=1, batch_size=2)
    assert loss.call_count == 3
    assert history[0].total.item() == pytest.approx(9 / 5)
    assert history[0].reconstruction.item() == pytest.approx(9 / 5)
    assert history[0].kl.item() == 0.0


@pytest.mark.parametrize(
    "changes",
    [
        {"seed": -1},
        {"seed": 2**63},
        {"seed": True},
        {"epochs": 0},
        {"epochs": True},
        {"batch_size": 0},
        {"latent_dim": 0},
        {"learning_rate": 0.0},
        {"learning_rate": float("nan")},
        {"sigma": 0.0},
    ],
)
def test_invalid_training_configuration(changes: dict[str, object]) -> None:
    """Reject invalid seeds and optimizer/model settings without training."""
    config: dict[str, object] = {"seed": 12}
    config.update(changes)
    with pytest.raises(ValueError):
        train_vae(torch.zeros((2, 2)), **config)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "x",
    [
        torch.zeros((0, 2)),
        torch.zeros(2),
        torch.full((1, 2), float("nan")),
        torch.zeros((1, 2), dtype=torch.float64),
    ],
)
def test_invalid_training_batch(x: Tensor) -> None:
    """Reject empty, wrong-rank, nonfinite and wrong-dtype input."""
    with pytest.raises(ValueError):
        train_vae(x, seed=12)


def nonfinite_training_loss(
    x: Tensor,
    reconstruction: Tensor,
    mean: Tensor,
    log_variance: Tensor,
    sigma: float = 0.2,
) -> ELBOResult:
    """Return a deliberately nonfinite differentiable loss for failure isolation."""
    del x, mean, log_variance, sigma
    loss = reconstruction.sum() * float("nan")
    return ELBOResult(total=loss, reconstruction=loss, kl=loss)


def test_training_failure_preserves_global_rng() -> None:
    """Surface nonfinite training failure and preserve the external CPU RNG."""
    before = torch.random.get_rng_state().clone()
    with (
        patch(
            "cbs_synth.models.vae.negative_elbo", side_effect=nonfinite_training_loss
        ),
        pytest.raises(ArithmeticError),
    ):
        train_vae(torch.zeros((2, 2)), seed=12, epochs=1)
    assert torch.equal(torch.random.get_rng_state(), before)


def disconnected_training_loss(
    x: Tensor,
    reconstruction: Tensor,
    mean: Tensor,
    log_variance: Tensor,
    sigma: float = 0.2,
) -> ELBOResult:
    """Return a differentiable scalar disconnected from all model parameters."""
    del x, reconstruction, mean, log_variance, sigma
    value = torch.ones((), requires_grad=True)
    return ELBOResult(total=value, reconstruction=value, kl=value)


def corrupt_adam_step(optimizer: torch.optim.Adam) -> None:
    """Inject an infinite parameter after the optimizer update boundary."""
    with torch.no_grad():
        optimizer.param_groups[0]["params"][0].fill_(float("inf"))


def test_missing_gradient_and_bad_step_raise() -> None:
    """Reject disconnected gradients and parameters corrupted by an optimizer step."""
    x = torch.zeros((2, 2))
    with (
        patch(
            "cbs_synth.models.vae.negative_elbo", side_effect=disconnected_training_loss
        ),
        pytest.raises(ArithmeticError, match="gradient"),
    ):
        train_vae(x, seed=12, epochs=1)
    with (
        patch.object(torch.optim.Adam, "step", corrupt_adam_step),
        pytest.raises(ArithmeticError, match="parameter"),
    ):
        train_vae(x, seed=12, epochs=1)


def test_training_rejects_overflowed_adam_state() -> None:
    """Reject a finite-loss update when Adam second moments overflow."""
    x = torch.tensor([[-1.0], [1.0]])
    with pytest.raises(ArithmeticError):
        train_vae(x, seed=4300, epochs=1, sigma=1e-12)


def test_training_rejects_seed_above_unsigned_32_bit() -> None:
    """Reject a seed whose high bits collide in the CPU random generator."""
    with pytest.raises(ValueError):
        train_vae(torch.zeros((1, 1)), seed=2**32, epochs=1)


def test_adam_scalar_overflow_raises_arithmetic_error() -> None:
    """Convert the known Adam scalar overflow into an explicit arithmetic failure."""
    with pytest.raises(ArithmeticError):
        train_vae(
            torch.tensor([[-1.0], [1.0]]), seed=4300, epochs=1, learning_rate=1e38
        )


def test_unrelated_optimizer_runtime_error_propagates() -> None:
    """Do not reclassify unrelated optimizer runtime failures as arithmetic errors."""
    with (
        patch.object(
            torch.optim.Adam, "step", side_effect=RuntimeError("unrelated failure")
        ),
        pytest.raises(RuntimeError, match="unrelated failure"),
    ):
        train_vae(torch.zeros((2, 2)), seed=12, epochs=1)
