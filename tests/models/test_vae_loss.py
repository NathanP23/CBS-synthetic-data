"""Known-answer tests for the continuous Gaussian negative ELBO."""

import math

import pytest
import torch
from cbs_synth.models.vae import negative_elbo


def test_known_loss_reduction_and_finite_gradients() -> None:
    """Check Gaussian constants, latent KL and row averaging on a hand fixture."""
    x = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    reconstruction = torch.zeros((2, 2), requires_grad=True)
    mean = torch.tensor([[1.0], [0.0]], requires_grad=True)
    log_variance = torch.zeros((2, 1), requires_grad=True)
    result = negative_elbo(x, reconstruction, mean, log_variance, sigma=1.0)
    assert result.reconstruction.ndim == result.kl.ndim == result.total.ndim == 0
    assert result.reconstruction.item() == pytest.approx(
        math.log(2 * math.pi) + 1.25, abs=1e-6
    )
    assert result.kl.item() == pytest.approx(0.25, abs=1e-6)
    assert result.total.item() == pytest.approx(math.log(2 * math.pi) + 1.5, abs=1e-6)
    result.total.backward()
    for tensor in (reconstruction, mean, log_variance):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()
    doubled = negative_elbo(
        x.repeat(2, 1),
        reconstruction.detach().repeat(2, 1),
        mean.detach().repeat(2, 1),
        log_variance.detach().repeat(2, 1),
        sigma=1.0,
    )
    assert doubled.total.item() == pytest.approx(result.total.item(), abs=1e-6)


def test_matching_prior_has_zero_kl_and_default_sigma() -> None:
    """Verify zero latent KL and fixed decoder likelihood at sigma 0.2."""
    result = negative_elbo(
        torch.zeros((1, 2)),
        torch.zeros((1, 2)),
        torch.zeros((1, 3)),
        torch.zeros((1, 3)),
    )
    assert result.kl.item() == pytest.approx(0.0, abs=1e-7)
    assert result.reconstruction.item() == pytest.approx(
        math.log(2 * math.pi * 0.2**2), abs=1e-6
    )


@pytest.mark.parametrize(
    "sigma", [0, -1, True, float("nan"), float("inf"), 1e40, 1e-60]
)
def test_invalid_sigma(sigma: float) -> None:
    """Reject nonpositive, boolean and nonfinite decoder standard deviations."""
    values = torch.zeros((1, 1))
    with pytest.raises(ValueError):
        negative_elbo(values, values, values, values, sigma=sigma)


@pytest.mark.parametrize("case", ["empty", "width", "rows", "rank", "dtype", "nan"])
def test_invalid_tensor_inputs(case: str) -> None:
    """Reject mismatched shapes, broadcasting, non-float32 and nonfinite inputs."""
    x = torch.zeros((2, 2))
    reconstruction = torch.zeros((2, 2))
    mean = torch.zeros((2, 1))
    log_variance = torch.zeros((2, 1))
    if case == "empty":
        x, reconstruction, mean, log_variance = (
            torch.zeros((0, 2)),
            torch.zeros((0, 2)),
            torch.zeros((0, 1)),
            torch.zeros((0, 1)),
        )
    elif case == "width":
        reconstruction = torch.zeros((2, 1))
    elif case == "rows":
        mean, log_variance = torch.zeros((1, 1)), torch.zeros((1, 1))
    elif case == "rank":
        mean = torch.zeros(2)
    elif case == "dtype":
        x = x.double()
    else:
        x[0, 0] = float("nan")
    with pytest.raises(ValueError):
        negative_elbo(x, reconstruction, mean, log_variance)


def test_finite_inputs_with_unrepresentable_loss_raise() -> None:
    """Raise on overflow in the latent KL instead of returning infinity."""
    values = torch.zeros((1, 1))
    with pytest.raises(ArithmeticError):
        negative_elbo(values, values, values, torch.full((1, 1), 1000.0))


def test_known_nonunit_scale_and_derivatives() -> None:
    """Verify a hand-computed Gaussian NLL, KL and reconstruction/logvar gradients."""
    x = torch.ones((1, 1))
    reconstruction = torch.zeros((1, 1), requires_grad=True)
    mean = torch.zeros((1, 1), requires_grad=True)
    log_variance = torch.full((1, 1), math.log(4), requires_grad=True)
    result = negative_elbo(x, reconstruction, mean, log_variance, sigma=0.5)
    assert result.reconstruction.item() == pytest.approx(
        2 + 0.5 * math.log(2 * math.pi * 0.25), abs=1e-6
    )
    assert result.kl.item() == pytest.approx(0.5 * (3 - math.log(4)), abs=1e-6)
    result.total.backward()
    assert (
        reconstruction.grad is not None
        and reconstruction.grad.item() == pytest.approx(-4.0)
    )
    assert log_variance.grad is not None and log_variance.grad.item() == pytest.approx(
        1.5
    )
    assert mean.grad is not None and mean.grad.item() == pytest.approx(0.0)


def test_tiny_log_variance_and_zero_width() -> None:
    """Retain small positive KL and reject featureless tensors."""
    values = torch.zeros((1, 1))
    result = negative_elbo(values, values, values, torch.full((1, 1), 1e-8))
    assert result.kl.item() == pytest.approx(2.5e-17, abs=1e-22)
    with pytest.raises(ValueError):
        negative_elbo(torch.zeros((1, 0)), torch.zeros((1, 0)), values, values)


def test_large_integer_sigma_matches_equivalent_float() -> None:
    """Accept an in-range integer sigma larger than int64 without conversion failure."""
    values = torch.zeros((1, 1))
    integer = negative_elbo(values, values, values, values, sigma=2**65)
    floating = negative_elbo(values, values, values, values, sigma=float(2**65))
    assert integer.total.item() == pytest.approx(floating.total.item(), abs=1e-6)
    assert integer.reconstruction.item() == pytest.approx(
        math.log(2**65) + 0.5 * math.log(2 * math.pi), abs=1e-5
    )
