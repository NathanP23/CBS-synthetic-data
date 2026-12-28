"""Shape, reparameterization and error checks for a Gaussian VAE."""

import math

import pytest
import torch
from cbs_synth.models.vae import GaussianVAE


@pytest.mark.parametrize("batch", [1, 4])
def test_shapes_reparameterization_and_gradients(batch: int) -> None:
    """Use explicit noise to verify forward outputs and finite CPU gradients."""
    model = GaussianVAE(features=3, latent_dim=2)
    x = torch.tensor([[0.25, -0.5, 1.0]] * batch, dtype=torch.float32)
    noise = torch.tensor([[0.5, -1.0]] * batch, dtype=torch.float32)
    original = x.clone()
    mean, log_variance = model.encode(x)
    expected = model.decode(mean + torch.exp(0.5 * log_variance) * noise)
    reconstruction, actual_mean, actual_log_variance = model(x, noise)
    assert mean.shape == log_variance.shape == (batch, 2)
    assert reconstruction.shape == (batch, 3)
    assert reconstruction.dtype == torch.float32 and reconstruction.device.type == "cpu"
    torch.testing.assert_close(actual_mean, mean)
    torch.testing.assert_close(actual_log_variance, log_variance)
    torch.testing.assert_close(reconstruction, expected)
    torch.testing.assert_close(x, original)
    reconstruction.square().sum().backward()
    gradients = [parameter.grad for parameter in model.parameters()]
    assert all(
        gradient is not None and torch.isfinite(gradient).all()
        for gradient in gradients
    )
    assert any(
        gradient is not None and torch.count_nonzero(gradient) > 0
        for gradient in gradients
    )


@pytest.mark.parametrize(
    "features,latent", [(0, 2), (-1, 2), (True, 2), (3, 0), (3, -1), (3, True)]
)
def test_invalid_dimensions(features: int, latent: int) -> None:
    """Reject nonpositive or boolean model dimensions."""
    with pytest.raises(ValueError):
        GaussianVAE(features=features, latent_dim=latent)


@pytest.mark.parametrize("shape", [(0, 3), (3,), (2, 4)])
def test_invalid_encoder_shapes(shape: tuple[int, ...]) -> None:
    """Reject empty, nonmatrix and wrong-width encoder inputs."""
    with pytest.raises(ValueError):
        GaussianVAE(3).encode(torch.zeros(shape))


@pytest.mark.parametrize("shape", [(0, 2), (2,), (2, 3)])
def test_invalid_decoder_shapes(shape: tuple[int, ...]) -> None:
    """Reject empty, nonmatrix and wrong-width latent inputs."""
    with pytest.raises(ValueError):
        GaussianVAE(3).decode(torch.zeros(shape))


@pytest.mark.parametrize("shape", [(1, 2), (2, 1), (2,), (0, 2)])
def test_invalid_noise_shapes(shape: tuple[int, ...]) -> None:
    """Reject noise that does not match the input batch and latent width."""
    with pytest.raises(ValueError):
        GaussianVAE(3)(torch.zeros((2, 3)), torch.zeros(shape))


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_inputs_and_outputs(value: float) -> None:
    """Reject nonfinite input and surface nonfinite network outputs."""
    model = GaussianVAE(3)
    with pytest.raises(ValueError):
        model.encode(torch.full((1, 3), value))
    with torch.no_grad():
        model.mean.bias.fill_(value)
    with pytest.raises(ArithmeticError):
        model.encode(torch.zeros((1, 3)))


def test_known_scale_and_reconstruction_gradients() -> None:
    """Verify scale 2 from log(4), and reconstruction gradients to both heads."""
    with torch.random.fork_rng():
        torch.manual_seed(14)
        model = GaussianVAE(3, latent_dim=4)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.1)
        model.mean.weight.zero_()
        model.mean.bias.fill_(0.5)
        model.log_variance.weight.zero_()
        model.log_variance.bias.fill_(math.log(4))
    x = torch.ones((1, 3))
    noise = torch.ones((1, 4))
    reconstruction, mean, log_variance = model(x, noise)
    assert mean.shape == log_variance.shape == (1, 4)
    torch.testing.assert_close(reconstruction, model.decode(torch.full((1, 4), 2.5)))
    reconstruction.sum().backward()
    for head in (model.mean, model.log_variance):
        gradient = head.bias.grad
        assert gradient is not None
        assert torch.isfinite(gradient).all() and torch.count_nonzero(gradient) > 0
    decoder_gradients = [parameter.grad for parameter in model.decoder.parameters()]
    assert all(
        gradient is not None and torch.isfinite(gradient).all()
        for gradient in decoder_gradients
    )
    assert any(
        gradient is not None and torch.count_nonzero(gradient) > 0
        for gradient in decoder_gradients
    )


@pytest.mark.parametrize("value", [-1000.0, 1000.0])
def test_unrepresentable_posterior_scale_raises(value: float) -> None:
    """Surface float32 scale underflow or overflow as an arithmetic failure."""
    model = GaussianVAE(3)
    with torch.no_grad():
        model.log_variance.weight.zero_()
        model.log_variance.bias.fill_(value)
    with pytest.raises(ArithmeticError):
        model(torch.zeros((1, 3)), torch.ones((1, 2)))


def test_decoder_nonfinite_output_and_wrong_dtype() -> None:
    """Reject float64 batches and signal a nonfinite decoder prediction."""
    model = GaussianVAE(3)
    with pytest.raises(ValueError):
        model.encode(torch.zeros((1, 3), dtype=torch.float64))
    with pytest.raises(ValueError):
        model.decode(torch.zeros((1, 2), dtype=torch.float64))
    with torch.no_grad():
        output_layer = model.decoder[-1]
        assert isinstance(output_layer, torch.nn.Linear)
        output_layer.bias.fill_(float("inf"))
    with pytest.raises(ArithmeticError):
        model.decode(torch.zeros((1, 2)))
