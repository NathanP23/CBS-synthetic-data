"""Tests for seeded Gaussian VAE prior sampling in standardized units."""

from unittest.mock import patch

import pytest
import torch
from cbs_synth.models.vae import GaussianVAE, train_vae


def test_prior_sampling_matches_independent_generator_draws() -> None:
    """Draw latent then observation noise and preserve model and external RNG."""
    with torch.random.fork_rng():
        torch.manual_seed(44)
        model = GaussianVAE(3, latent_dim=2, sigma=0.5)
    parameters = [value.detach().clone() for value in model.parameters()]
    before = torch.random.get_rng_state().clone()
    generator = torch.Generator(device="cpu").manual_seed(17)
    latent = torch.randn((5, 2), generator=generator)
    observation_noise = torch.randn((5, 3), generator=generator)
    with torch.no_grad():
        expected = model.decode(latent) + 0.5 * observation_noise
    with patch.object(model, "encode", side_effect=AssertionError("encoder used")):
        actual = model.sample_prior(5, seed=17)
    assert actual.shape == (5, 3) and actual.dtype == torch.float32
    assert actual.device.type == "cpu" and not actual.requires_grad
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(model.sample_prior(5, seed=17), actual, rtol=0, atol=0)
    assert not torch.equal(model.sample_prior(5, seed=18), actual)
    assert torch.equal(torch.random.get_rng_state(), before)
    for old, new in zip(parameters, model.parameters(), strict=True):
        torch.testing.assert_close(old, new, rtol=0, atol=0)
    empty = model.sample_prior(0, seed=17)
    assert empty.shape == (0, 3) and empty.dtype == torch.float32
    assert empty.device.type == "cpu" and not empty.requires_grad
    assert torch.equal(torch.random.get_rng_state(), before)


def test_training_retains_decoder_sigma() -> None:
    """Preserve nondefault observation scale on the fitted model."""
    model, _ = train_vae(torch.zeros((2, 2)), seed=9, epochs=1, sigma=0.7)
    assert model.sigma == pytest.approx(0.7)


@pytest.mark.parametrize("count", [-1, True, 1.5])
def test_invalid_row_count(count: object) -> None:
    """Reject negative, boolean or nonintegral output row counts."""
    with pytest.raises(ValueError):
        GaussianVAE(2).sample_prior(count, seed=1)  # type: ignore[arg-type]


@pytest.mark.parametrize("seed", [-1, 2**32, True, 1.5])
def test_invalid_sampling_seed(seed: object) -> None:
    """Reject seeds outside the supported unsigned 32-bit integer domain."""
    with pytest.raises(ValueError):
        GaussianVAE(2).sample_prior(1, seed=seed)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "sigma", [0, -1, True, float("nan"), float("inf"), 1e-60, 1e40]
)
def test_invalid_model_sigma(sigma: float) -> None:
    """Reject invalid or nonrepresentable decoder standard deviations."""
    with pytest.raises(ValueError):
        GaussianVAE(2, sigma=sigma)


def test_nonfinite_sample_is_rejected() -> None:
    """Surface observation overflow rather than returning a nonfinite sample."""
    model = GaussianVAE(2, sigma=float(torch.finfo(torch.float32).max))
    with torch.no_grad():
        output = model.decoder[-1]
        assert isinstance(output, torch.nn.Linear)
        output.weight.zero_()
        output.bias.fill_(float(torch.finfo(torch.float32).max))
    with pytest.raises(ArithmeticError):
        model.sample_prior(20, seed=17)
