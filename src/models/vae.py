"""Neural components for a continuous Gaussian VAE on standardized tables."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn


def check_batch(values: Tensor, width: int | None = None) -> None:
    """Require finite CPU float32 rows of optional fixed width or raise ValueError.

    Return nothing. Empty batches and implicit broadcasting are unsupported.
    """
    if (
        not isinstance(values, Tensor)
        or values.device.type != "cpu"
        or values.dtype != torch.float32
        or values.ndim != 2
        or values.shape[0] == 0
        or values.shape[1] == 0
        or (width is not None and values.shape[1] != width)
        or not torch.isfinite(values).all()
    ):
        raise ValueError(
            "Expected a nonempty finite CPU float32 batch of matching width"
        )


class GaussianVAE(nn.Module):
    """Encode standardized observations and decode latent draws to feature means."""

    def __init__(self, features: int, latent_dim: int = 2) -> None:
        """Initialize CPU layers using the current Torch RNG and return nothing.

        Both feature and latent widths must be positive integers or raise ValueError.
        """
        super().__init__()
        if any(type(size) is not int or size < 1 for size in (features, latent_dim)):
            raise ValueError("Feature and latent dimensions must be positive integers")
        self.features = features
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(features, 32, device="cpu", dtype=torch.float32), nn.ReLU()
        )
        self.mean = nn.Linear(32, latent_dim, device="cpu", dtype=torch.float32)
        self.log_variance = nn.Linear(32, latent_dim, device="cpu", dtype=torch.float32)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32, device="cpu", dtype=torch.float32),
            nn.ReLU(),
            nn.Linear(32, features, device="cpu", dtype=torch.float32),
        )

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Return posterior means and log variances of shape (rows, latent_dim).

        Invalid standardized feature batches raise ValueError. Nonfinite network
        outputs raise ArithmeticError.
        """
        check_batch(x, self.features)
        hidden = self.encoder(x)
        mean = self.mean(hidden)
        log_variance = self.log_variance(hidden)
        if not torch.isfinite(mean).all() or not torch.isfinite(log_variance).all():
            raise ArithmeticError("Nonfinite posterior parameters")
        return mean, log_variance

    def decode(self, z: Tensor) -> Tensor:
        """Return standardized Gaussian means of shape (rows, features).

        Invalid latent batches raise ValueError. Nonfinite means raise ArithmeticError.
        """
        check_batch(z, self.latent_dim)
        prediction = self.decoder(z)
        if not torch.isfinite(prediction).all():
            raise ArithmeticError("Nonfinite decoder means")
        return prediction

    def forward(self, x: Tensor, noise: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return reconstruction means, posterior means and posterior log variances.

        Supply standardized feature rows and one standard normal noise vector
        per row of shape (rows, latent_dim). Invalid batches raise ValueError.
        Unrepresentable scales or nonfinite outputs raise ArithmeticError.
        """
        mean, log_variance = self.encode(x)
        check_batch(noise, self.latent_dim)
        if noise.shape != mean.shape:
            raise ValueError("Noise must match the posterior batch")
        scale = torch.exp(0.5 * log_variance)
        z = mean + scale * noise
        if (scale == 0).any() or not torch.isfinite(z).all():
            raise ArithmeticError("Invalid posterior scale or latent draw")
        return self.decode(z), mean, log_variance


@dataclass(frozen=True)
class ELBOResult:
    """Differentiable scalar losses in nats per standardized record."""

    total: Tensor
    reconstruction: Tensor
    kl: Tensor


def negative_elbo(
    x: Tensor,
    reconstruction: Tensor,
    mean: Tensor,
    log_variance: Tensor,
    sigma: float = 0.2,
) -> ELBOResult:
    """Estimate negative ELBO with one posterior draw per standardized record.

    Supply (rows, features) observations and decoder means, plus (rows, latent)
    posterior means and log variances. All batches must be finite CPU float32.
    The Gaussian likelihood uses fixed standard deviation sigma in standardized
    units. Require the normal float32 range to avoid subnormal scale rounding.
    Sum dimensions and average rows. Return the full Gaussian negative
    log density (possibly negative), analytic KL to N(0,I), and their sum
    with unit KL weight. Invalid inputs raise ValueError and nonfinite losses
    raise ArithmeticError. No sampling or input mutation occurs here.
    """
    for batch in (x, reconstruction, mean, log_variance):
        check_batch(batch)
    if (
        x.shape != reconstruction.shape
        or mean.shape != log_variance.shape
        or x.shape[0] != mean.shape[0]
    ):
        raise ValueError("Observation and posterior batches must align exactly")
    limits = torch.finfo(torch.float32)
    if type(sigma) not in (int, float) or not limits.tiny <= sigma <= limits.max:
        raise ValueError("Decoder standard deviation must be a positive normal float32")

    scale = float(sigma)
    residual = (x - reconstruction) / scale
    normalizer = math.log(scale) + 0.5 * math.log(2 * math.pi)
    nll = (0.5 * residual.square() + normalizer).sum(dim=1).mean()
    # Evaluate the cancellation-prone variance term in double precision near zero.
    v = log_variance.double()
    variance_cost = (torch.expm1(v) - v).float()
    kl = 0.5 * (mean.square() + variance_cost).sum(dim=1).mean()
    total = nll + kl
    if not torch.isfinite(total):
        raise ArithmeticError("Nonfinite negative ELBO")
    return ELBOResult(total, nll, kl)
