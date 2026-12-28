"""Neural components for a continuous Gaussian VAE on standardized tables."""

import torch
from torch import Tensor, nn


def check_batch(values: Tensor, width: int) -> None:
    """Require finite CPU float32 rows of the given width or raise ValueError.

    Return nothing. Empty batches and implicit broadcasting are unsupported.
    """
    if (
        not isinstance(values, Tensor)
        or values.device.type != "cpu"
        or values.dtype != torch.float32
        or values.ndim != 2
        or values.shape[0] == 0
        or values.shape[1] != width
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
