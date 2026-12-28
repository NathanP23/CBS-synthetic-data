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


def cpu_generator(seed: int) -> torch.Generator:
    """Return a local CPU stream or raise ValueError for a non-uint32 seed."""
    # Torch 2.2.2 CPU repeats streams for seeds differing by 2**32.
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Expected an unsigned 32-bit seed")
    return torch.Generator(device="cpu").manual_seed(seed)


def decoder_scale(sigma: float) -> float:
    """Return a Gaussian standard deviation or reject invalid float32 scales."""
    limits = torch.finfo(torch.float32)
    if type(sigma) not in (int, float) or not limits.tiny <= sigma <= limits.max:
        raise ValueError("Decoder standard deviation must be a positive normal float32")

    return float(sigma)


class GaussianVAE(nn.Module):
    """Encode standardized observations and decode latent draws to feature means."""

    def __init__(
        self, features: int, latent_dim: int = 2, *, sigma: float = 0.2
    ) -> None:
        """Initialize CPU layers using the current Torch RNG and return nothing.

        Require positive integer widths and a positive normal float32 decoder
        standard deviation in standardized units. Invalid values raise ValueError.
        Save sigma separately from the parameter state dictionary.
        """
        super().__init__()
        if any(type(size) is not int or size < 1 for size in (features, latent_dim)):
            raise ValueError("Feature and latent dimensions must be positive integers")
        self.sigma = decoder_scale(sigma)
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

    @torch.no_grad()
    def sample_prior(self, row_count: int, *, seed: int) -> Tensor:
        """Draw standardized CPU float32 rows of shape (row_count, features).

        Draw fresh standard normal latent vectors, then independent Gaussian
        observation noise at the training scale. Use a separate sampling seed.
        No encoding, inverse scaling, clipping or global RNG changes. Replay
        assumes the same weights, scale, row count, seed and CPU environment.
        Invalid counts or seeds raise ValueError and nonfinite draws raise
        ArithmeticError. Zero rows return an empty matrix.
        """
        if type(row_count) is not int or row_count < 0:
            raise ValueError("Row count must be a nonnegative integer")
        generator = cpu_generator(seed)
        if row_count == 0:
            return torch.empty((0, self.features), device="cpu", dtype=torch.float32)
        z = torch.randn(
            (row_count, self.latent_dim),
            generator=generator,
            device="cpu",
            dtype=torch.float32,
        )
        means = self.decode(z)
        noise = torch.randn(
            means.shape, generator=generator, device="cpu", dtype=torch.float32
        )
        samples = means + self.sigma * noise
        if not torch.isfinite(samples).all():
            raise ArithmeticError("Nonfinite Gaussian sample")
        return samples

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
    scale = decoder_scale(sigma)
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


def train_vae(
    x: Tensor,
    *,
    seed: int,
    epochs: int = 50,
    learning_rate: float = 0.001,
    latent_dim: int = 2,
    batch_size: int = 64,
    sigma: float = 0.2,
) -> tuple[GaussianVAE, list[ELBOResult]]:
    """Fit a fresh CPU VAE to standardized float32 rows and return model and history.

    Use an unsigned 32-bit training seed for initialization, shuffling
    and posterior draws. Adam uses a positive normal float32 learning rate.
    Epoch count, latent width and batch size are positive integers. Decoder
    scale sigma is in standardized units. Each epoch records detached float64
    means of pre-update losses in nats per row, including the final short batch.
    Preserve input gradients and restore the caller's CPU RNG after initialization.
    Invalid inputs raise ValueError and numerical failures raise ArithmeticError.
    """
    check_batch(x)
    generator = cpu_generator(seed)
    if any(type(size) is not int or size < 1 for size in (epochs, batch_size)):
        raise ValueError("Epochs and batch size must be positive integers")
    limits = torch.finfo(torch.float32)
    if (
        type(learning_rate) not in (int, float)
        or not limits.tiny <= learning_rate <= limits.max
    ):
        raise ValueError("Learning rate must be a positive normal float32")

    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(generator.get_state())
        model = GaussianVAE(x.shape[1], latent_dim, sigma=sigma)
        generator.set_state(torch.get_rng_state())

    optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate))
    history = []
    data = x.detach()
    for _ in range(epochs):
        totals = torch.zeros(3, dtype=torch.float64, device="cpu")
        order = torch.randperm(len(data), generator=generator, device="cpu")
        for indices in order.split(min(batch_size, len(data))):
            batch = data[indices]
            noise = torch.randn(
                (len(batch), latent_dim),
                generator=generator,
                dtype=data.dtype,
                device="cpu",
            )
            optimizer.zero_grad(set_to_none=True)
            loss = negative_elbo(batch, *model(batch, noise), sigma=model.sigma)
            loss.total.backward()
            if any(
                p.grad is None or not torch.isfinite(p.grad).all()
                for p in model.parameters()
            ):
                raise ArithmeticError("Missing or nonfinite VAE gradient")
            try:
                optimizer.step()
            except RuntimeError as error:
                # PyTorch 2.2 reports scalar conversion overflow as RuntimeError.
                if "cannot be converted to type float without overflow" not in str(
                    error
                ):
                    raise
                raise ArithmeticError("Adam update exceeds float32 range") from error
            if any(not torch.isfinite(p).all() for p in model.parameters()):
                raise ArithmeticError("Nonfinite VAE parameter after Adam update")
            if any(
                not torch.isfinite(value).all()
                for state in optimizer.state.values()
                for value in state.values()
                if isinstance(value, Tensor)
            ):
                raise ArithmeticError("Nonfinite Adam state")
            terms = torch.stack((loss.total, loss.reconstruction, loss.kl))
            totals += terms.detach().double() * len(batch)
        history.append(ELBOResult(*torch.unbind(totals / len(data))))
    optimizer.zero_grad(set_to_none=True)
    return model, history
