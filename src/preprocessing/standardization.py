"""Training-only standardization for continuous Gaussian VAE features."""

import math
from dataclasses import dataclass
from statistics import mean, pstdev
from typing import Self

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from .binning import numeric_values


@dataclass(frozen=True, repr=False)
class Standardizer:
    """Ordered training means and population standard deviations in original units."""

    columns: tuple[str, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]

    def __post_init__(self) -> None:
        """Require aligned finite Python float tuples or raise ValueError. Return nothing."""
        if (
            not all(
                isinstance(v, tuple) for v in (self.columns, self.means, self.scales)
            )
            or not self.columns
            or any(not isinstance(c, str) or not c.strip() for c in self.columns)
            or len(set(self.columns)) != len(self.columns)
            or len(self.columns) != len(self.means)
            or len(self.columns) != len(self.scales)
            or any(type(v) is not float for v in self.means + self.scales)
            or not all(math.isfinite(m) for m in self.means)
            or not all(math.isfinite(s) and s > 0 for s in self.scales)
        ):
            raise ValueError("Invalid columns or fitted standardization parameters")

    @classmethod
    def fit(cls, frame: pd.DataFrame) -> Self:
        """Fit float64 means and population SDs (ddof=0) to training rows only.

        Reject non-real dtypes with TypeError and empty, nonfinite, constant,
        imprecise integer or ambiguously named training data with ValueError.
        Before downcasting, require training mean zero and population SD one
        within one float32 epsilon in standardized units (model precision).
        Raise ArithmeticError if float64 rounding prevents this.
        """
        if frame.empty or not frame.columns.is_unique:
            raise ValueError("Expected nonempty training data with unique columns")
        means, scales = [], []
        for values in (numeric_values(s) for _, s in frame.items()):
            center, scale = mean(values), pstdev(values)
            if scale == 0:
                if min(values) == max(values):
                    raise ValueError("Expected nonconstant features")
                raise ArithmeticError("Training SD underflow")
            with np.errstate(over="raise", invalid="raise"):
                z = (np.asarray(values) - center) / scale
                tolerance = np.finfo(np.float32).eps
                if abs(z.mean()) > tolerance or abs(z.std(ddof=0) - 1) > tolerance:
                    raise ArithmeticError("Insufficient precision for standardization")
            means.append(center)
            scales.append(scale)
        return cls(tuple(frame.columns), tuple(means), tuple(scales))

    def transform(self, frame: pd.DataFrame) -> Tensor:
        """Return standardized rows in order as a CPU float32 matrix, dropping index.

        Require the fitted column order and the same numeric rules as fit.
        Invalid schema raises ValueError. Float32 rounding is approximate.
        Raise ArithmeticError on overflow.
        """
        if not frame.columns.equals(pd.Index(self.columns)):
            raise ValueError("Expected the fitted columns in order")
        values = np.array(
            [numeric_values(s) for _, s in frame.items()], dtype=np.float64
        ).T
        with np.errstate(over="raise", invalid="raise"):
            standardized = (values - self.means) / self.scales
            return torch.from_numpy(standardized.astype(np.float32))

    def inverse_transform(self, samples: Tensor) -> pd.DataFrame:
        """Restore original units without clipping or rounding to integer values.

        Require finite CPU float32 rows in fitted order, including zero rows,
        or raise ValueError. Return detached float64 columns with a fresh
        RangeIndex. Overflow raises ArithmeticError.
        """
        if (
            not isinstance(samples, Tensor)
            or samples.device.type != "cpu"
            or samples.dtype != torch.float32
            or samples.ndim != 2
            or samples.shape[1] != len(self.columns)
            or not torch.isfinite(samples).all()
        ):
            raise ValueError("Expected finite CPU float32 rows of fitted width")
        with np.errstate(over="raise", invalid="raise"):
            restored = samples.detach().double().numpy() * self.scales + self.means
        return pd.DataFrame(restored, columns=list(self.columns))
