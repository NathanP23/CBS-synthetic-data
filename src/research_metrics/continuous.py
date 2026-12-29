"""Empirical summaries of continuous features in their original units."""

import statistics

import numpy as np
import pandas as pd
from cbs_synth.preprocessing.binning import numeric_values


def continuous_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Return one row per numeric feature in column order without changing frame.

    Mean, population std and linear 5th/50th/95th percentiles use source units,
    variance uses squared units. All moments divide by n (ddof=0). Skewness
    and excess kurtosis are uncorrected means of standardized powers 3 and 4
    (subtract 3 for excess), both undefined (NaN) for constant features.
    tail_warning flags n * 0.05 < 1, not a guarantee of stability otherwise.

    Raise TypeError for non-frames or non-real dtypes, ValueError for empty
    inputs, invalid names, missing/nonfinite values or lossy integer conversion,
    and ArithmeticError if a nonzero variance cannot be represented in float64.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected a DataFrame")
    if (
        frame.empty
        or not frame.columns.is_unique
        or any(not isinstance(name, str) or not name.strip() for name in frame.columns)
    ):
        raise ValueError("Expected data with unique, nonblank feature names")

    rows = []
    for name, series in frame.items():
        values = numeric_values(series)
        mean = statistics.mean(values)
        variance = statistics.pvariance(values)
        std = statistics.pstdev(values)
        constant = min(values) == max(values)
        skewness = excess = np.nan
        if not constant:
            if variance == 0:
                raise ArithmeticError("Nonzero variance underflows float64")
            # Remove the residual offset when the exact mean lies between floats.
            z = (np.asarray(values) - mean) / std
            z -= z.mean()
            skewness = float(np.mean(z**3))
            excess = float(np.mean(z**4)) - 3
        q05, q50, q95 = np.quantile(values, [0.05, 0.5, 0.95], method="linear")
        rows.append(
            {
                "feature": name,
                "count": len(values),
                "mean": mean,
                "variance": variance,
                "std": std,
                "skewness": skewness,
                "excess_kurtosis": excess,
                "q05": q05,
                "q50": q50,
                "q95": q95,
                "constant": constant,
                "tail_warning": len(values) < 20,
            }
        )
    return pd.DataFrame(rows).set_index("feature")
