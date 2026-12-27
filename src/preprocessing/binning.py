"""Fit equal-width categorical bins on training data alone.

Edges are float64 approximations in the source units. Intervals are left-closed
and right-open except for the final interval, which includes its right edge.
Constant columns have one bin. Values outside fitted edges are rejected.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from itertools import pairwise
from typing import Self, cast

import pandas as pd
from pandas.api.types import is_bool_dtype, is_integer_dtype, is_numeric_dtype


def numeric_values(series: pd.Series) -> list[float]:
    """Convert real numeric values to finite floats, rejecting lossy integers."""
    if (
        not is_numeric_dtype(series.dtype)
        or is_bool_dtype(series.dtype)
        or series.dtype.kind == "c"
    ):
        raise TypeError("selected columns must be real numeric values")
    values: list[float] = []
    for value in series:
        if pd.isna(value):
            raise ValueError("selected columns must be finite")
        converted = float(value)
        if not math.isfinite(converted):
            raise ValueError("selected columns must be finite")
        if is_integer_dtype(series.dtype) and int(value) != converted:
            raise ValueError("integer value loses precision in float64")
        values.append(converted)
    return values


def equal_width_edges(low: float, high: float, count: int) -> tuple[float, ...]:
    """Calculate distinct float edges in source units or reject precision loss."""
    width = high - low
    if not math.isfinite(width):
        raise ValueError("bin edges cannot be represented distinctly")
    edges = tuple(low + width * (index / count) for index in range(count)) + (high,)
    if any(not math.isfinite(edge) for edge in edges) or any(
        left >= right for left, right in pairwise(edges)
    ):
        raise ValueError("bin edges cannot be represented distinctly")
    return edges


class EqualWidthBinner:
    """Fit and replay equal-width categorical groupings without inverse values."""

    def __init__(self, bin_count: int = 4) -> None:
        """Set the positive number of bins for nonconstant columns.

        Raises ValueError for nonpositive counts and TypeError for non-integers.
        """
        if isinstance(bin_count, bool) or not isinstance(bin_count, int):
            raise TypeError("bin_count must be an integer")
        if bin_count < 1:
            raise ValueError("bin_count must be positive")
        self.bin_count = bin_count
        self.edges: dict[str, tuple[float, ...]] | None = None

    def fit(self, training: pd.DataFrame, columns: tuple[str, ...]) -> Self:
        """Fit selected numeric columns using only training rows and return self.

        Columns must be a nonempty unique tuple of names. Empty, nonfinite,
        nonnumeric, or numerically degenerate training data raise an error.
        The input frame is not modified.
        """
        if not isinstance(training, pd.DataFrame):
            raise TypeError("training must be a DataFrame")
        if not isinstance(columns, tuple) or any(
            not isinstance(c, str) for c in columns
        ):
            raise TypeError("columns must be a tuple of strings")
        if not columns or len(set(columns)) != len(columns):
            raise ValueError("columns must be nonempty and unique")
        if not training.columns.is_unique or training.empty:
            raise ValueError("training must have unique columns and at least one row")
        edges: dict[str, tuple[float, ...]] = {}
        for column in columns:
            if column not in training.columns:
                raise ValueError("selected column is missing")
            values = numeric_values(cast(pd.Series, training[column]))
            low, high = min(values), max(values)
            if low == high:
                edges[column] = (low, high)
            else:
                edges[column] = equal_width_edges(low, high, self.bin_count)
        self.edges = edges
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return a copy with selected columns replaced by string bin labels.

        Values must be finite real numbers within the fitted range. Missing or
        duplicate columns, unfitted state, and out-of-range values raise errors.
        """
        if self.edges is None:
            raise ValueError("binner is not fitted")
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("frame must be a DataFrame")
        if not frame.columns.is_unique:
            raise ValueError("frame columns must be unique")
        result = frame.copy(deep=True)
        for column, edges in self.edges.items():
            if column not in frame.columns:
                raise ValueError("selected column is missing")
            values = numeric_values(cast(pd.Series, frame[column]))
            if any(value < edges[0] or value > edges[-1] for value in values):
                raise ValueError("selected values outside fitted range")
            labels = [f"bin_{bisect_right(edges[1:-1], value)}" for value in values]
            result[column] = pd.Series(labels, index=frame.index, dtype="string")
        return result

    def to_state(self) -> dict[str, object]:
        """Return JSON-compatible fitted edges and configuration; reject unfitted use."""
        if self.edges is None:
            raise ValueError("binner is not fitted")
        return {
            "bin_count": self.bin_count,
            "edges": {k: list(v) for k, v in self.edges.items()},
        }

    @classmethod
    def from_state(cls, state: object) -> Self:
        """Validate JSON-decoded state and return a fitted binner for replay.

        Reject malformed counts, names, nonfinite edges and inconsistent lengths.
        """
        if not isinstance(state, dict) or set(state) != {"bin_count", "edges"}:
            raise ValueError("invalid binner state")
        try:
            binner = cls(state["bin_count"])
        except (TypeError, ValueError) as error:
            raise ValueError("invalid bin count in state") from error
        raw = state["edges"]
        if not isinstance(raw, dict) or not raw:
            raise ValueError("state edges must be a nonempty mapping")
        edges: dict[str, tuple[float, ...]] = {}
        for name, values in raw.items():
            if not isinstance(name, str) or not isinstance(values, list):
                raise ValueError("invalid state column or edges")  # noqa: TRY004
            if any(
                isinstance(v, bool) or not isinstance(v, (int, float)) for v in values
            ):
                raise ValueError("edges must be real numbers")
            try:
                converted = tuple(float(v) for v in values)
            except OverflowError as error:
                raise ValueError("edges must be finite") from error
            if any(
                isinstance(original, int) and original != edge
                for original, edge in zip(values, converted)
            ):
                raise ValueError("integer edge loses precision in float64")
            if not all(math.isfinite(v) for v in converted):
                raise ValueError("edges must be finite")
            constant = len(converted) == 2 and converted[0] == converted[1]
            if not constant and (
                len(converted) != binner.bin_count + 1
                or any(a >= b for a, b in pairwise(converted))
            ):
                raise ValueError("inconsistent state edges")
            if not constant:
                expected = equal_width_edges(
                    converted[0], converted[-1], binner.bin_count
                )
                if expected != converted:
                    raise ValueError("state edges are not equal-width")
            edges[name] = converted
        binner.edges = edges
        return binner
