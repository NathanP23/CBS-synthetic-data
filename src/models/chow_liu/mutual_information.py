"""Empirical mutual information for discrete features."""

import math
from collections import Counter

import pandas as pd
from cbs_synth.data import scalar_kind, validate_dataframe


def discrete_mutual_information(left: pd.Series, right: pd.Series) -> float:
    """Estimate pairwise mutual information in nats from aligned complete rows.

    left and right must be equally sized, nonempty discrete Series. Each column
    must use a single supported scalar family; null and nonfinite values are
    rejected. Only observed pairs contribute, with empirical frequencies and
    natural logarithms. No smoothing is applied. Raise ValueError for invalid
    input and ArithmeticError if rounding produces an invalid negative result.
    No input is modified and no files are read or written.
    """
    if not isinstance(left, pd.Series) or not isinstance(right, pd.Series):
        raise TypeError("Mutual information requires two Series")
    if len(left) == 0 or len(left) != len(right):
        raise ValueError("Series must be nonempty and have equal lengths")
    frame = pd.DataFrame(
        {"left": left.reset_index(drop=True), "right": right.reset_index(drop=True)}
    )
    checked = validate_dataframe(frame, {})
    for column in checked.columns:
        kinds = {scalar_kind(value) for value in checked[column].tolist()}
        if len(kinds) != 1 or None in kinds:
            raise ValueError(
                "Each discrete column must contain one supported scalar family"
            )
    left_values = checked["left"].tolist()
    right_values = checked["right"].tolist()
    left_counts = Counter(left_values)
    right_counts = Counter(right_values)
    pair_counts = Counter(zip(left_values, right_values, strict=True))
    count = len(checked)
    terms = []
    for (left_value, right_value), pair_count in pair_counts.items():
        denominator = left_counts[left_value] * right_counts[right_value]
        difference = count * pair_count - denominator
        terms.append((pair_count / count) * math.log1p(difference / denominator))
    information = math.fsum(terms)
    if not math.isfinite(information) or information < 0:
        raise ArithmeticError(
            "Mutual information calculation produced an invalid result"
        )
    return information
