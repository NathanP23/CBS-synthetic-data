"""Known-answer checks for exact record-match counts."""

from typing import cast

import pandas as pd
import pytest
from cbs_synth.evaluation import count_exact_matches
from pandas.testing import assert_frame_equal


def test_exact_matches_count_synthetic_rows_once() -> None:
    """Count two matching synthetic rows despite duplicate source rows; no return value."""
    source = pd.DataFrame({"code": ["a", "a", "b"], "area": ["x", "x", "y"]})
    synthetic = pd.DataFrame({"code": ["a", "a", "c"], "area": ["x", "x", "z"]})
    original_source = source.copy(deep=True)
    original_synthetic = synthetic.copy(deep=True)
    result = count_exact_matches(source, synthetic)
    assert result.matching_rows == 2
    assert result.synthetic_rows == 3
    assert result.source_rows == 3
    assert_frame_equal(source, original_source)
    assert_frame_equal(synthetic, original_synthetic)


def test_exact_matches_with_empty_synthetic_table() -> None:
    """Return zero matches for an empty table with matching schema; no return value."""
    source = pd.DataFrame({"code": pd.Series(["a"], dtype="string")})
    synthetic = source.iloc[:0].copy()
    result = count_exact_matches(source, synthetic)
    assert result.matching_rows == 0
    assert result.synthetic_rows == 0


def test_exact_matches_distinguish_scalar_families() -> None:
    """Keep boolean and integer values distinct in object columns; no return value."""
    source = pd.DataFrame({"code": pd.Series([1], dtype=object)})
    synthetic = pd.DataFrame({"code": pd.Series([True], dtype=object)})
    assert count_exact_matches(source, synthetic).matching_rows == 0


def test_exact_matches_reject_mismatched_schema() -> None:
    """Reject changed order, types or duplicate headers; no return value."""
    source = pd.DataFrame({"a": [1], "b": [2]})
    with pytest.raises(ValueError, match="schema"):
        count_exact_matches(source, cast(pd.DataFrame, source[["b", "a"]]))
    with pytest.raises(ValueError, match="schema"):
        count_exact_matches(source, source.astype("float64"))
    with pytest.raises(ValueError):
        count_exact_matches(source, pd.DataFrame([[1, 2]], columns=["a", "a"]))


def test_exact_matches_reject_missing_or_nonfinite_records() -> None:
    """Reject missing and nonfinite values instead of reporting misleading matches; no return value."""
    source = pd.DataFrame({"a": [1.0]})
    with pytest.raises(ValueError):
        count_exact_matches(source, pd.DataFrame({"a": [float("nan")]}))
    with pytest.raises(ValueError):
        count_exact_matches(source, pd.DataFrame({"a": [float("inf")]}))


def test_exact_matches_reject_unsupported_values_even_when_empty() -> None:
    """Reject unsupported source values even for an empty synthetic table; no return value."""
    source = pd.DataFrame({"day": [pd.Timestamp("2020-01-01")]})
    with pytest.raises(ValueError, match="supported scalar"):
        count_exact_matches(source, source.iloc[:0].copy())


def test_exact_matches_require_dataframes() -> None:
    """Reject non-DataFrame inputs before attempting comparisons; no return value."""
    source = pd.DataFrame({"a": [1]})
    with pytest.raises(TypeError, match="DataFrames"):
        count_exact_matches(source, None)  # type: ignore[arg-type]
