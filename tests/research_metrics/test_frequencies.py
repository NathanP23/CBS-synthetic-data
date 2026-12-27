"""Independently calculated discrete frequency comparison checks."""

import pandas as pd
import pytest
from cbs_synth.research_metrics import aligned_frequencies
from pandas.testing import assert_frame_equal


def test_aligned_joint_and_marginal_counts() -> None:
    """Count observed joint cells even when both margins are identical; no return."""
    source = pd.DataFrame({"a": [0, 0, 1, 1], "b": [0, 0, 1, 1]})
    generated = pd.DataFrame({"a": [0, 0, 1, 1], "b": [1, 1, 0, 0]})
    before = source.copy(deep=True)
    marginal = aligned_frequencies(source, generated, ["a"])
    assert marginal["source_count"].tolist() == [2, 2]
    assert marginal["generated_frequency"].tolist() == [0.5, 0.5]
    joint = aligned_frequencies(source, generated, ["a", "b"])
    assert joint["source_count"].tolist() == [2, 2, 0, 0]
    assert joint["generated_count"].tolist() == [0, 0, 2, 2]
    assert_frame_equal(source, before)


def test_typed_categories_are_not_merged() -> None:
    """Distinguish boolean and integer categories in object columns; no return."""
    source = pd.DataFrame({"a": pd.Series([1], dtype=object)})
    generated = pd.DataFrame({"a": pd.Series([True], dtype=object)})
    result = aligned_frequencies(source, generated, ["a"])
    assert result["source_count"].tolist() == [1, 0]
    assert result["generated_count"].tolist() == [0, 1]


@pytest.mark.parametrize("columns", [[], ["a", "a"], ["missing"], "a"])
def test_invalid_columns(columns: list[str] | str) -> None:
    """Reject empty, repeated, absent or scalar column selections; no return."""
    frame = pd.DataFrame({"a": [1]})
    with pytest.raises(ValueError):
        aligned_frequencies(frame, frame, columns)


def test_invalid_frames() -> None:
    """Reject schema mismatch, empty, null and unsupported inputs; no return."""
    frame = pd.DataFrame({"a": [1]})
    with pytest.raises(ValueError, match="schema"):
        aligned_frequencies(frame, frame.astype(float), ["a"])
    with pytest.raises(ValueError):
        aligned_frequencies(frame, frame.iloc[:0], ["a"])
    with pytest.raises(ValueError):
        aligned_frequencies(
            pd.DataFrame({"a": [None]}), pd.DataFrame({"a": [None]}), ["a"]
        )
    with pytest.raises(ValueError, match="supported"):
        aligned_frequencies(
            pd.DataFrame({"a": [pd.Timestamp("2020-01-01")]}),
            pd.DataFrame({"a": [pd.Timestamp("2020-01-01")]}),
            ["a"],
        )
