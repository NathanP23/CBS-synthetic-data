"""Known-answer checks for descriptive continuous statistics."""

import math

import pandas as pd
import pytest
from cbs_synth.research_metrics import continuous_summary
from pandas.testing import assert_frame_equal


def test_population_moments_and_linear_quantiles() -> None:
    """Check n-denominator moments and linearly interpolated quantiles by hand."""
    frame = pd.DataFrame({"b": [0.0, 1.0, 2.0, 3.0], "a": [2.0, 2.0, 2.0, 2.0]})
    original = frame.copy(deep=True)
    summary = continuous_summary(frame)
    assert summary.index.tolist() == ["b", "a"]
    row = summary.loc["b"]
    assert row["count"] == 4
    assert row["mean"] == pytest.approx(1.5)
    assert row["variance"] == pytest.approx(1.25)
    assert row["std"] == pytest.approx(math.sqrt(1.25))
    assert row["skewness"] == pytest.approx(0.0, abs=1e-12)
    assert row["excess_kurtosis"] == pytest.approx(-1.36)
    assert [row["q05"], row["q50"], row["q95"]] == pytest.approx([0.15, 1.5, 2.85])
    assert not bool(row["constant"]) and bool(row["tail_warning"])
    constant = summary.loc["a"]
    assert bool(constant["constant"]) and constant["variance"] == 0
    assert math.isnan(constant["skewness"]) and math.isnan(constant["excess_kurtosis"])
    assert_frame_equal(frame, original)


def test_high_offset_and_tail_threshold() -> None:
    """Retain a small known variance near a large mean and verify no warning at n=20."""
    values = [1e12 + (0 if index % 2 == 0 else 2) for index in range(20)]
    row = continuous_summary(pd.DataFrame({"x": values})).loc["x"]
    assert row["mean"] == pytest.approx(1e12 + 1, abs=0.0, rel=0.0)
    assert row["variance"] == pytest.approx(1.0, abs=1e-12)
    assert not bool(row["tail_warning"])


@pytest.mark.parametrize(
    "frame",
    [
        pd.DataFrame(),
        pd.DataFrame([[1, 2]], columns=["a", "a"]),
        pd.DataFrame({" ": [1]}),
        pd.DataFrame({1: [1]}),
    ],
)
def test_invalid_frames(frame: pd.DataFrame) -> None:
    """Reject empty, duplicate, blank or nonstring feature names."""
    with pytest.raises(ValueError):
        continuous_summary(frame)


def test_non_dataframe_rejected() -> None:
    """Reject non-DataFrame inputs with a type error."""
    with pytest.raises(TypeError):
        continuous_summary([1, 2])  # type: ignore[arg-type]


@pytest.mark.parametrize("values", [[True, False], ["1", "2"], [1 + 2j, 2 + 3j]])
def test_invalid_numeric_dtype(values: list[object]) -> None:
    """Reject boolean, textual and complex feature types."""
    with pytest.raises(TypeError):
        continuous_summary(pd.DataFrame({"x": values}))


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_values_rejected(value: float) -> None:
    """Reject missing or infinite observations without silently dropping rows."""
    with pytest.raises(ValueError):
        continuous_summary(pd.DataFrame({"x": [0.0, value]}))


@pytest.mark.parametrize("values", [[-1e308, 1e308], [0.0, 1e-300]])
def test_unrepresentable_variance_raises(values: list[float]) -> None:
    """Surface overflow or underflow of nonzero population variance."""
    with pytest.raises(ArithmeticError):
        continuous_summary(pd.DataFrame({"x": values}))


def test_asymmetric_moments_singleton_and_warning_boundary() -> None:
    """Verify an asymmetric law, singleton undefined moments and n=19 warning."""
    row = continuous_summary(pd.DataFrame({"x": [0.0, 0.0, 0.0, 4.0]})).loc["x"]
    assert row["mean"] == pytest.approx(1.0)
    assert row["variance"] == pytest.approx(3.0)
    assert row["skewness"] == pytest.approx(2 / math.sqrt(3))
    assert row["excess_kurtosis"] == pytest.approx(-2 / 3)
    single = continuous_summary(pd.DataFrame({"x": [4.0]})).loc["x"]
    assert single["count"] == 1 and bool(single["constant"])
    assert math.isnan(single["skewness"]) and math.isnan(single["excess_kurtosis"])
    assert bool(
        continuous_summary(pd.DataFrame({"x": list(range(19))})).loc[
            "x", "tail_warning"
        ]
    )


def test_nonrepresentable_mean_preserves_centered_moments() -> None:
    """Compute symmetric central moments despite an unrepresentable exact mean."""
    values = [float(2**52), float(2**52 + 1)]
    row = continuous_summary(pd.DataFrame({"x": values})).loc["x"]
    assert row["variance"] == pytest.approx(0.25, abs=1e-12)
    assert row["skewness"] == pytest.approx(0.0, abs=1e-12)
    assert row["excess_kurtosis"] == pytest.approx(-2.0, abs=1e-12)
