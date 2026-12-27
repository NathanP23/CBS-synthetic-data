"""Known-answer tests for discrete Jensen-Shannon divergence."""

import math

import pytest
from cbs_synth.research_metrics import jensen_shannon


def test_known_jensen_shannon() -> None:
    """Check equal, disjoint and asymmetric laws in natural logarithm units."""
    assert jensen_shannon([0.5, 0.5], [0.5, 0.5]) == 0.0
    assert jensen_shannon([1.0, 0.0], [0.0, 1.0]) == pytest.approx(math.log(2))
    expected = 0.5 * math.log(4 / 3) + 0.25 * math.log(2 / 3) + 0.25 * math.log(2)
    assert jensen_shannon([1.0, 0.0], [0.5, 0.5]) == pytest.approx(expected)
    assert jensen_shannon([1.0, 0.0], [0.5, 0.5]) == pytest.approx(
        jensen_shannon([0.5, 0.5], [1.0, 0.0])
    )


def test_subnormal_support_is_finite() -> None:
    """Keep divergence finite when half a positive subnormal rounds to zero."""
    tiny = float.fromhex("0x0.0000000000001p-1022")
    assert math.isfinite(jensen_shannon([tiny, 1.0], [0.0, 1.0]))


@pytest.mark.parametrize(
    ("p", "q"),
    [([], []), ([1], [1, 0]), ([0.2], [1]), ([-1, 2], [0.5, 0.5]), ([math.nan], [1])],
)
def test_invalid_jensen_shannon(p: list[float], q: list[float]) -> None:
    """Reject invalid probability vectors; return nothing."""
    with pytest.raises(ValueError):
        jensen_shannon(p, q)


def test_nearly_equal_distributions_have_nonnegative_js() -> None:
    """Prevent cancellation from yielding negative Jensen-Shannon divergence."""
    p = [0.763774618976614, 0.23622538102338597]
    q = [0.7637746189766141, 0.23622538102338586]
    assert jensen_shannon(p, q) >= 0.0


def test_distinct_positive_support() -> None:
    """Compare strongly different positive distributions without zero smoothing."""
    expected = 0.9 * math.log(1.8) + 0.1 * math.log(0.2)
    assert jensen_shannon([0.9, 0.1], [0.1, 0.9]) == pytest.approx(expected)


def test_js_normalizes_accepted_rounding_error() -> None:
    """Normalize accepted mass errors without smoothing disjoint supports."""
    value = 1.0000000000005
    assert jensen_shannon([value, 0.0], [0.0, value]) == pytest.approx(math.log(2))
