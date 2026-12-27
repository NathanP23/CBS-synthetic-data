"""Known-answer checks for the missing source probability mass."""

import math

import pytest
from cbs_synth.research_metrics.support import missing_source_mass


@pytest.mark.parametrize(
    ("p", "q", "expected"),
    [
        ([0.2, 0.3, 0.5], [0.1, 0.2, 0.7], 0.0),
        ([0.2, 0.3, 0.5], [0.0, 1.0, 0.0], 0.7),
        ([1.0, 0.0], [0.0, 1.0], 1.0),
        ([0.0, 1.0, 0.0], [0.0, 1.0, 0.0], 0.0),
    ],
)
def test_missing_source_mass_known_answers(
    p: list[float], q: list[float], expected: float
) -> None:
    """Sum only source mass where aligned generated probability is exactly zero."""
    original_p, original_q = p.copy(), q.copy()
    assert missing_source_mass(p, q) == pytest.approx(expected, abs=1e-15)
    assert p == original_p and q == original_q


def test_missing_mass_normalizes_accepted_source_rounding_error() -> None:
    """Divide by source total even when its sum is within validation tolerance."""
    p = [0.5, 0.5000000000005]
    expected = 0.5 / math.fsum(p)
    assert missing_source_mass(p, [0.0, 1.0]) == pytest.approx(
        expected, rel=0.0, abs=1e-16
    )


def test_subnormal_support_is_not_smoothed() -> None:
    """Count the smallest positive source mass and respect tiny positive support."""
    tiny = float.fromhex("0x0.0000000000001p-1022")
    assert missing_source_mass([tiny, 1.0], [0.0, 1.0]) == tiny
    assert missing_source_mass([0.5, 0.5], [tiny, 1.0]) == 0.0


@pytest.mark.parametrize(
    ("p", "q"),
    [
        ([], []),
        ([1.0], [1.0, 0.0]),
        ([0.2], [1.0]),
        ([1.0], [0.2]),
        ([-0.1, 1.1], [0.5, 0.5]),
        ([0.5, 0.5], [-0.1, 1.1]),
        ([math.nan], [1.0]),
        ([1.0], [math.nan]),
        ([math.inf], [1.0]),
        ([1.0], [math.inf]),
        ([1.0 + 2e-12], [1.0]),
        ([1.0], [1.0 + 2e-12]),
    ],
)
def test_invalid_probability_vectors(p: list[float], q: list[float]) -> None:
    """Reject malformed, nonfinite, negative and out-of-tolerance vectors."""
    with pytest.raises(ValueError):
        missing_source_mass(p, q)
