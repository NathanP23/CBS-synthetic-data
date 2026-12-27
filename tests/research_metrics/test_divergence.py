"""Known-answer checks for discrete KL divergence."""

import math
from decimal import Decimal, localcontext

import pytest
from cbs_synth.research_metrics import kl_divergence


def test_known_kl() -> None:
    """Check equal, disjoint and asymmetric laws in nats; return nothing."""
    assert kl_divergence([0.5, 0.5], [0.5, 0.5]) == 0
    assert math.isinf(kl_divergence([1, 0], [0, 1]))
    assert kl_divergence([0, 1], [0.5, 0.5]) == pytest.approx(math.log(2))
    assert kl_divergence([0.75, 0.25], [0.5, 0.5]) == pytest.approx(
        0.75 * math.log(1.5) + 0.25 * math.log(0.5)
    )
    assert kl_divergence([0.5, 0.5], [0.75, 0.25]) == pytest.approx(
        0.5 * math.log(4 / 3)
    )


@pytest.mark.parametrize(
    ("p", "q"),
    [
        ([], []),
        ([1], [1, 0]),
        ([0.2], [1]),
        ([-1, 2], [0.5, 0.5]),
        ([math.nan], [1]),
        ([math.inf], [1]),
    ],
)
def test_invalid_kl(p: list[float], q: list[float]) -> None:
    """Reject invalid probability vectors; return nothing."""
    with pytest.raises(ValueError):
        kl_divergence(p, q)


def test_near_normalized_kl_is_not_negative() -> None:
    """Do not report a negative divergence for vectors within normalization tolerance."""
    assert kl_divergence([1.0], [1.0000000000005]) >= 0.0


def test_near_equal_kl_uses_stable_logs() -> None:
    """Keep KL nonnegative for close normalized laws without smoothing zeros."""
    p = [0.763774618976614, 0.23622538102338597]
    q = [0.7637746189766141, 0.23622538102338586]
    assert kl_divergence(p, q) >= 0.0


def test_normalization_is_explicit_within_tolerance() -> None:
    """Normalize accepted rounding differences and preserve support behavior."""
    assert kl_divergence([0.9999999999995], [1.0000000000005]) == 0.0
    assert math.isinf(kl_divergence([1.0, 0.0], [0.0, 1.0000000000005]))


def test_close_distributions_do_not_raise_arithmetic_error() -> None:
    """Calculate a finite nonnegative KL for nearby normalized vectors."""
    p = [0.18466034385487662, 0.8153396561451234]
    q = [0.18466034385487665, 0.8153396561451234]
    assert kl_divergence(p, q) >= 0.0


@pytest.mark.parametrize("delta", [0.00009999, 0.00010001, -0.00009999, -0.00010001])
def test_kl_series_boundary_against_decimal(delta: float) -> None:
    """Check both sides of the stable-series threshold against high precision."""
    p = [(1 + delta) / 2, (1 - delta) / 2]
    q = [0.5, 0.5]
    with localcontext() as context:
        context.prec = 60
        values = [Decimal.from_float(value) for value in p]
        total = sum(values)
        expected = sum(
            (value / total) * ((value / total) / Decimal("0.5")).ln()
            for value in values
        )
    assert kl_divergence(p, q) == pytest.approx(float(expected), rel=1e-6, abs=1e-20)


def test_kl_with_positive_subnormal_probability() -> None:
    """Keep an extremely small positive category finite without smoothing it."""
    tiny = float.fromhex("0x0.0000000000001p-1022")
    assert kl_divergence([tiny, 1.0], [0.5, 0.5]) == pytest.approx(math.log(2))
