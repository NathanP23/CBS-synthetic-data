"""Known-answer checks for discrete KL divergence."""

import math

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
