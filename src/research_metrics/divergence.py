"""Discrete distribution divergence measures in natural logarithms."""

import math
from collections.abc import Sequence


def validate_probabilities(
    p: Sequence[float], q: Sequence[float]
) -> tuple[list[float], list[float]]:
    """Validate aligned nonempty normalized probability vectors and return copies.

    Values must be finite and nonnegative and each sum to one within absolute
    tolerance 1e-12. Invalid lengths or probabilities raise ValueError. No I/O.
    """
    if len(p) == 0 or len(p) != len(q):
        raise ValueError("Probability vectors must have equal nonzero length")
    left, right = list(p), list(q)
    for values in (left, right):
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("Probabilities must be finite and nonnegative")
        if not math.isclose(math.fsum(values), 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("Probabilities must sum to one")
    return left, right


def kl_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    """Return aligned discrete KL(P || Q) in nats, without smoothing.

    Inputs are normalized probability vectors; they may represent empirical
    frequencies or model probabilities as identified by the caller. Zero P
    contributes zero; positive P with zero Q yields infinity. Invalid vectors
    raise ValueError. The result is directional and performs no I/O.
    """
    left, right = validate_probabilities(p, q)
    if any(a > 0 and b == 0 for a, b in zip(left, right, strict=True)):
        return math.inf
    return math.fsum(
        a * (math.log(a) - math.log(b))
        for a, b in zip(left, right, strict=True)
        if a > 0
    )
