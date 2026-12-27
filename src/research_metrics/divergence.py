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
    frequencies or model probabilities as identified by the caller. Each
    vector is explicitly divided by its sum after validation within 1e-12 of
    one; this removes accepted normalization error without smoothing zeros.
    For normalized laws the sum of p*log(p/q)-p+q equals KL. For relative
    differences below 1e-4, use its series through the sixth power to avoid
    cancellation: the exact-arithmetic remainder is at most
    q*abs(t)**7/(42*(1-abs(t))), where t=(p-q)/q. This bound excludes
    floating-point and log error; tiny positive divergences may round to zero.
    Positive P with zero Q yields infinity. Invalid vectors raise ValueError.
    A negative numerical result raises ArithmeticError rather than being clipped.
    The result is directional and does no I/O.
    """
    left, right = validate_probabilities(p, q)
    left_total, right_total = math.fsum(left), math.fsum(right)
    left = [value / left_total for value in left]
    right = [value / right_total for value in right]
    if any(a > 0 and b == 0 for a, b in zip(left, right, strict=True)):
        return math.inf
    terms = []
    for a, b in zip(left, right, strict=True):
        if a == 0:
            terms.append(b)
        elif abs(a - b) < b * 1e-4:
            delta = (a - b) / b
            series = 0.5 + delta * (
                -1 / 6 + delta * (1 / 12 + delta * (-1 / 20 + delta / 30))
            )
            terms.append(b * delta * delta * series)
        else:
            terms.append(a * (math.log(a) - math.log(b)) - a + b)
    result = math.fsum(terms)
    if result < 0:
        raise ArithmeticError("KL calculation produced a negative result")
    return result
