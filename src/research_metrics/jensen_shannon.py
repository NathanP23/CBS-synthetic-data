"""Jensen-Shannon divergence of discrete probability distributions."""

import math
from collections.abc import Sequence

from cbs_synth.research_metrics.divergence import validate_probabilities


def jensen_shannon(p: Sequence[float], q: Sequence[float]) -> float:
    """Return Jensen–Shannon divergence in nats for aligned probabilities.

    This is one half of each KL divergence to the equally weighted mixture,
    not its square root. Inputs follow kl_divergence validation and may be
    empirical or model laws as identified by the caller. Each validated
    vector is divided by its sum within the 1e-12 normalization tolerance;
    zero probabilities stay zero and no smoothing is applied. Near-equal cells
    use log1p to reduce cancellation; zero-support cells have an analytic limit.
    Raise ArithmeticError if numerical failure produces a negative result.
    No smoothing or I/O.
    """
    left, right = validate_probabilities(p, q)
    left_total, right_total = math.fsum(left), math.fsum(right)
    left = [value / left_total for value in left]
    right = [value / right_total for value in right]
    terms = []
    for a, b in zip(left, right, strict=True):
        if a == 0 or b == 0:
            terms.append((a + b) * (math.log(2) / 2))
        else:
            difference = (a - b) / (a + b)
            if abs(difference) < 0.5:
                term = (a * math.log1p(difference) + b * math.log1p(-difference)) / 2
            else:
                midpoint = (a + b) / 2
                term = (
                    a * (math.log(a) - math.log(midpoint))
                    + b * (math.log(b) - math.log(midpoint))
                ) / 2
            terms.append(term)
    result = math.fsum(terms)
    if result < 0:
        raise ArithmeticError("Jensen-Shannon calculation produced a negative result")
    return result
