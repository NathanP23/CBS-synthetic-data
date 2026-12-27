"""Report source probability mass missing from an aligned comparison law."""

import math
from collections.abc import Sequence

from cbs_synth.research_metrics.divergence import validate_probabilities


def missing_source_mass(p: Sequence[float], q: Sequence[float]) -> float:
    """Return the fraction of source mass in cells where comparison mass is zero.

    p and q are aligned, nonempty discrete probability vectors; each must
    sum to one within absolute tolerance 1e-12. The source vector is explicitly
    normalized by its accepted sum. A positive q, however small, counts as
    supported; zero probabilities are not smoothed. Return a proportion in
    [0, 1], reject invalid vectors with ValueError, and do not modify inputs.
    """
    source, comparison = validate_probabilities(p, q)
    total = math.fsum(source)
    missing = math.fsum(
        probability
        for probability, other in zip(source, comparison, strict=True)
        if other == 0
    )
    return missing / total
