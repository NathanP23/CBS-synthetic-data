"""Verify Chow–Liu weights and spanning-tree optimality independently."""

import math
from collections import Counter
from collections.abc import Hashable, Sequence
from itertools import combinations, product

import pandas as pd
import pytest
from cbs_synth.chow_liu import ChowLiuModel
from cbs_synth.data import ColumnSchema, confirm_schema


def entropy_from_counts(values: Sequence[Hashable]) -> float:
    """Return empirical entropy in nats from nonempty scalar or tuple observations."""
    counts = Counter(values)
    total = len(values)
    return -math.fsum(
        (count / total) * math.log(count / total) for count in counts.values()
    )


def tree_connected(edges: tuple[tuple[str, str], ...], names: list[str]) -> bool:
    """Return whether undirected edges connect every supplied feature name."""
    visited = {names[0]}
    for _ in names:
        for left, right in edges:
            if left in visited or right in visited:
                visited.update((left, right))
    return len(visited) == len(names)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize(
    "names",
    [("a", "b", "c", "d", "e"), ("e", "d", "c", "b", "a"), ("c", "a", "e", "d", "b")],
)
def test_five_feature_tree_is_exhaustively_optimal(
    names: tuple[str, ...], weighted: bool
) -> None:
    """Verify pair MI and maximal total across every 5-node spanning tree."""
    rows = [
        (str(x), str(x), str(y), str(y), str(x ^ y))
        for x, y in product((0, 1), repeat=2)
    ]
    if weighted:
        frequencies = (8, 4, 3, 2, 1, 2, 3, 5)
        rows = [
            (str(x), str(y), str(z), str(x ^ y), str(y ^ z))
            for (x, y, z), count in zip(
                product((0, 1), repeat=3), frequencies, strict=True
            )
            for _ in range(count)
        ]
    frame = pd.DataFrame(rows, columns=["a", "b", "c", "d", "e"], dtype="string").loc[
        :, list(names)
    ]
    schema = tuple(
        ColumnSchema(name, "string", "categorical", ("feature",)) for name in names
    )
    model = ChowLiuModel().fit(confirm_schema(frame, schema, {}))
    weights = {}
    for left, right in combinations(names, 2):
        x, y = frame[left].tolist(), frame[right].tolist()
        independent_mi = (
            entropy_from_counts(x)
            + entropy_from_counts(y)
            - entropy_from_counts(list(zip(x, y, strict=True)))
        )
        weights[frozenset((left, right))] = independent_mi
        assert model.mutual_information.loc[left, right] == pytest.approx(
            independent_mi, abs=1e-12
        )
    if weighted:
        assert len({round(value, 8) for value in weights.values() if value > 1e-8}) >= 3
    else:
        assert weights[frozenset(("a", "b"))] == pytest.approx(math.log(2), abs=1e-12)
        assert weights[frozenset(("c", "d"))] == pytest.approx(math.log(2), abs=1e-12)
        assert weights[frozenset(("a", "e"))] == pytest.approx(0.0, abs=1e-12)
    candidates = combinations(list(combinations(names, 2)), len(names) - 1)
    maxima = [
        math.fsum(weights[frozenset(edge)] for edge in edges)
        for edges in candidates
        if tree_connected(edges, list(names))
    ]
    assert len(maxima) == 125
    assert len(model.edges) == len(names) - 1
    assert tree_connected(model.edges, list(names))
    observed = math.fsum(weights[frozenset(edge)] for edge in model.edges)
    assert observed == pytest.approx(max(maxima), abs=1e-12)
    if not weighted:
        assert observed == pytest.approx(2 * math.log(2), abs=1e-12)
