"""Preregistered repeated sampling checks for tree and XOR laws."""

from collections import Counter
from itertools import product

import pandas as pd
import pytest
from cbs_synth.chow_liu import ChowLiuModel
from cbs_synth.data import ColumnSchema, confirm_schema


def fit_binary_rows(rows: list[tuple[str, str, str]]) -> ChowLiuModel:
    """Fit and return a discrete tree on complete three-feature binary rows."""
    frame = pd.DataFrame(rows, columns=["a", "b", "c"], dtype="string")
    schema = tuple(
        ColumnSchema(name, "string", "categorical", ("feature",))
        for name in frame.columns
    )
    return ChowLiuModel().fit(confirm_schema(frame, schema, {}))


def test_pooled_sampling_recovers_tree_law_and_xor_limitation() -> None:
    """Compare pooled 8×1024 draws with exact laws using preregistered tolerance."""
    tree_rows = [
        (str(a), str(a ^ flip_b), str(a ^ flip_b ^ flip_c))
        for a, flip_b, flip_c in product((0, 1), repeat=3)
        for _ in range((3 if flip_b == 0 else 1) * (7 if flip_c == 0 else 1))
    ]
    assert len(tree_rows) == 64
    tree = fit_binary_rows(tree_rows)
    assert {frozenset(edge) for edge in tree.edges} == {
        frozenset(("a", "b")),
        frozenset(("b", "c")),
    }
    assert tree.root == "a"
    for value in ("0", "1"):
        assert tree.root_probabilities.loc[value] == pytest.approx(0.5)
        for child_value in ("0", "1"):
            assert tree.conditional_probabilities["b"].loc[
                value, child_value
            ] == pytest.approx(0.75 if value == child_value else 0.25)
            assert tree.conditional_probabilities["c"].loc[
                value, child_value
            ] == pytest.approx(0.875 if value == child_value else 0.125)
    # For 17 pooled cell/violation events, the IID Hoeffding union bound is
    # 34 * exp(-2 * 8192 * 0.04**2) < 1e-6; tolerance was fixed in advance.
    counts: Counter[tuple[str, str, str]] = Counter()
    for seed in range(3200, 3208):
        counts.update(tree.sample(1024, seed=seed).itertuples(index=False, name=None))
    for a, b, c in product((0, 1), repeat=3):
        expected = 0.5 * (0.75 if a == b else 0.25) * (0.875 if b == c else 0.125)
        assert counts[(str(a), str(b), str(c))] / 8192 == pytest.approx(
            expected, abs=0.04
        )

    xor_rows = [(str(a), str(b), str(a ^ b)) for a, b in product((0, 1), repeat=2)]
    assert len(set(xor_rows)) == 4
    xor_model = fit_binary_rows(xor_rows)
    for value in ("0", "1"):
        assert xor_model.root_probabilities.loc[value] == pytest.approx(0.5)
    for parent, child in xor_model.edges:
        assert parent != child
        for parent_value, child_value in product(("0", "1"), repeat=2):
            assert xor_model.conditional_probabilities[child].loc[
                parent_value, child_value
            ] == pytest.approx(0.5)
    xor_counts: Counter[tuple[str, str, str]] = Counter()
    for seed in range(3210, 3218):
        xor_counts.update(
            xor_model.sample(1024, seed=seed).itertuples(index=False, name=None)
        )
    for a, b, c in product((0, 1), repeat=3):
        assert xor_counts[(str(a), str(b), str(c))] / 8192 == pytest.approx(
            0.125, abs=0.04
        )
    violations = sum(
        count for (a, b, c), count in xor_counts.items() if (int(a) ^ int(b)) != int(c)
    )
    assert violations / 8192 == pytest.approx(0.5, abs=0.04)
