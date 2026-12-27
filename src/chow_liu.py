"""Fit and sample finite discrete Chow–Liu trees without smoothing."""

import math
import random
from collections import Counter
from typing import Any, cast

import pandas as pd
from cbs_synth.data import ConfirmedData, scalar_kind, validate_dataframe


def discrete_mutual_information(left: pd.Series, right: pd.Series) -> float:
    """Estimate pairwise mutual information in nats from aligned complete rows.

    left and right must be equally sized, nonempty discrete Series. Each column
    must use a single supported scalar family; null and nonfinite values are
    rejected. Only observed pairs contribute, with empirical frequencies and
    natural logarithms. No smoothing is applied. Raise ValueError for invalid
    input and ArithmeticError if rounding produces an invalid negative result.
    No input is modified and no files are read or written.
    """
    if not isinstance(left, pd.Series) or not isinstance(right, pd.Series):
        raise TypeError("Mutual information requires two Series")
    if len(left) == 0 or len(left) != len(right):
        raise ValueError("Series must be nonempty and have equal lengths")
    frame = pd.DataFrame(
        {"left": left.reset_index(drop=True), "right": right.reset_index(drop=True)}
    )
    checked = validate_dataframe(frame, {})
    for column in checked.columns:
        kinds = {scalar_kind(value) for value in checked[column].tolist()}
        if len(kinds) != 1 or None in kinds:
            raise ValueError(
                "Each discrete column must contain one supported scalar family"
            )
    left_values = checked["left"].tolist()
    right_values = checked["right"].tolist()
    left_counts = Counter(left_values)
    right_counts = Counter(right_values)
    pair_counts = Counter(zip(left_values, right_values, strict=True))
    count = len(checked)
    terms = []
    for (left_value, right_value), pair_count in pair_counts.items():
        denominator = left_counts[left_value] * right_counts[right_value]
        difference = count * pair_count - denominator
        terms.append((pair_count / count) * math.log1p(difference / denominator))
    information = math.fsum(terms)
    if not math.isfinite(information) or information < 0:
        raise ArithmeticError(
            "Mutual information calculation produced an invalid result"
        )
    return information


def valid_probabilities(values: object, expected_length: int) -> bool:
    """Check a probability vector has expected length and sums to one within 1e-12.

    values must be a list of finite numeric probabilities in [0, 1]; expected_length
    is the required number of states. The tolerance permits floating-point summation
    error only; no smoothing or normalization is performed. Return a boolean.
    """
    if not isinstance(values, list) or len(values) != expected_length or not values:
        return False
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
        or value > 1
        for value in values
    ):
        return False
    return abs(math.fsum(values) - 1.0) <= 1e-12


class ChowLiuModel:
    """Store a fitted categorical dependence tree and its empirical tables.

    Call fit before accessing root, edges, mutual_information,
    root_probabilities or conditional_probabilities. Fitting is deterministic
    for a fixed row and column order; it neither samples nor writes files.
    """

    def __init__(self) -> None:
        """Initialize an unfitted model; take no inputs and return no value."""
        self.root: str
        self.feature_dtypes: pd.Series
        self.edges: tuple[tuple[str, str], ...]
        self.mutual_information: pd.DataFrame
        self.root_probabilities: pd.Series
        self.conditional_probabilities: dict[str, pd.DataFrame]

    def fit(self, confirmed: ConfirmedData) -> "ChowLiuModel":
        """Fit observed categorical features and return this model on success.

        confirmed contains the explicitly reviewed feature frame and schema.
        Use empirical marginals and conditionals with no smoothing, and build a
        maximum-weight spanning tree from pairwise mutual information in nats.
        The first column is the root; ties follow input column order. Tables
        contain only observed states, with parents as rows and children as columns.
        Reject noncategorical, inconsistent, missing or unsupported input.
        Leave a previously fitted state unchanged on failure.
        """
        if not isinstance(confirmed, ConfirmedData):
            raise TypeError("Fitting requires ConfirmedData")
        frame = validate_dataframe(confirmed.data, {})
        selected = tuple(
            column for column in confirmed.columns if "feature" in column.roles
        )
        names = tuple(frame.columns)
        if tuple(column.name for column in selected) != names:
            raise ValueError("Confirmed feature columns must match the data in order")
        if any(
            column.technical_dtype != str(frame[column.name].dtype)
            for column in selected
        ):
            raise ValueError("Confirmed feature dtype must match the data")
        if any(
            column.statistical_type != "categorical"
            or {"identifier", "excluded"}.intersection(column.roles)
            for column in selected
        ):
            raise ValueError("Fitting requires confirmed categorical features")
        weights = pd.DataFrame(0.0, index=names, columns=names)
        for left_index, left_name in enumerate(names):
            for right_index in range(left_index, len(names)):
                right_name = names[right_index]
                information = discrete_mutual_information(
                    cast(pd.Series, frame[left_name]),
                    cast(pd.Series, frame[right_name]),
                )
                weights.loc[left_name, right_name] = information
                weights.loc[right_name, left_name] = information
        visited = {0}
        edges = []
        while len(visited) < len(names):
            best_weight = -math.inf
            best_pair: tuple[int, int] | None = None
            for left_index in range(len(names)):
                for right_index in range(left_index + 1, len(names)):
                    if (left_index in visited) == (right_index in visited):
                        continue
                    weight = float(weights.iloc[left_index, right_index])
                    if weight > best_weight:
                        best_weight = weight
                        best_pair = (left_index, right_index)
            if best_pair is None:
                raise ArithmeticError("Unable to construct a connected dependence tree")
            left_index, right_index = best_pair
            parent = left_index if left_index in visited else right_index
            child = right_index if left_index in visited else left_index
            visited.add(child)
            edges.append((names[parent], names[child]))
        root = names[0]
        root_values = frame[root].tolist()
        root_counts = Counter(root_values)
        root_probabilities = pd.Series(
            [count / len(frame) for count in root_counts.values()],
            index=pd.Index(list(root_counts), name=root),
            name="probability",
            dtype="float64",
        )
        conditionals = {}
        for parent, child in edges:
            parent_values = frame[parent].tolist()
            child_values = frame[child].tolist()
            parent_counts = Counter(parent_values)
            child_counts = Counter(child_values)
            pair_counts = Counter(zip(parent_values, child_values, strict=True))
            conditionals[child] = pd.DataFrame(
                [
                    [pair_counts[(p, c)] / count for c in child_counts]
                    for p, count in parent_counts.items()
                ],
                index=pd.Index(list(parent_counts), name=parent),
                columns=pd.Index(list(child_counts), name=child),
                dtype="float64",
            )
        self.root = root
        self.feature_dtypes = frame.dtypes.copy()
        self.edges = tuple(edges)
        self.mutual_information = weights
        self.root_probabilities = root_probabilities
        self.conditional_probabilities = conditionals
        return self

    def sample(self, row_count: int, *, seed: int) -> pd.DataFrame:
        """Generate row_count records using an explicit research seed and fitted tree.

        Draw the root from its empirical marginal and each child conditional on
        its sampled parent, using a local Python random.Random instance. Preserve
        feature order, observed domains and dtypes. A zero count returns an empty
        table. Reject negative or non-integer counts, invalid seeds and unfitted
        models. No files or global random state are modified; exact replay is
        expected only with the same environment and fitted model.
        """
        if not hasattr(self, "root"):
            raise RuntimeError("Fit the model before sampling")
        if (
            isinstance(row_count, bool)
            or not isinstance(row_count, int)
            or row_count < 0
        ):
            raise ValueError("Row count must be a nonnegative integer")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("Sampling seed must be an integer")
        generator = random.Random(seed)
        samples = {
            self.root: generator.choices(
                self.root_probabilities.index.tolist(),
                weights=self.root_probabilities.tolist(),
                k=row_count,
            )
        }
        for parent, child in self.edges:
            table = self.conditional_probabilities[child]
            values = []
            for parent_value in samples[parent]:
                probabilities = table.loc[parent_value]
                values.append(
                    generator.choices(
                        table.columns.tolist(), weights=probabilities.tolist(), k=1
                    )[0]
                )
            samples[child] = values
        return pd.DataFrame(samples, columns=self.feature_dtypes.index).astype(
            self.feature_dtypes.to_dict()
        )

    def to_state(self) -> dict[str, Any]:
        """Return a versioned JSON-compatible fitted state without file I/O.

        The state includes feature dtypes, observed categories, probabilities,
        tree edges and pairwise information. Categorical dtype domains and order
        are retained. Raise RuntimeError before fitting. The result may contain
        sensitive fitted information and must be handled as an internal artifact.
        """
        if not hasattr(self, "root"):
            raise RuntimeError("Fit the model before exporting state")
        names = self.feature_dtypes.index.tolist()
        dtype_descriptors = []
        for dtype in self.feature_dtypes.tolist():
            if isinstance(dtype, pd.CategoricalDtype):
                dtype_descriptors.append(
                    {
                        "kind": "category",
                        "categories": dtype.categories.tolist(),
                        "ordered": dtype.ordered,
                    }
                )
            else:
                dtype_descriptors.append({"kind": "dtype", "name": str(dtype)})
        states = {self.root: self.root_probabilities.index.tolist()}
        matrices = {}
        for parent, child in self.edges:
            table = self.conditional_probabilities[child]
            states[child] = table.columns.tolist()
            matrices[child] = table.to_numpy().tolist()
        return {
            "format_version": 1,
            "columns": names,
            "dtypes": dtype_descriptors,
            "root": self.root,
            "edges": [list(edge) for edge in self.edges],
            "states": states,
            "root_probabilities": self.root_probabilities.tolist(),
            "conditionals": matrices,
            "mutual_information": self.mutual_information.to_numpy().tolist(),
        }

    @classmethod
    def from_state(cls, state: object) -> "ChowLiuModel":
        """Restore a fitted model from a validated version-1 JSON-compatible state.

        state must describe one connected tree, supported dtypes and normalized
        probability vectors; lengths and finite numerical values are checked.
        Probability totals may differ from one by at most 1e-12 due to rounding.
        Return a new fitted model or raise ValueError for malformed input without
        exposing values. No file I/O, fitting or random sampling is performed.
        """
        try:
            if (
                not isinstance(state, dict)
                or type(state.get("format_version")) is not int
                or state["format_version"] != 1
            ):
                raise ValueError
            names = state["columns"]
            descriptors = state["dtypes"]
            root = state["root"]
            edges = state["edges"]
            states = state["states"]
            root_probabilities = state["root_probabilities"]
            matrices = state["conditionals"]
            information = state["mutual_information"]
            if (
                not isinstance(names, list)
                or not names
                or any(not isinstance(name, str) or not name for name in names)
                or len(set(names)) != len(names)
                or root != names[0]
            ):
                raise ValueError
            if not isinstance(descriptors, list) or len(descriptors) != len(names):
                raise ValueError
            dtypes = {}
            for name, descriptor in zip(names, descriptors, strict=True):
                if not isinstance(descriptor, dict):
                    raise TypeError
                if descriptor.get("kind") == "category":
                    if not isinstance(
                        descriptor.get("categories"), list
                    ) or not isinstance(descriptor.get("ordered"), bool):
                        raise ValueError
                    dtypes[name] = pd.CategoricalDtype(
                        descriptor["categories"], ordered=descriptor["ordered"]
                    )
                elif descriptor.get("kind") == "dtype" and isinstance(
                    descriptor.get("name"), str
                ):
                    dtypes[name] = pd.api.types.pandas_dtype(descriptor["name"])
                else:
                    raise ValueError
            if not isinstance(states, dict) or set(states) != set(names):
                raise ValueError
            for name in names:
                values = states[name]
                if (
                    not isinstance(values, list)
                    or not values
                    or len(set(values)) != len(values)
                ):
                    raise ValueError
                kinds = {scalar_kind(value) for value in values}
                if (
                    len(kinds) != 1
                    or None in kinds
                    or any(
                        isinstance(value, float) and not math.isfinite(value)
                        for value in values
                    )
                ):
                    raise ValueError
                converted = pd.Series(values, dtype=dtypes[name]).tolist()
                if any(
                    scalar_kind(a) != scalar_kind(b) or a != b
                    for a, b in zip(values, converted, strict=True)
                ):
                    raise ValueError
            if not valid_probabilities(root_probabilities, len(states[root])):
                raise ValueError
            if (
                not isinstance(edges, list)
                or len(edges) != len(names) - 1
                or not isinstance(matrices, dict)
            ):
                raise ValueError
            visited = {root}
            restored_edges = []
            conditionals = {}
            for edge in edges:
                if not isinstance(edge, list) or len(edge) != 2:
                    raise ValueError
                parent, child = edge
                if parent not in visited or child not in names or child in visited:
                    raise ValueError
                matrix = matrices[child]
                if (
                    not isinstance(matrix, list)
                    or len(matrix) != len(states[parent])
                    or any(
                        not valid_probabilities(row, len(states[child]))
                        for row in matrix
                    )
                ):
                    raise ValueError
                conditionals[child] = pd.DataFrame(
                    matrix,
                    index=pd.Index(states[parent], name=parent),
                    columns=pd.Index(states[child], name=child),
                    dtype="float64",
                )
                visited.add(child)
                restored_edges.append((parent, child))
            if visited != set(names) or set(matrices) != visited - {root}:
                raise ValueError
            if not isinstance(information, list) or len(information) != len(names):
                raise ValueError
            for row in information:
                if (
                    not isinstance(row, list)
                    or len(row) != len(names)
                    or any(
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(value)
                        or value < 0
                        for value in row
                    )
                ):
                    raise ValueError
            if any(
                information[i][j] != information[j][i]
                for i in range(len(names))
                for j in range(len(names))
            ):
                raise ValueError
            model = cls()
            model.root = root
            model.feature_dtypes = pd.Series(dtypes, dtype=object)
            model.edges = tuple(restored_edges)
            model.root_probabilities = pd.Series(
                root_probabilities,
                index=pd.Index(states[root], name=root),
                name="probability",
                dtype="float64",
            )
            model.conditional_probabilities = conditionals
            model.mutual_information = pd.DataFrame(
                information, index=names, columns=names, dtype="float64"
            )
            return model
        except (KeyError, TypeError, ValueError, OverflowError, IndexError):
            raise ValueError("Invalid fitted model state") from None
