"""Calculate a narrowly defined exact-record match count."""

from dataclasses import dataclass

import pandas as pd
from cbs_synth.data import scalar_kind, validate_dataframe


@dataclass(frozen=True)
class ExactMatchCount:
    """Count matching synthetic rows alongside source and synthetic denominators."""

    matching_rows: int
    synthetic_rows: int
    source_rows: int


def record_key(values: tuple[object, ...]) -> tuple[tuple[str, object], ...]:
    """Return a typed key for one complete record, or reject unsupported scalar types.

    values contains supported scalar values in column order. Explicit scalar
    families distinguish booleans, integers, floats and text without coercion.
    The returned tuple retains no row identity; no I/O occurs.
    """
    result = []
    for value in values:
        kind = scalar_kind(value)
        if kind is None:
            raise ValueError("Exact matches require supported scalar values")
        result.append((kind, value))
    return tuple(result)


def count_exact_matches(
    source: pd.DataFrame, synthetic: pd.DataFrame
) -> ExactMatchCount:
    """Count synthetic rows matching any source row on every column.

    Both inputs must have identical ordered unique columns and dtypes; source
    must contain at least one complete row. An empty synthetic table is valid.
    Null, nonfinite or unsupported scalar values are rejected. Duplicate source
    rows never multiply a match, while duplicate synthetic rows each count once.
    No records are modified, printed or saved. Zero matches do not establish safety.
    """
    if not isinstance(source, pd.DataFrame) or not isinstance(synthetic, pd.DataFrame):
        raise TypeError("Exact matches require two DataFrames")
    checked_source = validate_dataframe(source, {})
    if not checked_source.columns.equals(
        synthetic.columns
    ) or not checked_source.dtypes.equals(synthetic.dtypes):
        raise ValueError("Exact-match schema and dtypes must match")
    source_keys = {
        record_key(row) for row in checked_source.itertuples(index=False, name=None)
    }
    if len(synthetic) == 0:
        return ExactMatchCount(0, 0, len(checked_source))
    checked_synthetic = validate_dataframe(synthetic, {})
    matches = sum(
        record_key(row) in source_keys
        for row in checked_synthetic.itertuples(index=False, name=None)
    )
    return ExactMatchCount(matches, len(checked_synthetic), len(checked_source))
