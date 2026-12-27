"""Compare empirical discrete marginal and joint frequencies."""

from collections import Counter
from collections.abc import Sequence

import pandas as pd
from cbs_synth.data import validate_dataframe
from cbs_synth.evaluation import record_key


def aligned_frequencies(
    source: pd.DataFrame, generated: pd.DataFrame, columns: Sequence[str]
) -> pd.DataFrame:
    """Align observed marginal or joint cells and return counts and proportions.

    Both nonempty complete frames must share ordered column names and dtypes.
    columns selects one or more distinct columns in order; joint cells are
    counted directly, without assuming independence. Cell keys preserve scalar
    types as (kind, value) pairs. Frequencies are empirical proportions of each
    frame, not fitted model probabilities. Unsupported values, invalid columns,
    missing values and nonfinite values raise errors. Inputs are not mutated.
    """
    left = validate_dataframe(source, {})
    right = validate_dataframe(generated, {})
    if not left.columns.equals(right.columns) or not left.dtypes.equals(right.dtypes):
        raise ValueError("Frame schema and dtypes must match")
    if isinstance(columns, str) or not columns or len(set(columns)) != len(columns):
        raise ValueError("Select one or more distinct columns")
    if any(not isinstance(name, str) or name not in left.columns for name in columns):
        raise ValueError("Selected columns must exist in both frames")
    names = list(columns)
    left_counts = Counter(
        record_key(row) for row in left[names].itertuples(index=False, name=None)
    )
    right_counts = Counter(
        record_key(row) for row in right[names].itertuples(index=False, name=None)
    )
    keys = list(dict.fromkeys([*left_counts, *right_counts]))
    return pd.DataFrame(
        {
            "cell": keys,
            "source_count": [left_counts[key] for key in keys],
            "generated_count": [right_counts[key] for key in keys],
            "source_frequency": [left_counts[key] / len(left) for key in keys],
            "generated_frequency": [right_counts[key] / len(right) for key in keys],
        }
    )
