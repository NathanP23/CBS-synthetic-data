"""Prepare numerical and categorical features for discrete experiments."""

from collections.abc import Mapping
from dataclasses import replace

import pandas as pd
from cbs_synth.data import (
    ColumnSchema,
    ConfirmedData,
    confirm_schema,
    convert_numeric_columns,
)
from cbs_synth.preprocessing import EqualWidthBinner


def prepare_experiment_features(
    selected: pd.DataFrame,
    columns: tuple[ColumnSchema, ...],
    missing_values: Mapping[str, tuple[str | int | float | bool, ...]],
    numeric_columns: tuple[str, ...],
    bin_count: int,
) -> tuple[ConfirmedData, ConfirmedData, EqualWidthBinner | None]:
    """Confirm source features and build grouped features for a discrete model.

    selected is a complete string-loaded source table. Numeric columns are
    explicitly converted to binary64 after checking source missing markers;
    other columns remain categorical. Bin edges are fitted to these training
    rows only. Return source features, grouped model features and the fitted
    binner, or None for a categorical-only input. Inputs are not modified.
    """
    if numeric_columns:
        selected = convert_numeric_columns(selected, numeric_columns, missing_values)
    transformed_missing = {
        name: tokens
        for name, tokens in missing_values.items()
        if name not in numeric_columns
    }
    confirmed = confirm_schema(selected, columns, transformed_missing)
    if not numeric_columns:
        return confirmed, confirmed, None
    binner = EqualWidthBinner(bin_count).fit(confirmed.data, numeric_columns)
    grouped = binner.transform(confirmed.data)
    grouped_columns = tuple(
        replace(column, technical_dtype="string", statistical_type="categorical")
        if column.name in numeric_columns
        else column
        for column in columns
        if "feature" in column.roles
    )
    feature_missing = {
        name: tokens
        for name, tokens in transformed_missing.items()
        if name in grouped.columns
    }
    model_input = confirm_schema(grouped, grouped_columns, feature_missing)
    return confirmed, model_input, binner
