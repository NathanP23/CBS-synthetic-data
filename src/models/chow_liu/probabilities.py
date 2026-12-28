"""Evaluate the fitted Chow–Liu mass on supplied categorical records."""

import math

import pandas as pd
from cbs_synth.chow_liu import ChowLiuModel
from cbs_synth.data import validate_dataframe
from cbs_synth.evaluation import record_key


def joint_probabilities(model: ChowLiuModel, records: pd.DataFrame) -> pd.Series:
    """Return fitted joint mass per row, preserving order and duplicate index labels.

    Supply complete categorical records with the fitted feature order and dtypes.
    Multiply the root marginal and one conditional per edge in binary64. Unseen
    typed states and impossible transitions have zero mass. A positive product
    rounded to zero raises ArithmeticError. Invalid records or an unfitted model
    raise TypeError or ValueError. No smoothing, renormalization, mutation or I/O.
    """
    if not isinstance(model, ChowLiuModel) or not hasattr(model, "root"):
        raise ValueError("A fitted Chow-Liu model is required")
    if not isinstance(records, pd.DataFrame):
        raise TypeError("Records must be a DataFrame")
    if not records.dtypes.equals(model.feature_dtypes):
        raise ValueError("Records must match the fitted feature order and dtypes")
    if records.empty:
        return pd.Series(index=records.index, dtype="float64")
    frame = validate_dataframe(records, {})
    domains = {model.root: model.root_probabilities.index}
    for _, child in model.edges:
        domains[child] = model.conditional_probabilities[child].columns
    states = {name: set(record_key(tuple(index))) for name, index in domains.items()}
    probabilities = []
    for row in frame.itertuples(index=False, name=None):
        keys = record_key(row)
        if any(
            key not in states[name]
            for name, key in zip(frame.columns, keys, strict=True)
        ):
            probabilities.append(0.0)
            continue
        values = dict(zip(frame.columns, row, strict=True))
        factors = [float(model.root_probabilities.at[values[model.root]])]
        for parent, child in model.edges:
            conditional = model.conditional_probabilities[child]
            factors.append(float(conditional.at[values[parent], values[child]]))
        mass = math.prod(factors)
        if mass == 0 and all(factors):
            raise ArithmeticError("Positive joint probability underflowed")
        probabilities.append(mass)
    return pd.Series(probabilities, index=frame.index, dtype="float64")
