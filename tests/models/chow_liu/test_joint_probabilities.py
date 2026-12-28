"""Known-answer checks for fitted Chow–Liu record probabilities."""

import json
from itertools import product

import pandas as pd
import pytest
from cbs_synth.chow_liu import ChowLiuModel
from cbs_synth.data import ColumnSchema, confirm_schema
from cbs_synth.models.chow_liu.probabilities import joint_probabilities
from pandas.testing import assert_frame_equal


def fit_categorical_model(frame: pd.DataFrame) -> ChowLiuModel:
    """Fit and return a model using the ordered categorical columns of frame."""
    schema = tuple(
        ColumnSchema(name, str(frame[name].dtype), "categorical", ("feature",))
        for name in frame.columns
    )
    return ChowLiuModel().fit(confirm_schema(frame, schema, {}))


def test_joint_known_answers_and_index_order() -> None:
    """Multiply a root, deterministic child and independent child in row order."""
    training = pd.DataFrame(
        {
            "x": ["0", "0", "1", "1"],
            "y": ["0", "0", "1", "1"],
            "z": ["0", "1", "0", "1"],
        },
        dtype="string",
    )
    model = fit_categorical_model(training)
    assert model.edges == (("x", "y"), ("x", "z"))
    records = pd.DataFrame(
        {
            "x": ["1", "0", "0", "unseen", "0"],
            "y": ["1", "1", "0", "0", "new"],
            "z": ["1", "0", "1", "0", "0"],
        },
        index=pd.Index([4, 4, 2, 9, 1], name="observation"),
        dtype="string",
    )
    original = records.copy(deep=True)
    result = joint_probabilities(model, records)
    assert isinstance(result, pd.Series)
    assert result.index.equals(records.index)
    assert result.tolist() == pytest.approx([0.25, 0.0, 0.25, 0.0, 0.0])
    assert_frame_equal(records, original)


def test_single_feature_model_uses_root_marginal() -> None:
    """Return empirical root probabilities and zero for an unseen category."""
    training = pd.DataFrame({"a": ["x", "x", "y"]}, dtype="string")
    model = fit_categorical_model(training)
    records = pd.DataFrame({"a": ["y", "new", "x"]}, dtype="string")
    assert joint_probabilities(model, records).tolist() == pytest.approx(
        [1 / 3, 0, 2 / 3]
    )


def test_rejects_wrong_columns_and_dtype() -> None:
    """Reject missing, extra, reordered or mismatched dtype records."""
    training = pd.DataFrame({"a": ["x", "y"], "b": ["u", "v"]}, dtype="string")
    model = fit_categorical_model(training)
    invalid = [
        training[["a"]],
        training.assign(extra="z"),
        training[["b", "a"]],
        training.astype({"a": "object"}),
    ]
    for records in invalid:
        with pytest.raises((TypeError, ValueError)):
            joint_probabilities(model, records)


def test_unfitted_model_is_rejected() -> None:
    """Reject evaluating records before fitting the model."""
    records = pd.DataFrame({"a": ["x"]}, dtype="string")
    with pytest.raises((AttributeError, ValueError)):
        joint_probabilities(ChowLiuModel(), records)


def test_empty_records_preserve_index() -> None:
    """Return an empty probability series with the validated input index."""
    model = fit_categorical_model(pd.DataFrame({"a": ["x"]}, dtype="string"))
    records = pd.DataFrame({"a": pd.Series([], dtype="string")})
    records.index = pd.Index([], name="observation", dtype="int64")
    result = joint_probabilities(model, records)
    assert isinstance(result, pd.Series)
    assert result.empty
    assert result.index.equals(records.index)


def test_unseen_boolean_does_not_match_integer_category() -> None:
    """Treat a boolean as distinct from the numerically equal integer category."""
    training = pd.DataFrame({"a": pd.Series([1, 2], dtype=object)})
    model = fit_categorical_model(training)
    records = pd.DataFrame({"a": pd.Series([True, 1], dtype=object)})
    assert joint_probabilities(model, records).tolist() == [0.0, 0.5]


def test_positive_product_underflow_is_not_silently_zero() -> None:
    """Raise when 1,076 valid half-probability factors underflow binary64."""
    names = [f"x{index}" for index in range(1076)]
    model = ChowLiuModel()
    model.root = names[0]
    model.feature_dtypes = pd.Series({name: pd.StringDtype() for name in names})
    model.edges = tuple((names[0], name) for name in names[1:])
    model.root_probabilities = pd.Series([0.5, 0.5], index=["0", "1"])
    model.conditional_probabilities = {
        name: pd.DataFrame(
            [[0.5, 0.5], [0.5, 0.5]], index=["0", "1"], columns=["0", "1"]
        )
        for name in names[1:]
    }
    records = pd.DataFrame({name: pd.Series(["0"], dtype="string") for name in names})
    with pytest.raises(ArithmeticError):
        joint_probabilities(model, records)


def test_full_binary_support_normalizes_after_model_reload() -> None:
    """Sum the eight known joint cells, including four exact zero cells, after reload."""
    training = pd.DataFrame(
        {
            "x": ["0", "0", "1", "1"],
            "y": ["0", "0", "1", "1"],
            "z": ["0", "1", "0", "1"],
        },
        dtype="string",
    )
    model = fit_categorical_model(training)
    restored = ChowLiuModel.from_state(json.loads(json.dumps(model.to_state())))
    records = pd.DataFrame(
        list(product(("0", "1"), repeat=3)), columns=["x", "y", "z"], dtype="string"
    )
    probabilities = joint_probabilities(restored, records)
    assert probabilities.tolist() == pytest.approx(
        [0.25, 0.25, 0.0, 0.0, 0.0, 0.0, 0.25, 0.25]
    )
    assert probabilities.sum() == pytest.approx(1.0, abs=1e-12)
    assert joint_probabilities(model, records).equals(probabilities)


def test_rejects_non_dataframe_and_null_records() -> None:
    """Reject non-frame records and missing cells rather than silently assigning zero."""
    model = fit_categorical_model(pd.DataFrame({"a": ["x", "y"]}, dtype="string"))
    with pytest.raises(TypeError):
        joint_probabilities(model, ["x"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        joint_probabilities(model, pd.DataFrame({"a": [None]}, dtype="string"))


def test_balanced_xor_assigns_positive_q_to_unobserved_cells() -> None:
    """Show uniform tree Q on eight cells despite only four observed XOR cells."""
    rows = [(str(a), str(b), str(a ^ b)) for a, b in product((0, 1), repeat=2)]
    training = pd.DataFrame(rows, columns=["a", "b", "c"], dtype="string")
    model = fit_categorical_model(training)
    records = pd.DataFrame(
        list(product(("0", "1"), repeat=3)), columns=training.columns, dtype="string"
    )
    probabilities = joint_probabilities(model, records)
    assert probabilities.tolist() == pytest.approx([0.125] * 8)
    observed = set(training.itertuples(index=False, name=None))
    unseen = [
        value
        for row, value in zip(
            records.itertuples(index=False, name=None), probabilities, strict=True
        )
        if row not in observed
    ]
    assert len(unseen) == 4
    assert sum(unseen) == pytest.approx(0.5)
