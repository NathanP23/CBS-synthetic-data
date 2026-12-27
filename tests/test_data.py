"""Known-answer checks for input loading and explicit schema confirmation."""

from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from cbs_synth.data import (
    ColumnSchema,
    confirm_schema,
    load_csv,
    load_dataframe,
    propose_schema,
)
from pandas.testing import assert_frame_equal


def test_dataframe_missing_counts_and_input_unchanged() -> None:
    """Reject known missing counts by column position without changing the input. No return value."""
    source = pd.DataFrame({"a": [1, None, None], "b": [None, 2, 3]})
    original = source.copy(deep=True)
    with pytest.raises(ValueError, match=r"1: 2, 2: 1"):
        load_dataframe(source, missing_values={})
    assert_frame_equal(source, original)


def test_csv_preserves_values_and_confirms_roles(tmp_path: Path) -> None:
    """Keep codes and rows, then select explicit features while excluding an ID. No return value."""
    csv_path = tmp_path / "input.csv"
    csv_path.write_text(
        "record_id;city_code;school\n001;1;GP\n002;2;MS\n", encoding="utf-8"
    )
    frame = load_csv(
        csv_path,
        delimiter=";",
        required_columns=("record_id", "city_code", "school"),
        missing_values={},
    )
    frame = frame.frame
    assert frame.shape == (2, 3)
    assert frame.columns.tolist() == ["record_id", "city_code", "school"]
    assert frame["record_id"].tolist() == ["001", "002"]
    proposal = propose_schema(frame, missing_values={})
    assert proposal.row_count == 2
    assert all(
        column.suggested_statistical_types == ("categorical", "numeric")
        for column in proposal.columns
    )
    confirmed = confirm_schema(
        frame,
        (
            ColumnSchema("record_id", "string", "categorical", ("identifier",)),
            ColumnSchema(
                "city_code", "string", "categorical", ("feature", "quasi_identifier")
            ),
            ColumnSchema("school", "string", "categorical", ("feature",)),
        ),
        missing_values={},
    )
    assert confirmed.data.columns.tolist() == ["city_code", "school"]
    assert confirmed.data["city_code"].tolist() == ["1", "2"]
    assert frame["record_id"].tolist() == ["001", "002"]


def test_csv_distinguishes_explicit_missing_tokens(tmp_path: Path) -> None:
    """Preserve empty and NA labels unless the caller explicitly marks them missing. No return value."""
    path = tmp_path / "input.csv"
    path.write_text("label;value\nNA;\n", encoding="utf-8")
    frame = load_csv(
        path, delimiter=";", required_columns=("label", "value"), missing_values={}
    )
    frame = frame.frame
    assert frame.iloc[0].tolist() == ["NA", ""]
    with pytest.raises(ValueError, match=r"1: 1, 2: 1"):
        load_csv(
            path,
            delimiter=";",
            required_columns=("label", "value"),
            missing_values={"label": ("NA",), "value": ("",)},
        )


@pytest.mark.parametrize(
    "content,delimiter,required",
    [
        ("a;a\n1;2\n", ";", ("a",)),
        ("a;b\n1;2\n", ",", ("a", "b")),
        ("a;b\n1;2;3\n", ";", ("a", "b")),
    ],
)
def test_csv_rejects_malformed_inputs(
    tmp_path: Path, content: str, delimiter: str, required: tuple[str, ...]
) -> None:
    """Reject duplicate headers, a wrong delimiter or inconsistent row widths. No return value."""
    path = tmp_path / "input.csv"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        load_csv(
            path, delimiter=delimiter, required_columns=required, missing_values={}
        )


def test_single_column_csv_is_valid(tmp_path: Path) -> None:
    """Accept a genuine single-column CSV when its required header matches. No return value."""
    path = tmp_path / "input.csv"
    path.write_text("code\n001\n", encoding="utf-8")
    assert load_csv(
        path, delimiter=",", required_columns=("code",), missing_values={}
    ).frame["code"].tolist() == ["001"]


def test_invalid_dataframe_shapes_and_columns() -> None:
    """Reject empty and duplicate-column inputs rather than dropping content. No return value."""
    with pytest.raises(ValueError):
        load_dataframe(pd.DataFrame(), missing_values={})
    with pytest.raises(ValueError):
        load_dataframe(pd.DataFrame([[1, 2]], columns=["a", "a"]), missing_values={})


def test_numeric_code_requires_confirmation_and_preserves_source() -> None:
    """Keep a numeric code unconfirmed until explicitly marked categorical. No return value."""
    source = pd.DataFrame({"code": [1, 2]})
    copy = load_dataframe(source, missing_values={}).frame
    proposal = propose_schema(copy, missing_values={})
    assert proposal.columns[0].suggested_statistical_types == ("numeric", "categorical")
    assert proposal.warnings
    result = confirm_schema(
        copy,
        (ColumnSchema("code", "int64", "categorical", ("feature",)),),
        missing_values={},
    )
    result.data.loc[0, "code"] = 3
    assert source.loc[0, "code"] == 1
    assert copy.loc[0, "code"] == 1


@pytest.mark.parametrize(
    "schema",
    [
        (ColumnSchema("a", "int64", "unconfirmed", ("feature",)),),
        (ColumnSchema("a", "int64", "numeric", ("identifier", "feature")),),
        (ColumnSchema("a", "int64", "numeric", ("excluded", "feature")),),
        (ColumnSchema("a", "int64", "numeric", ()),),
        (ColumnSchema("a", "int64", "numeric", ("identifier",)),),
        (ColumnSchema("other", "int64", "numeric", ("feature",)),),
        (ColumnSchema("a", "string", "numeric", ("feature",)),),
    ],
)
def test_schema_rejects_unconfirmed_or_conflicting_roles(
    schema: tuple[ColumnSchema, ...],
) -> None:
    """Reject incomplete, contradictory or mismatched explicit schema choices. No return value."""
    with pytest.raises(ValueError):
        confirm_schema(pd.DataFrame({"a": [1, 2]}), schema, missing_values={})


def test_weight_requires_explicit_unweighted_scope() -> None:
    """Require an explicit unweighted acknowledgement for weight columns. No return value."""
    frame = pd.DataFrame({"value": [1, 2], "weight": [3, 4]})
    columns = (
        ColumnSchema("value", "int64", "numeric", ("feature",)),
        ColumnSchema("weight", "int64", "numeric", ("weight",)),
    )
    with pytest.raises(ValueError, match="unweighted"):
        confirm_schema(frame, columns, missing_values={})
    result = confirm_schema(frame, columns, missing_values={}, unweighted=True)
    assert result.data.columns.tolist() == ["value"]


def test_declared_missing_tokens_checked_again_at_confirmation() -> None:
    """Reject an explicitly missing token even if a caller bypasses loading. No return value."""
    frame = pd.DataFrame({"label": ["MISSING"]})
    with pytest.raises(ValueError, match="1: 1"):
        propose_schema(frame, missing_values={"label": ("MISSING",)})
    with pytest.raises(ValueError, match="1: 1"):
        confirm_schema(
            frame,
            (ColumnSchema("label", "str", "categorical", ("feature",)),),
            missing_values={"label": ("MISSING",)},
        )


def test_csv_invalid_arguments_and_unreadable_input(tmp_path: Path) -> None:
    """Reject invalid delimiters, required columns and nonexistent CSV paths. No return value."""
    path = tmp_path / "absent.csv"
    with pytest.raises(ValueError, match="delimiter"):
        load_csv(path, delimiter="::", required_columns=("a",), missing_values={})
    with pytest.raises(ValueError, match="Required columns"):
        load_csv(path, delimiter=",", required_columns=(), missing_values={})
    with pytest.raises(ValueError, match="Unable to read"):
        load_csv(path, delimiter=",", required_columns=("a",), missing_values={})


def test_csv_rejects_empty_file_and_header(tmp_path: Path) -> None:
    """Reject an empty CSV or an empty header without exposing input values. No return value."""
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="header and rows"):
        load_csv(path, delimiter=",", required_columns=("a",), missing_values={})
    path.write_text(",b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="header"):
        load_csv(path, delimiter=",", required_columns=("b",), missing_values={})


def test_invalid_object_and_missing_tokens() -> None:
    """Reject a non-frame and malformed missing-token declarations. No return value."""
    with pytest.raises(TypeError, match="DataFrame"):
        load_dataframe(None, missing_values={})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tokens"):
        load_dataframe(pd.DataFrame({"a": [1]}), missing_values={"a": [1]})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="mapping"):
        load_dataframe(pd.DataFrame({"a": [1]}), missing_values=())  # type: ignore[arg-type]


def test_wrong_schema_size_and_entry_type() -> None:
    """Reject schemas with the wrong size or entries that are not schema objects. No return value."""
    frame = pd.DataFrame({"a": [1]})
    with pytest.raises(ValueError, match="every column"):
        confirm_schema(frame, (), missing_values={})
    with pytest.raises(TypeError, match="ColumnSchema"):
        confirm_schema(frame, (None,), missing_values={})  # type: ignore[arg-type]


def test_numeric_schema_requires_numeric_dtype() -> None:
    """Reject a numeric interpretation for string data without coercing it. No return value."""
    frame = pd.DataFrame({"a": ["001"]}, dtype="string")
    with pytest.raises(ValueError, match="numeric dtype"):
        confirm_schema(
            frame,
            (ColumnSchema("a", "string", "numeric", ("feature",)),),
            missing_values={},
        )


def test_unweighted_scope_requires_boolean() -> None:
    """Reject truthy non-booleans so weight handling is explicitly confirmed. No return value."""
    frame = pd.DataFrame({"a": [1]})
    schema = (ColumnSchema("a", "int64", "numeric", ("feature",)),)
    with pytest.raises(TypeError, match="boolean"):
        confirm_schema(frame, schema, missing_values={}, unweighted="yes")  # type: ignore[arg-type]


def test_errors_do_not_reveal_data_values() -> None:
    """Report column position and missing count without printing declared tokens. No return value."""
    frame = pd.DataFrame({"a": ["secret-example"]})
    with pytest.raises(ValueError) as raised:
        load_dataframe(frame, missing_values={"a": ("secret-example",)})
    assert "secret-example" not in str(raised.value)
    assert "1: 1" in str(raised.value)


def test_proposal_suggests_types_and_roles_but_is_not_confirmation() -> None:
    """Offer reviewable alternatives without treating numeric codes as quantitative truth. No return value."""
    frame = pd.DataFrame({"code": [1, 2], "label": ["A", "B"]})
    proposal = propose_schema(frame, missing_values={})
    assert proposal.columns[0].suggested_statistical_types == ("numeric", "categorical")
    assert proposal.columns[1].suggested_statistical_types == ("categorical", "numeric")
    assert proposal.columns[0].suggested_roles == ("feature",)
    assert proposal.warnings
    with pytest.raises(TypeError):
        confirm_schema(frame, proposal.columns, missing_values={})  # type: ignore[arg-type]


def test_numeric_conversion_is_explicit_and_preserves_other_codes() -> None:
    """Convert only selected grades and retain leading zeros in unselected codes. No return value."""
    import cbs_synth.data as input_data

    source = pd.DataFrame(
        {"code": ["001", "002"], "grade": ["12.5", "19"]}, dtype="string"
    )
    result = input_data.convert_numeric_columns(source, ("grade",), missing_values={})
    assert result["code"].tolist() == ["001", "002"]
    assert result["grade"].tolist() == [12.5, 19.0]
    assert source["grade"].tolist() == ["12.5", "19"]
    schema = (
        ColumnSchema("code", "string", "categorical", ("feature",)),
        ColumnSchema("grade", str(result["grade"].dtype), "numeric", ("feature",)),
    )
    assert input_data.confirm_schema(result, schema, missing_values={}).data.shape == (
        2,
        2,
    )


@pytest.mark.parametrize("value", ["secret-invalid", "inf", "1e309", "1e-5000"])
def test_numeric_conversion_rejects_invalid_nonfinite_or_underflow(value: str) -> None:
    """Reject invalid, nonfinite or underflowing inputs without exposing values. No return value."""
    import cbs_synth.data as input_data

    source = pd.DataFrame({"grade": [value]}, dtype="string")
    with pytest.raises(ValueError) as raised:
        input_data.convert_numeric_columns(source, ("grade",), missing_values={})
    assert value not in str(raised.value)
    assert source["grade"].tolist() == [value]


def test_typed_missing_tokens_apply_only_to_the_declared_column() -> None:
    """Reject numeric -9 only where declared and distinguish it from the text '-9'. No return value."""
    frame = pd.DataFrame({"a": [-9, 2], "b": [-9, 3], "c": ["-9", "ok"]})
    with pytest.raises(ValueError, match=r"1: 1") as raised:
        load_dataframe(frame, missing_values={"a": (-9,)})
    assert "2: 1" not in str(raised.value)
    assert "3: 1" not in str(raised.value)
    with pytest.raises(ValueError, match="incompatible"):
        load_dataframe(frame, missing_values={"c": (-9,)})
    result = load_dataframe(frame, missing_values={"c": ("other",)})
    assert result.frame["c"].tolist() == ["-9", "ok"]


def test_adapters_return_minimal_metadata(tmp_path: Path) -> None:
    """Return source kind, dimensions and delimiter without embedding path or records. No return value."""
    path = tmp_path / "example.csv"
    path.write_text("code;value\n001;2\n", encoding="utf-8")
    loaded = load_csv(path, ";", ("code", "value"), missing_values={})
    assert loaded.metadata.source_kind == "csv"
    assert loaded.metadata.row_count == 1
    assert loaded.metadata.columns == ("code", "value")
    assert loaded.metadata.delimiter == ";"
    assert str(path) not in repr(loaded.metadata)
    assert "001" not in repr(loaded.metadata)
    memory = load_dataframe(loaded.frame, missing_values={})
    assert memory.metadata.source_kind == "dataframe"
    assert memory.metadata.delimiter is None


def test_missing_tokens_keep_numeric_types_distinct() -> None:
    """Avoid treating bool, int, float and text tokens as interchangeable. No return value."""
    frame = pd.DataFrame(
        {"integer": [1], "floating": [1.0], "boolean": [True], "text": ["1"]}
    )
    with pytest.raises(ValueError, match="incompatible"):
        load_dataframe(
            frame, {"integer": (1.0,), "floating": (1,), "boolean": (1,), "text": (1,)}
        )
    with pytest.raises(ValueError, match="2: 1"):
        load_dataframe(frame, {"floating": (1.0,)})


def test_per_column_missing_declarations_are_validated_without_exposing_tokens() -> (
    None
):
    """Reject unknown columns and nonfinite tokens without including their values. No return value."""
    frame = pd.DataFrame({"a": [1]})
    with pytest.raises(ValueError, match="name input columns"):
        load_dataframe(frame, {"unknown": (-9,)})
    with pytest.raises(ValueError, match="finite scalar"):
        load_dataframe(frame, {"a": (float("inf"),)})


def test_no_implicit_missing_defaults_during_dataframe_loading() -> None:
    """Preserve empty and NA text values when no missing tokens are declared. No return value."""
    frame = pd.DataFrame({"a": ["", "NA"]})
    assert load_dataframe(frame, {}).frame.equals(frame)


def test_float64_conversion_documents_binary_approximation() -> None:
    """Convert selected decimal values to float64, allowing binary approximation. No return value."""
    import cbs_synth.data as input_data

    frame = pd.DataFrame(
        {"grade": ["0.1", "0.1234567890123456789012345"], "code": ["001", "002"]},
        dtype="string",
    )
    result = input_data.convert_numeric_columns(frame, ("grade",), {})
    assert str(result["grade"].dtype) == "float64"
    assert result["grade"].iloc[0] == 0.1
    assert Decimal.from_float(float(result["grade"].iloc[0])) != Decimal("0.1")
    assert result["code"].tolist() == ["001", "002"]
    assert frame["grade"].tolist() == ["0.1", "0.1234567890123456789012345"]


def test_numeric_conversion_rechecks_typed_missing_tokens_after_conversion() -> None:
    """Reject a numeric missing code explicitly declared for the converted column. No return value."""
    import cbs_synth.data as input_data

    frame = pd.DataFrame({"grade": ["-9", "2"]}, dtype="string")
    converted = input_data.convert_numeric_columns(frame, ("grade",), {})
    with pytest.raises(ValueError, match="1: 1"):
        input_data.validate_dataframe(converted, {"grade": (-9.0,)})


def test_numeric_conversion_rejects_boolean_values_and_invalid_column_choices() -> None:
    """Avoid implicit boolean conversion and reject empty or nonexistent selections. No return value."""
    import cbs_synth.data as input_data

    frame = pd.DataFrame({"grade": [True]})
    for selection in ((), ("missing",), ("grade", "grade")):
        with pytest.raises(ValueError, match="Numeric columns"):
            input_data.convert_numeric_columns(frame, selection, {})
    with pytest.raises(ValueError, match="finite numeric"):
        input_data.convert_numeric_columns(frame, ("grade",), {})


def test_float_conversion_rejects_incompatible_typed_missing_marker() -> None:
    """Reject integer missing markers that cannot match a converted float64 value. No return value."""
    import cbs_synth.data as input_data

    frame = pd.DataFrame({"grade": ["-9"]}, dtype="string")
    with pytest.raises(ValueError, match="incompatible"):
        input_data.convert_numeric_columns(frame, ("grade",), {"grade": (-9,)})


def test_pytest_imports_current_worktree_source() -> None:
    """Ensure pytest exercises this worktree's data module rather than a shared checkout. No return value."""
    import cbs_synth.data as input_data

    assert (
        Path(input_data.__file__).resolve()
        == Path(__file__).resolve().parents[1] / "src" / "data.py"
    )


@pytest.mark.parametrize(
    "value,marker",
    [(np.int64(-9), -9), (np.float64(-9), -9.0), (np.bool_(True), True)],
)
def test_numpy_scalar_matches_same_type_missing_marker(
    value: object, marker: str | float | bool
) -> None:
    """Reject an object-dtype NumPy scalar declared missing using the equivalent Python type. No return value."""
    frame = pd.DataFrame({"a": pd.Series([value], dtype=object)})
    with pytest.raises(ValueError, match="1: 1"):
        load_dataframe(frame, {"a": (marker,)})


@pytest.mark.parametrize(
    "value,marker",
    [
        (np.int64(1), True),
        (np.bool_(True), 1),
        (np.float64(1), 1),
        (np.int64(1), 1.0),
        (np.str_("-9"), -9),
    ],
)
def test_numpy_scalar_does_not_match_different_type_missing_marker(
    value: object, marker: str | float | bool
) -> None:
    """Keep scalar type distinctions instead of coercing unrelated missing tokens. No return value."""
    frame = pd.DataFrame({"a": pd.Series([value], dtype=object)})
    with pytest.raises(ValueError, match="incompatible"):
        load_dataframe(frame, {"a": (marker,)})


def test_incompatible_missing_token_type_is_rejected_without_disclosing_values() -> (
    None
):
    """Reject numeric tokens for text columns instead of silently missing matches. No return value."""
    frame = pd.DataFrame({"code": ["-9", "001"]}, dtype="string")
    with pytest.raises(ValueError, match="incompatible") as raised:
        load_dataframe(frame, {"code": (-9.0,)})
    assert "-9" not in str(raised.value)
    assert "001" not in str(raised.value)


def test_same_type_missing_token_may_be_absent() -> None:
    """Allow a compatible sentinel that simply is not present in the sample. No return value."""
    frame = pd.DataFrame({"code": ["001", "002"]}, dtype="string")
    assert load_dataframe(frame, {"code": ("-9",)}).frame.equals(frame)


def test_mixed_type_column_matches_each_declared_type_separately() -> None:
    """Check only a same-type token matches in a mixed object column. No return value."""
    frame = pd.DataFrame({"code": pd.Series(["-9", -9, 2.0, True], dtype=object)})
    with pytest.raises(ValueError, match="1: 1"):
        load_dataframe(frame, {"code": (-9,)})
    assert load_dataframe(frame, {"code": (False,)}).frame.equals(frame)


def test_conversion_checks_source_markers_and_leaves_float_marker_confirmation_explicit() -> (
    None
):
    """Apply source text markers before conversion; validate float markers separately. No return value."""
    import cbs_synth.data as input_data

    frame = pd.DataFrame({"grade": ["-9", "2"]}, dtype="string")
    with pytest.raises(ValueError, match="1: 1"):
        input_data.convert_numeric_columns(frame, ("grade",), {"grade": ("-9",)})
    converted = input_data.convert_numeric_columns(
        frame, ("grade",), {"grade": ("missing",)}
    )
    with pytest.raises(ValueError, match="1: 1"):
        input_data.validate_dataframe(converted, {"grade": (-9.0,)})


def test_unsupported_scalar_type_does_not_match_declared_marker() -> None:
    """Reject a text marker for a timestamp rather than coercing its value. No return value."""
    frame = pd.DataFrame({"when": [pd.Timestamp("2020-01-01")]})
    with pytest.raises(ValueError, match="incompatible"):
        load_dataframe(frame, {"when": ("2020-01-01",)})


@pytest.mark.parametrize("value", [float("inf"), float("-inf")])
@pytest.mark.parametrize("action", ["load", "proposal", "confirm"])
def test_nonfinite_dataframe_values_are_rejected_at_every_boundary(
    value: float, action: str
) -> None:
    """Reject positive and negative infinity without mutating or exposing records. No return value."""
    frame = pd.DataFrame({"grade": [1.0, value]})
    original = frame.copy(deep=True)
    with pytest.raises(ValueError, match="[Nn]onfinite") as raised:
        if action == "load":
            load_dataframe(frame, {})
        elif action == "proposal":
            propose_schema(frame, {})
        else:
            confirm_schema(
                frame, (ColumnSchema("grade", "float64", "numeric", ("feature",)),), {}
            )
    assert str(value) not in str(raised.value)
    assert_frame_equal(frame, original)


@pytest.mark.parametrize("value", ["inf", "-inf", "1e309", "-1e309"])
def test_csv_nonfinite_numeric_conversion_is_rejected_without_values(
    tmp_path: Path, value: str
) -> None:
    """Preserve raw text until explicit numeric conversion rejects infinities. No return value."""
    import cbs_synth.data as input_data

    path = tmp_path / "input.csv"
    path.write_text("code;grade\n001;" + value + "\n", encoding="utf-8")
    loaded = load_csv(path, ";", ("code", "grade"), {})
    with pytest.raises(ValueError) as raised:
        input_data.convert_numeric_columns(loaded.frame, ("grade",), {})
    assert value not in str(raised.value)
    assert loaded.frame["code"].tolist() == ["001"]
    assert loaded.frame["grade"].tolist() == [value]


@pytest.mark.parametrize(
    "value", [np.float64("inf"), Decimal("-Infinity"), complex(1, float("inf"))]
)
def test_nonfinite_object_numeric_values_are_rejected(value: object) -> None:
    """Reject infinite numeric scalars even in object columns without exposing values. No return value."""
    frame = pd.DataFrame({"grade": pd.Series([value], dtype=object)})
    with pytest.raises(ValueError, match="[Nn]onfinite") as raised:
        load_dataframe(frame, {})
    assert str(value) not in str(raised.value)


def test_literal_infinity_text_is_preserved_as_categorical() -> None:
    """Keep text labels untouched until a user explicitly requests numeric conversion. No return value."""
    frame = pd.DataFrame({"label": ["inf", "-inf"]}, dtype="string")
    assert load_dataframe(frame, {}).frame.equals(frame)


def test_finite_numeric_boundaries_are_preserved() -> None:
    """Accept maximum float64, smallest positive subnormal and large finite integers. No return value."""
    frame = pd.DataFrame(
        {
            "floating": [np.finfo(np.float64).max, np.nextafter(0.0, 1.0)],
            "integer": pd.Series([10**500, -(10**500)], dtype=object),
        }
    )
    assert_frame_equal(load_dataframe(frame, {}).frame, frame)


def test_nonfinite_counts_are_reported_by_column_position() -> None:
    """Report counts by position while withholding the nonfinite values themselves. No return value."""
    frame = pd.DataFrame(
        {"first": [float("inf"), 1.0], "second": [float("-inf"), float("inf")]}
    )
    with pytest.raises(ValueError, match=r"1: 1, 2: 2") as raised:
        load_dataframe(frame, {})
    assert "-inf" not in str(raised.value)
