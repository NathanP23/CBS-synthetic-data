"""Known-answer checks for input loading and explicit schema confirmation."""

from pathlib import Path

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
        load_dataframe(source, missing_values=())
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
        missing_values=(),
    )
    assert frame.shape == (2, 3)
    assert frame.columns.tolist() == ["record_id", "city_code", "school"]
    assert frame["record_id"].tolist() == ["001", "002"]
    proposal = propose_schema(frame, missing_values=())
    assert proposal.row_count == 2
    assert all(
        column.statistical_type == "unconfirmed" and not column.roles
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
        missing_values=(),
    )
    assert confirmed.data.columns.tolist() == ["city_code", "school"]
    assert confirmed.data["city_code"].tolist() == ["1", "2"]
    assert frame["record_id"].tolist() == ["001", "002"]


def test_csv_distinguishes_explicit_missing_tokens(tmp_path: Path) -> None:
    """Preserve empty and NA labels unless the caller explicitly marks them missing. No return value."""
    path = tmp_path / "input.csv"
    path.write_text("label;value\nNA;\n", encoding="utf-8")
    frame = load_csv(
        path, delimiter=";", required_columns=("label", "value"), missing_values=()
    )
    assert frame.iloc[0].tolist() == ["NA", ""]
    with pytest.raises(ValueError, match=r"1: 1, 2: 1"):
        load_csv(
            path,
            delimiter=";",
            required_columns=("label", "value"),
            missing_values=("NA", ""),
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
            path, delimiter=delimiter, required_columns=required, missing_values=()
        )


def test_single_column_csv_is_valid(tmp_path: Path) -> None:
    """Accept a genuine single-column CSV when its required header matches. No return value."""
    path = tmp_path / "input.csv"
    path.write_text("code\n001\n", encoding="utf-8")
    assert load_csv(path, delimiter=",", required_columns=("code",), missing_values=())[
        "code"
    ].tolist() == ["001"]


def test_invalid_dataframe_shapes_and_columns() -> None:
    """Reject empty and duplicate-column inputs rather than dropping content. No return value."""
    with pytest.raises(ValueError):
        load_dataframe(pd.DataFrame(), missing_values=())
    with pytest.raises(ValueError):
        load_dataframe(pd.DataFrame([[1, 2]], columns=["a", "a"]), missing_values=())


def test_numeric_code_requires_confirmation_and_preserves_source() -> None:
    """Keep a numeric code unconfirmed until explicitly marked categorical. No return value."""
    source = pd.DataFrame({"code": [1, 2]})
    copy = load_dataframe(source, missing_values=())
    proposal = propose_schema(copy, missing_values=())
    assert proposal.columns[0].statistical_type == "unconfirmed"
    assert proposal.warnings
    result = confirm_schema(
        copy,
        (ColumnSchema("code", "int64", "categorical", ("feature",)),),
        missing_values=(),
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
        confirm_schema(pd.DataFrame({"a": [1, 2]}), schema, missing_values=())


def test_weight_requires_explicit_unweighted_scope() -> None:
    """Require an explicit unweighted acknowledgement for weight columns. No return value."""
    frame = pd.DataFrame({"value": [1, 2], "weight": [3, 4]})
    columns = (
        ColumnSchema("value", "int64", "numeric", ("feature",)),
        ColumnSchema("weight", "int64", "numeric", ("weight",)),
    )
    with pytest.raises(ValueError, match="unweighted"):
        confirm_schema(frame, columns, missing_values=())
    result = confirm_schema(frame, columns, missing_values=(), unweighted=True)
    assert result.data.columns.tolist() == ["value"]


def test_declared_missing_tokens_checked_again_at_confirmation() -> None:
    """Reject an explicitly missing token even if a caller bypasses loading. No return value."""
    frame = pd.DataFrame({"label": ["MISSING"]})
    with pytest.raises(ValueError, match="1: 1"):
        propose_schema(frame, missing_values=("MISSING",))
    with pytest.raises(ValueError, match="1: 1"):
        confirm_schema(
            frame,
            (ColumnSchema("label", "str", "categorical", ("feature",)),),
            missing_values=("MISSING",),
        )


def test_csv_invalid_arguments_and_unreadable_input(tmp_path: Path) -> None:
    """Reject invalid delimiters, required columns and nonexistent CSV paths. No return value."""
    path = tmp_path / "absent.csv"
    with pytest.raises(ValueError, match="delimiter"):
        load_csv(path, delimiter="::", required_columns=("a",), missing_values=())
    with pytest.raises(ValueError, match="Required columns"):
        load_csv(path, delimiter=",", required_columns=(), missing_values=())
    with pytest.raises(ValueError, match="Unable to read"):
        load_csv(path, delimiter=",", required_columns=("a",), missing_values=())


def test_csv_rejects_empty_file_and_header(tmp_path: Path) -> None:
    """Reject an empty CSV or an empty header without exposing input values. No return value."""
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="header and rows"):
        load_csv(path, delimiter=",", required_columns=("a",), missing_values=())
    path.write_text(",b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="header"):
        load_csv(path, delimiter=",", required_columns=("b",), missing_values=())


def test_invalid_object_and_missing_tokens() -> None:
    """Reject a non-frame and malformed missing-token declarations. No return value."""
    with pytest.raises(TypeError, match="DataFrame"):
        load_dataframe(None, missing_values=())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tokens"):
        load_dataframe(pd.DataFrame({"a": [1]}), missing_values=(1,))  # type: ignore[arg-type]


def test_wrong_schema_size_and_entry_type() -> None:
    """Reject schemas with the wrong size or entries that are not schema objects. No return value."""
    frame = pd.DataFrame({"a": [1]})
    with pytest.raises(ValueError, match="every column"):
        confirm_schema(frame, (), missing_values=())
    with pytest.raises(TypeError, match="ColumnSchema"):
        confirm_schema(frame, (None,), missing_values=())  # type: ignore[arg-type]


def test_numeric_schema_requires_numeric_dtype() -> None:
    """Reject a numeric interpretation for string data without coercing it. No return value."""
    frame = pd.DataFrame({"a": ["001"]}, dtype="string")
    with pytest.raises(ValueError, match="numeric dtype"):
        confirm_schema(
            frame,
            (ColumnSchema("a", "string", "numeric", ("feature",)),),
            missing_values=(),
        )


def test_unweighted_scope_requires_boolean() -> None:
    """Reject truthy non-booleans so weight handling is explicitly confirmed. No return value."""
    frame = pd.DataFrame({"a": [1]})
    schema = (ColumnSchema("a", "int64", "numeric", ("feature",)),)
    with pytest.raises(TypeError, match="boolean"):
        confirm_schema(frame, schema, missing_values=(), unweighted="yes")  # type: ignore[arg-type]


def test_errors_do_not_reveal_data_values() -> None:
    """Report column position and missing count without printing declared tokens. No return value."""
    frame = pd.DataFrame({"a": ["secret-example"]})
    with pytest.raises(ValueError) as raised:
        load_dataframe(frame, missing_values=("secret-example",))
    assert "secret-example" not in str(raised.value)
    assert "1: 1" in str(raised.value)
