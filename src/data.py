"""Load complete tabular inputs and require explicit schema decisions."""

import csv
import math
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class InputMetadata:
    """Describe source kind, row count, columns and optional CSV delimiter."""

    source_kind: str
    row_count: int
    columns: tuple[str, ...]
    delimiter: str | None = None


@dataclass(frozen=True)
class LoadedData:
    """Pair a copied input frame with metadata that excludes record values and paths."""

    frame: pd.DataFrame
    metadata: InputMetadata


@dataclass(frozen=True)
class ColumnSchema:
    """Describe one explicitly confirmed column's dtype, type, roles and units."""

    name: str
    technical_dtype: str
    statistical_type: str
    roles: tuple[str, ...]
    units: str | None = None


@dataclass(frozen=True)
class ColumnProposal:
    """Describe nonbinding type alternatives and suggested roles for one column."""

    name: str
    technical_dtype: str
    suggested_statistical_types: tuple[str, ...]
    suggested_roles: tuple[str, ...]


@dataclass(frozen=True)
class SchemaProposal:
    """Expose row count, reviewable column suggestions and warnings."""

    row_count: int
    columns: tuple[ColumnProposal, ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class ConfirmedData:
    """Pair a copied feature-only table with all explicitly confirmed columns."""

    data: pd.DataFrame
    columns: tuple[ColumnSchema, ...]


def scalar_kind(value: object) -> str | None:
    """Classify scalar value into bool, int, float or text without coercing it.

    Supports corresponding NumPy scalar types through pandas' scalar predicates.
    Return the family name or None for unsupported inputs; perform no I/O.
    """
    if pd.api.types.is_bool(value):
        return "bool"
    if pd.api.types.is_integer(value):
        return "int"
    if pd.api.types.is_float(value):
        return "float"
    if isinstance(value, str):
        return "str"
    return None


def validate_dataframe(
    frame: pd.DataFrame,
    missing_values: Mapping[str, tuple[str | int | float | bool, ...]],
) -> pd.DataFrame:
    """Validate a complete frame against typed, per-column missing tokens and copy it.

    missing_values maps column names to explicit tuples of string, integer, float
    or boolean tokens; comparisons require matching scalar families, without
    numeric/string or boolean/integer coercion. Corresponding NumPy and Python
    scalars share a family. Reject token families absent from the column while
    allowing a compatible token value that does not occur. Nulls and nonfinite
    numeric values are rejected, including numeric scalars in object columns. Return
    all rows and columns unchanged. Reject invalid schemas and missing cells with
    ValueError and non-frames with TypeError. Report 1-based column positions and
    counts without record values. Read and write no files.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Input must be a DataFrame")
    if frame.shape[0] == 0 or frame.shape[1] == 0:
        raise ValueError("Input must contain rows and columns")
    if not frame.columns.is_unique or any(
        not isinstance(name, str) or not name for name in frame.columns
    ):
        raise ValueError("Column names must be nonempty, unique strings")
    if not isinstance(missing_values, Mapping):
        raise TypeError("Missing-value tokens must be a per-column mapping")
    if any(
        not isinstance(name, str) or name not in frame.columns
        for name in missing_values
    ):
        raise ValueError("Missing-value declarations must name input columns")
    for tokens in missing_values.values():
        if not isinstance(tokens, tuple) or any(
            type(token) not in (str, int, float, bool)
            or (type(token) is float and not math.isfinite(token))
            for token in tokens
        ):
            raise ValueError(
                "Missing-value declarations must contain finite scalar tokens"
            )
    missing_counts = []
    nonfinite_counts = []
    incompatible_positions = []
    for position in range(frame.shape[1]):
        column = frame.iloc[:, position]
        tokens = missing_values.get(frame.columns[position], ())
        missing = column.isna().tolist()
        values = column.tolist()
        kinds = {
            scalar_kind(value)
            for value, is_null in zip(values, missing, strict=True)
            if not is_null
        }
        if any(scalar_kind(token) not in kinds for token in tokens):
            incompatible_positions.append(str(position + 1))
        count = sum(
            1
            for value, is_null in zip(values, missing, strict=True)
            if is_null
            or any(
                scalar_kind(value) == scalar_kind(token) and value == token
                for token in tokens
            )
        )
        if count:
            missing_counts.append(f"{position + 1}: {count}")
        nonfinite_count = sum(
            1
            for value, is_null in zip(values, missing, strict=True)
            if not is_null
            and pd.api.types.is_number(value)
            and (
                getattr(value, "real", value) in (math.inf, -math.inf)
                or getattr(value, "imag", 0) in (math.inf, -math.inf)
            )
        )
        if nonfinite_count:
            nonfinite_counts.append(f"{position + 1}: {nonfinite_count}")
    if missing_counts:
        raise ValueError(
            "Missing values by column position: " + ", ".join(missing_counts)
        )
    if nonfinite_counts:
        raise ValueError(
            "Nonfinite numeric values by column position: "
            + ", ".join(nonfinite_counts)
        )
    if incompatible_positions:
        raise ValueError(
            "Missing-value token type incompatible with column positions: "
            + ", ".join(incompatible_positions)
        )
    return frame.copy(deep=True)


def load_dataframe(
    frame: pd.DataFrame,
    missing_values: Mapping[str, tuple[str | int | float | bool, ...]],
) -> LoadedData:
    """Validate and copy frame with explicit missing tokens, returning input metadata.

    missing_values maps columns to exact typed tokens. The result preserves every
    row and column and identifies the source as a DataFrame without saving values.
    Validation raises ValueError or TypeError. No files are read or written.
    """
    checked = validate_dataframe(frame, missing_values)
    metadata = InputMetadata("dataframe", len(checked), tuple(checked.columns))
    return LoadedData(checked, metadata)


def load_csv(
    path: Path,
    delimiter: str,
    required_columns: tuple[str, ...],
    missing_values: Mapping[str, tuple[str | int | float | bool, ...]],
) -> LoadedData:
    """Read UTF-8 CSV as strings and return all rows with source metadata.

    path is an input file; delimiter is one explicit character. required_columns
    identifies expected header fields without rejecting single-column files.
    missing_values declares exact typed tokens per column. Preserve labels and
    codes, rejecting duplicate headers, malformed rows, missing fields or records
    and unreadable files with ValueError. No path or record values enter metadata.
    """
    if not isinstance(delimiter, str) or len(delimiter) != 1 or delimiter in "\r\n\0":
        raise ValueError("CSV delimiter must be one non-newline character")
    if (
        not isinstance(required_columns, tuple)
        or not required_columns
        or any(not isinstance(name, str) or not name for name in required_columns)
        or len(set(required_columns)) != len(required_columns)
    ):
        raise ValueError("Required columns must be a nonempty tuple of unique names")
    try:
        with path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source, delimiter=delimiter, strict=True)
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error):
        raise ValueError("Unable to read CSV input") from None
    if not rows:
        raise ValueError("CSV must have a header and rows")
    header = rows[0]
    if (
        not header
        or any(not name for name in header)
        or len(set(header)) != len(header)
    ):
        raise ValueError("CSV header must contain unique, nonempty names")
    if not set(required_columns).issubset(header):
        raise ValueError("CSV header does not contain all required columns")
    if any(len(row) != len(header) for row in rows[1:]):
        raise ValueError("CSV rows must have the same width as the header")
    frame = pd.DataFrame(rows[1:], columns=header, dtype="string")
    checked = validate_dataframe(frame, missing_values)
    return LoadedData(
        checked, InputMetadata("csv", len(checked), tuple(header), delimiter)
    )


def convert_numeric_columns(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
    missing_values: Mapping[str, tuple[str | int | float | bool, ...]],
) -> pd.DataFrame:
    """Return a copy with explicitly selected columns converted to float64.

    columns contains unique names in a complete frame. Other columns and all
    rows are preserved. IEEE 754 binary64 values may approximate decimal inputs
    such as 0.1 and round integers above 2**53; callers explicitly choose this
    conversion. Reject nonnumeric, nonfinite and nonzero-underflow values without
    exposing them. missing_values maps column names to typed source tokens checked
    before conversion. For converted columns, source tokens are not applied to
    float64 values; the caller must explicitly validate float tokens afterward.
    Unselected columns retain their declared tokens. Return a new frame; write no files.
    """
    checked = validate_dataframe(frame, missing_values)
    if (
        not isinstance(columns, tuple)
        or not columns
        or any(
            not isinstance(name, str) or name not in checked.columns for name in columns
        )
        or len(set(columns)) != len(columns)
    ):
        raise ValueError("Numeric columns must be unique existing names")
    for name in columns:
        converted_values = []
        try:
            for value in checked[name].tolist():
                if scalar_kind(value) not in {"str", "int", "float"}:
                    raise TypeError("Unsupported numeric value")
                decimal_value = Decimal(str(value))
                number = float(value)
                if not decimal_value.is_finite() or not math.isfinite(number):
                    raise ValueError("Nonfinite numeric value")
                if decimal_value != 0 and number == 0:
                    raise ValueError("Numeric underflow")
                converted_values.append(number)
        except (ValueError, TypeError, OverflowError, InvalidOperation):
            raise ValueError(
                "Numeric conversion requires finite numeric values"
            ) from None
        checked[name] = pd.Series(
            converted_values, index=checked.index, dtype="float64"
        )
    remaining_tokens = {
        name: tokens for name, tokens in missing_values.items() if name not in columns
    }
    return validate_dataframe(checked, remaining_tokens)


def propose_schema(
    frame: pd.DataFrame,
    missing_values: Mapping[str, tuple[str | int | float | bool, ...]],
) -> SchemaProposal:
    """Return nonbinding statistical type alternatives and feature role suggestions.

    frame is a complete table and missing_values specifies exact column tokens.
    Dtypes only guide ordering: numeric dtypes can still contain categorical codes,
    and string dtypes can contain numeric text. Identifier and sensitive roles
    cannot be inferred. Proposals are separate from confirmed ColumnSchema objects.
    Raise ValueError or TypeError for invalid inputs; do not modify the frame.
    """
    checked = validate_dataframe(frame, missing_values)
    columns = tuple(
        ColumnProposal(
            str(name),
            str(checked[name].dtype),
            ("numeric", "categorical")
            if pd.api.types.is_numeric_dtype(checked[name])
            else ("categorical", "numeric"),
            ("feature",),
        )
        for name in checked.columns
    )
    return SchemaProposal(
        len(checked),
        columns,
        (
            (
                "Suggestions are unconfirmed; numeric dtypes may be categorical codes. "
                "Review each type and all roles, including identifiers and sensitive fields."
            ),
        ),
    )


def confirm_schema(
    frame: pd.DataFrame,
    columns: tuple[ColumnSchema, ...],
    missing_values: Mapping[str, tuple[str | int | float | bool, ...]],
    *,
    unweighted: bool = False,
) -> ConfirmedData:
    """Validate explicit schema choices and return a copied feature-only table.

    columns covers the frame in order with matching technical dtypes, confirmed
    numeric or categorical types, and known roles. Identifiers and excluded fields
    cannot be features. missing_values specifies exact typed tokens per column.
    unweighted=True acknowledges unweighted analysis when weights are present.
    Numeric types require numeric dtypes without implicit conversion. Reject
    incomplete, contradictory or incompatible inputs with ValueError or TypeError.
    """
    checked = validate_dataframe(frame, missing_values)
    if not isinstance(unweighted, bool):
        raise TypeError("Unweighted scope must be a boolean")
    if not isinstance(columns, tuple) or len(columns) != len(checked.columns):
        raise ValueError("Schema must confirm every column in order")
    supported_roles = {
        "feature",
        "identifier",
        "excluded",
        "quasi_identifier",
        "sensitive",
        "weight",
    }
    feature_names = []
    for index, column in enumerate(columns):
        if not isinstance(column, ColumnSchema):
            raise TypeError("Schema entries must be ColumnSchema instances")
        if column.name != checked.columns[index] or column.technical_dtype != str(
            checked.iloc[:, index].dtype
        ):
            raise ValueError(
                "Schema column order or technical dtype does not match input"
            )
        if column.statistical_type not in {"numeric", "categorical"}:
            raise ValueError("Every statistical type must be confirmed")
        if (
            not isinstance(column.roles, tuple)
            or not column.roles
            or len(set(column.roles)) != len(column.roles)
            or not set(column.roles).issubset(supported_roles)
        ):
            raise ValueError("Every column must have valid, distinct roles")
        if "weight" in column.roles and not unweighted:
            raise ValueError("Weight columns require explicit unweighted scope")
        if "feature" in column.roles and (
            {"identifier", "excluded"} & set(column.roles)
        ):
            raise ValueError("Identifiers and excluded columns cannot be features")
        if column.statistical_type == "numeric" and not pd.api.types.is_numeric_dtype(
            checked.iloc[:, index]
        ):
            raise ValueError("Numeric statistical type requires a numeric dtype")
        if "feature" in column.roles:
            feature_names.append(column.name)
    if not feature_names:
        raise ValueError("Schema must include at least one feature")
    return ConfirmedData(
        data=checked.loc[:, feature_names].copy(deep=True), columns=columns
    )
