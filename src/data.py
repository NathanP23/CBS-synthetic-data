"""Load complete tabular inputs and require explicit schema decisions."""

import csv
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class ColumnSchema:
    """Describe one column's dtype, statistical interpretation, roles and units."""

    name: str
    technical_dtype: str
    statistical_type: str
    roles: tuple[str, ...]
    units: str | None = None


@dataclass(frozen=True)
class SchemaProposal:
    """Expose the row count, unconfirmed columns and warnings for review."""

    row_count: int
    columns: tuple[ColumnSchema, ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class ConfirmedData:
    """Pair a copied feature-only table with all explicitly confirmed columns."""

    data: pd.DataFrame
    columns: tuple[ColumnSchema, ...]


def load_dataframe(
    frame: pd.DataFrame, missing_values: tuple[str, ...]
) -> pd.DataFrame:
    """Validate and copy a nonempty frame, rejecting nulls and declared missing tokens.

    missing_values contains exact string tokens chosen by the caller, not implicit
    defaults. Return a deep copy with all rows and columns, unchanged. Raise
    ValueError for invalid inputs or missing cells and TypeError for non-frames.
    Missing counts use 1-based column positions without disclosing cell values.
    No files are read or written.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Input must be a DataFrame")
    if not isinstance(missing_values, tuple) or any(
        not isinstance(value, str) for value in missing_values
    ):
        raise ValueError("Missing-value tokens must be a tuple of strings")
    if frame.shape[0] == 0 or frame.shape[1] == 0:
        raise ValueError("Input must contain rows and columns")
    if not frame.columns.is_unique or any(
        not isinstance(name, str) or not name for name in frame.columns
    ):
        raise ValueError("Column names must be nonempty, unique strings")
    missing_counts = []
    for position in range(frame.shape[1]):
        column = frame.iloc[:, position]
        missing = column.isna() | column.isin(missing_values)
        count = int(missing.sum())
        if count:
            missing_counts.append(f"{position + 1}: {count}")
    if missing_counts:
        raise ValueError(
            "Missing values by column position: " + ", ".join(missing_counts)
        )
    return frame.copy(deep=True)


def load_csv(
    path: Path,
    delimiter: str,
    required_columns: tuple[str, ...],
    missing_values: tuple[str, ...],
) -> pd.DataFrame:
    """Read UTF-8 CSV as strings, preserving codes, then validate required columns.

    path is an input file; delimiter is one explicit character. required_columns
    are names expected in the header, used to detect a wrong delimiter without
    rejecting valid single-column files. missing_values declares exact tokens.
    Return all rows and columns as a new frame. Reject duplicate headers, malformed
    rows, absent required columns, missing cells and unreadable files with ValueError.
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
    return load_dataframe(frame, missing_values)


def propose_schema(
    frame: pd.DataFrame, missing_values: tuple[str, ...]
) -> SchemaProposal:
    """Return column dtypes and unconfirmed statistical types and roles for review.

    frame is a complete table and missing_values lists exact missing tokens.
    Values are not interpreted as numeric codes or identifiers. The returned
    proposal contains metadata only and a warning, not
    inferred feature roles. Raise ValueError if frame is invalid or contains nulls.
    """
    checked = load_dataframe(frame, missing_values=missing_values)
    columns = tuple(
        ColumnSchema(str(name), str(checked[name].dtype), "unconfirmed", ())
        for name in checked.columns
    )
    return SchemaProposal(
        row_count=len(checked),
        columns=columns,
        warnings=("Statistical types and roles require explicit confirmation.",),
    )


def confirm_schema(
    frame: pd.DataFrame,
    columns: tuple[ColumnSchema, ...],
    missing_values: tuple[str, ...],
    *,
    unweighted: bool = False,
) -> ConfirmedData:
    """Validate explicit columns and return a copy containing only feature columns.

    columns must cover the input in order, match technical dtypes, specify numeric
    or categorical statistical types and at least one known role per column. Direct
    identifiers and excluded columns cannot be features; compatible roles may be
    combined. missing_values lists exact missing tokens. Set unweighted=True to
    explicitly acknowledge an unweighted scope when weight columns are present.
    Numeric types require numeric data without implicit conversion.
    Raise ValueError on incomplete, contradictory or incompatible confirmation and
    TypeError for invalid input types.
    """
    checked = load_dataframe(frame, missing_values=missing_values)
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
