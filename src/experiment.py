"""Run and persist a local, explicitly configured Chow–Liu experiment."""

import hashlib
import json
import logging
import platform
import subprocess
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from cbs_synth.chow_liu import ChowLiuModel
from cbs_synth.data import ColumnSchema, confirm_schema, load_csv
from cbs_synth.evaluation import ExactMatchCount, count_exact_matches
from cbs_synth.logging_setup import configure_logging


@dataclass(frozen=True)
class ExperimentConfig:
    """Hold explicit local CSV, workspace, selected fields, sample count and seed."""

    workspace: Path
    input_csv: Path
    delimiter: str
    selected_columns: tuple[str, ...]
    sample_size: int
    sample_seed: int
    model: str = "chow_liu"


@dataclass(frozen=True)
class ExperimentResult:
    """Expose an internal run directory, data, fitted model and exact-match count."""

    run_directory: Path
    source_data: pd.DataFrame
    synthetic_data: pd.DataFrame
    model: ChowLiuModel
    matches: ExactMatchCount


class ExperimentFailure(RuntimeError):
    """Report a failed local experiment without exposing source values."""

    def __init__(self, run_directory: Path, status_saved: bool) -> None:
        """Record the incomplete run path and whether failure status was saved."""
        self.run_directory = run_directory
        self.status_saved = status_saved
        message = "Experiment failed; the local run is incomplete"
        if not status_saved:
            message = "Experiment failed; failure status could not be fully saved"
        super().__init__(message)


def project_directory() -> Path:
    """Return the installed project's resolved root; take no inputs and write nothing."""
    return Path(__file__).resolve().parent.parent


def check_output_path(path: Path, root: Path) -> None:
    """Reject paths outside root or containing symlinks; return nothing and write nothing."""
    if not path.is_relative_to(root):
        raise ValueError("Experiment output must stay inside the project")
    current = root
    for component in path.relative_to(root).parts:
        current = current / component
        if current.is_symlink():
            raise ValueError("Experiment output cannot use symbolic links")


def validate_config(
    config: ExperimentConfig, columns: tuple[ColumnSchema, ...], root: Path
) -> tuple[Path, Path]:
    """Validate explicit config and schema against root and return workspace and CSV paths.

    Only the project root and its .local subdirectories are valid workspaces so
    output remains Git-ignored. Reject invalid selections, samples and escaped
    input paths before reserving a run. This function does not write files.
    """
    if not isinstance(config, ExperimentConfig):
        raise TypeError("Experiment configuration is required")
    if not isinstance(config.workspace, Path) or not isinstance(config.input_csv, Path):
        raise TypeError("Workspace and CSV input must be paths")
    workspace = config.workspace.resolve()
    local = root / ".local"
    if workspace != root and not workspace.is_relative_to(local):
        raise ValueError("Experiment workspace must be the project root or .local")
    check_output_path(workspace, root)
    source = config.input_csv.resolve()
    if not source.is_relative_to(root) or not source.is_file():
        raise ValueError("Input CSV must be an existing project-local file")
    if config.model != "chow_liu":
        raise ValueError("Unsupported experiment model")
    if (
        isinstance(config.sample_size, bool)
        or not isinstance(config.sample_size, int)
        or config.sample_size < 1
    ):
        raise ValueError("Sample size must be a positive integer")
    if isinstance(config.sample_seed, bool) or not isinstance(config.sample_seed, int):
        raise TypeError("Sampling seed must be an integer")
    if not isinstance(columns, tuple) or any(
        not isinstance(column, ColumnSchema) for column in columns
    ):
        raise TypeError("Explicit column schema is required")
    if (
        not config.selected_columns
        or tuple(column.name for column in columns) != config.selected_columns
    ):
        raise ValueError("Selected columns must match the explicit schema")
    return workspace, source


def reserve_run(workspace: Path, root: Path) -> tuple[Path, datetime]:
    """Reserve a unique ignored Chow–Liu run under workspace and return path and time.

    The run directory is created exclusively before fitting; collisions receive a
    numeric suffix. Raise OSError if it cannot be reserved. No records are written.
    """
    now = datetime.now().astimezone()
    day = workspace / "experiments" / now.strftime("%Y-%m-%d")
    check_output_path(day, root)
    day.mkdir(parents=True, exist_ok=True)
    run_id = now.strftime("%H-%M-%S-%f")
    for number in range(1000):
        candidate = day / (run_id if number == 0 else f"{run_id}-{number}")
        try:
            candidate.mkdir(exist_ok=False)
        except FileExistsError:
            continue
        run = candidate / "chow_liu"
        run.mkdir(exist_ok=False)
        return run, now
    raise OSError("Unable to reserve a unique experiment")


def write_json(path: Path, value: object) -> None:
    """Write finite JSON to a local path; return nothing and propagate write errors."""
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def code_revision(root: Path) -> tuple[str | None, bool | None]:
    """Return local Git revision and dirty status, or None values if unavailable.

    root is the project directory; no Git output or source values are logged.
    This function reads repository metadata and does not modify files.
    """
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout
        return revision, bool(status)
    except (OSError, subprocess.SubprocessError):
        return None, None


def append_failed_experiment(root: Path, run: Path, revision: str | None) -> None:
    """Append a sanitized failed-run record in root; return nothing or raise OSError.

    run identifies the internal evidence directory; revision is the code hash
    when available. No record values, seeds or raw exceptions are written.
    """
    journal = root / "FAILED_EXPERIMENTS.md"
    if journal.is_symlink():
        raise OSError("Failure journal cannot be a symbolic link")
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    entry = (
        f"\n- {timestamp} | Run: {run.relative_to(root)} | Code: {revision or 'unavailable'} "
        "| Model: chow_liu | Hypothesis/threshold: not applicable to execution "
        "| Result/uncertainty: unavailable | Failure type: execution or persistence "
        "| Evidence: internal run directory | Cause: unconfirmed "
        "| Next: inspect local status and configuration | Disposition: unresolved\n"
    )
    with journal.open("a", encoding="utf-8") as stream:
        stream.write(entry)


def run_experiment(
    config: ExperimentConfig,
    columns: tuple[ColumnSchema, ...],
    missing_values: Mapping[str, tuple[str | int | float | bool, ...]],
) -> ExperimentResult:
    """Fit, sample, evaluate and persist one internal CSV experiment explicitly.

    config selects a local workspace, source, columns, row count and research seed.
    columns is the explicitly confirmed categorical schema; missing_values maps
    selected or source columns to known typed missing markers. Reserve an ignored
    run before fitting, save the unchanged source, settings, schema, fitted state,
    generated CSV, exact-match count, environment, revision and sanitized log,
    then reopen generated data and model to verify replay. Return in-memory results.
    A failed or incomplete run raises ExperimentFailure and attempts to record its
    status and a sanitized failure journal entry; invalid configuration raises early.
    """
    root = project_directory().resolve()
    workspace, source = validate_config(config, columns, root)
    run, started = reserve_run(workspace, root)
    revision, dirty = code_revision(root)
    manifest: dict[str, Any] = {
        "status": "incomplete",
        "started_at": started.isoformat(timespec="seconds"),
        "model": config.model,
        "code_revision": revision,
        "code_dirty": dirty,
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "platform": platform.platform(),
        "device": "cpu",
        "fit_seed": None,
        "evaluation_seed": None,
    }
    logger: logging.Logger | None = None
    try:
        write_json(run / "manifest.json", manifest)
        logger = configure_logging(run / "logs")
        logger.info("Starting local experiment")
        raw = source.read_bytes()
        snapshot = run / "source.csv"
        snapshot.write_bytes(raw)
        loaded = load_csv(
            snapshot, config.delimiter, config.selected_columns, missing_values
        )
        manifest["source_rows"] = loaded.metadata.row_count
        manifest["source_columns"] = len(loaded.metadata.columns)
        manifest["unavailable"] = {
            "training_history": "not applicable to Chow–Liu",
            "fit_seed": "fitting is deterministic",
            "evaluation_seed": "exact-match counting is deterministic",
            "holdout": "not specified for this input workflow",
            "plots": "not implemented at this stage",
        }
        selected = loaded.frame.loc[:, list(config.selected_columns)].copy()
        selected_missing = {
            name: tokens
            for name, tokens in missing_values.items()
            if name in config.selected_columns
        }
        confirmed = confirm_schema(selected, columns, selected_missing)
        model = ChowLiuModel().fit(confirmed)
        synthetic = model.sample(config.sample_size, seed=config.sample_seed)
        matches = count_exact_matches(confirmed.data, synthetic)
        settings = {
            "model": config.model,
            "source_relative_path": str(source.relative_to(root)),
            "source_sha256": hashlib.sha256(raw).hexdigest(),
            "delimiter": config.delimiter,
            "selected_columns": list(config.selected_columns),
            "sample_size": config.sample_size,
            "sample_seed": config.sample_seed,
            "missing_values": dict(missing_values),
        }
        write_json(run / "settings.json", settings)
        write_json(run / "schema.json", [asdict(column) for column in columns])
        write_json(run / "model.json", model.to_state())
        write_json(run / "metrics.json", asdict(matches))
        confirmed.data.to_csv(run / "analysis.csv", index=False)
        synthetic.to_csv(run / "synthetic.csv", index=False)
        restored = ChowLiuModel.from_state(
            json.loads((run / "model.json").read_text(encoding="utf-8"))
        )
        if not restored.sample(config.sample_size, seed=config.sample_seed).equals(
            synthetic
        ):
            raise ValueError("Model replay verification failed")
        reopened = load_csv(
            run / "synthetic.csv", ",", tuple(synthetic.columns), {}
        ).frame
        if not reopened.equals(synthetic):
            raise ValueError("Synthetic data reload verification failed")
        analysis = load_csv(
            run / "analysis.csv", ",", tuple(confirmed.data.columns), {}
        ).frame
        if not analysis.equals(confirmed.data):
            raise ValueError("Analysis data reload verification failed")
        for name in ("settings.json", "schema.json", "metrics.json"):
            json.loads((run / name).read_text(encoding="utf-8"))
        if (
            hashlib.sha256(snapshot.read_bytes()).hexdigest()
            != settings["source_sha256"]
        ):
            raise ValueError("Source snapshot verification failed")
        logger.info("Local experiment artifacts verified")
        if not (run / "logs" / "cbs_synth.log").read_text(encoding="utf-8"):
            raise ValueError("Experiment log verification failed")
        manifest["status"] = "complete"
        manifest["finished_at"] = (
            datetime.now().astimezone().isoformat(timespec="seconds")
        )
        write_json(run / "manifest.json", manifest)
        if json.loads((run / "manifest.json").read_text(encoding="utf-8")) != manifest:
            raise ValueError("Experiment manifest verification failed")
        return ExperimentResult(run, confirmed.data, synthetic, model, matches)
    except Exception:  # noqa: BLE001 - record every failed run without leaking values.
        if logger is not None:
            logger.error("Local experiment failed")
        manifest["status"] = "failed"
        manifest["finished_at"] = (
            datetime.now().astimezone().isoformat(timespec="seconds")
        )
        try:
            write_json(run / "manifest.json", manifest)
            append_failed_experiment(root, run, revision)
        except (OSError, ValueError):
            raise ExperimentFailure(run, False) from None
        raise ExperimentFailure(run, True) from None
