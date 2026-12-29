"""Continuous Gaussian VAE branch of the internal experiment runner."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from cbs_synth.data import (
    ColumnSchema,
    confirm_schema,
    convert_numeric_columns,
    load_csv,
)
from cbs_synth.evaluation import ExactMatchCount, count_exact_matches
from cbs_synth.experiments.vae_checkpoint import (
    check_checkpoint_path,
    load_vae,
    save_vae,
)
from cbs_synth.models.vae import (
    ELBOResult,
    GaussianVAE,
    cpu_generator,
    decoder_scale,
    train_vae,
)
from cbs_synth.preprocessing.standardization import Standardizer

from ..experiment import ExperimentConfig, write_json


@dataclass(frozen=True)
class VAEExperimentResult:
    """Continuous samples in original units and private fitted CPU state."""

    run_directory: Path
    source_data: pd.DataFrame
    synthetic_data: pd.DataFrame
    model: GaussianVAE
    scaler: Standardizer
    history: list[ELBOResult]
    matches: ExactMatchCount
    grouped_data: None = None
    binner: None = None


def validate_vae_config(config: ExperimentConfig) -> None:
    """Require continuous features and CPU training settings or raise ValueError.

    Validate distinct uint32 research seeds before reserving a run. Return nothing.
    """
    if config.bin_count != ExperimentConfig.bin_count:
        raise ValueError("Binning is not available for continuous VAE runs")
    if config.numeric_columns != config.selected_columns:
        raise ValueError("VAE requires all selected features in numeric column order")
    if config.fit_seed is None or config.fit_seed == config.sample_seed:
        raise ValueError("Use separate training and sampling seeds")
    cpu_generator(config.fit_seed)
    cpu_generator(config.sample_seed)
    decoder_scale(config.sigma)
    if any(
        type(n) is not int or n < 1
        for n in (config.epochs, config.latent_dim, config.batch_size)
    ):
        raise ValueError("Expected positive integer training dimensions")
    limits = torch.finfo(torch.float32)
    if (
        type(config.learning_rate) not in (float, int)
        or not limits.tiny <= config.learning_rate <= limits.max
    ):
        raise ValueError("Invalid learning rate")


def fit_vae_run(
    run: Path,
    config: ExperimentConfig,
    selected: pd.DataFrame,
    columns: tuple[ColumnSchema, ...],
    missing: Mapping[str, tuple[str | int | float | bool, ...]],
    settings: dict[str, Any],
    manifest: dict[str, Any],
) -> VAEExperimentResult:
    """Train on confirmed continuous columns and verify saved CPU inference.

    Extend the run manifest and settings, write training state and return samples
    and exact matches in source units. Propagate validation, numerical and I/O
    errors to the common failure handler. Require a fresh run directory from
    reserve_run. Store the effective float decoder scale used by training.
    No discrete grouping or clipping.
    """
    if config.fit_seed is None:
        raise ValueError("Missing VAE training seed")
    check_checkpoint_path(run / "model.npz")
    if run.name != "vae" or any(
        path.is_symlink() or path.exists()
        for path in (run / "settings.json", run / "model.npz", run / "synthetic.csv")
    ):
        raise ValueError("Expected a fresh VAE run directory")
    sigma = decoder_scale(config.sigma)
    names = config.selected_columns
    frame = confirm_schema(
        convert_numeric_columns(selected, names, missing), columns, {}
    ).data
    scaler = Standardizer.fit(frame)
    manifest.update(
        torch=str(torch.__version__),
        dtype="float32",
        torch_threads=torch.get_num_threads(),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        unavailable={
            "evaluation_seed": "deterministic exact matching",
            "holdout": "training rows only",
            "report": "discrete report not applicable to continuous samples",
        },
    )
    settings.update(
        version=1,
        numeric_columns=list(names),
        fit_seed=config.fit_seed,
        epochs=config.epochs,
        latent_dim=config.latent_dim,
        learning_rate=config.learning_rate,
        batch_size=config.batch_size,
        sigma=sigma,
    )
    write_json(run / "settings.json", settings)
    model, history = train_vae(
        scaler.transform(frame),
        seed=config.fit_seed,
        epochs=config.epochs,
        latent_dim=config.latent_dim,
        learning_rate=config.learning_rate,
        batch_size=config.batch_size,
        sigma=sigma,
    )
    synthetic = scaler.inverse_transform(
        model.sample_prior(config.sample_size, seed=config.sample_seed)
    )
    save_vae(run / "model.npz", model, scaler, history)
    synthetic.to_csv(run / "synthetic.csv", index=False, mode="x")
    saved = json.loads((run / "settings.json").read_text(encoding="utf-8"))
    restored, scale, losses = load_vae(run / "model.npz", columns=names)
    if (
        saved != json.loads(json.dumps(settings))
        or len(losses) != config.epochs
        or restored.latent_dim != config.latent_dim
        or restored.sigma != sigma
    ):
        raise ValueError("VAE settings replay failed")
    replay = scale.inverse_transform(
        restored.sample_prior(saved["sample_size"], seed=saved["sample_seed"])
    )
    reopened = convert_numeric_columns(
        load_csv(run / "synthetic.csv", ",", names, {}).frame, names, {}
    )
    if not replay.equals(synthetic) or not reopened.equals(synthetic):
        raise ValueError("VAE sample replay failed")
    return VAEExperimentResult(
        run,
        frame,
        synthetic,
        model,
        scaler,
        history,
        count_exact_matches(frame, synthetic),
    )
