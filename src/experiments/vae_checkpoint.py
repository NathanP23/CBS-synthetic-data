"""Internal CPU inference checkpoints for the continuous Gaussian VAE.

Only reopen trusted local files. NPZ stores arrays, never Python objects,
training rows, optimizer state or an executable model. Keep the archive private.
"""

from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import torch
from cbs_synth.experiment import check_output_path, project_directory
from cbs_synth.models.vae import ELBOResult, GaussianVAE
from cbs_synth.preprocessing.standardization import Standardizer


def check_checkpoint_path(path: Path) -> None:
    """Require an absolute local NPZ path under an ignored run or scratch root.

    Reject traversal and links with ValueError. Return nothing, creating no files.
    """
    root = project_directory()
    check_output_path(path, root)
    if (
        path.suffix != ".npz"
        or ".." in path.parts
        or not any(
            path.is_relative_to(root / name) for name in (".local", "experiments")
        )
        or (path.exists() and (not path.is_file() or path.stat().st_nlink != 1))
    ):
        raise ValueError("Expected a private project checkpoint path")


def restore_arrays(
    arrays: dict[str, np.ndarray], columns: tuple[str, ...]
) -> tuple[GaussianVAE, Standardizer, list[ELBOResult]]:
    """Validate VAE arrays and restore an evaluation model without advancing CPU RNG.

    Require the expected feature order, matching Torch version, finite float32
    weights and finite float64 scaling and epoch losses. Raise ValueError on
    incompatible contents. Missing fields raise KeyError for the loader.
    """
    if (
        not np.array_equal(arrays["version"], "vae-1")
        or not np.array_equal(arrays["torch_version"], str(torch.__version__))
        or not np.array_equal(arrays["columns"], columns)
    ):
        raise ValueError("Incompatible VAE checkpoint or feature order")
    means, scales = arrays["means"], arrays["scales"]
    sigma, losses = arrays["sigma"], arrays["history"]
    if (
        means.shape != (len(columns),)
        or scales.shape != means.shape
        or sigma.shape != ()
        or losses.ndim != 2
        or losses.shape[1] != 3
        or len(losses) == 0
        or any(a.dtype != np.float64 for a in (means, scales, sigma, losses))
        or not np.isfinite(losses).all()
    ):
        raise ValueError("Invalid VAE scaling or history")
    scaler = Standardizer(columns, tuple(means.tolist()), tuple(scales.tolist()))
    latent = arrays["mean.bias"].size
    with torch.random.fork_rng(devices=[]):
        model = GaussianVAE(len(columns), latent, sigma=sigma.item())
    expected = model.state_dict()
    metadata = {
        "version",
        "torch_version",
        "columns",
        "means",
        "scales",
        "sigma",
        "history",
    }
    if set(arrays) != metadata | set(expected):
        raise ValueError("Unexpected VAE checkpoint fields")
    for name, parameter in expected.items():
        value = arrays[name]
        if (
            value.shape != tuple(parameter.shape)
            or value.dtype != np.float32
            or not np.isfinite(value).all()
        ):
            raise ValueError("Invalid VAE parameter")
    model.load_state_dict(
        {k: torch.from_numpy(arrays[k]) for k in expected}, strict=True
    )
    history = [ELBOResult(*row.unbind()) for row in torch.from_numpy(losses)]
    return model.eval(), scaler, history


def save_vae(
    path: Path, model: GaussianVAE, scaler: Standardizer, history: list[ELBOResult]
) -> None:
    """Write a new trusted local inference archive and return nothing.

    Supply the fitted scaler in training order and per-epoch training losses
    (total, reconstruction, KL in nats per row). Reject incompatible state with
    ValueError. Propagate I/O failures, including FileExistsError. Treat any
    partial file after a failed write as incomplete.
    """
    check_checkpoint_path(path)
    arrays = {name: tensor.numpy() for name, tensor in model.state_dict().items()}
    arrays.update(
        version=np.array("vae-1"),
        torch_version=np.array(str(torch.__version__)),
        columns=np.array(scaler.columns),
        means=np.array(scaler.means),
        scales=np.array(scaler.scales),
        sigma=np.array(model.sigma),
        history=np.array(
            [[e.total.item(), e.reconstruction.item(), e.kl.item()] for e in history],
            dtype=np.float64,
        ),
    )
    restore_arrays(arrays, scaler.columns)
    with path.open("xb") as stream:
        np.savez(stream, **arrays)
    saved = read_archive(path)
    if saved.keys() != arrays.keys() or any(
        saved[k].dtype != v.dtype or not np.array_equal(saved[k], v)
        for k, v in arrays.items()
    ):
        raise ValueError("Written checkpoint differs from fitted state")


def load_vae(
    path: Path, *, columns: tuple[str, ...]
) -> tuple[GaussianVAE, Standardizer, list[ELBOResult]]:
    """Load a trusted local VAE, scaler and epoch history on CPU without refitting.

    Check against ordered training columns. Reject malformed archives with
    ValueError and propagate filesystem errors. Never enable pickle loading.
    """
    try:
        return restore_arrays(read_archive(path), columns)
    except KeyError:
        raise ValueError("Missing VAE checkpoint fields") from None


def read_archive(path: Path) -> dict[str, np.ndarray]:
    """Read trusted NPZ arrays only. Reject invalid containers with ValueError."""
    check_checkpoint_path(path)
    try:
        data = np.load(path, allow_pickle=False)
        if isinstance(data, np.ndarray):
            raise BadZipFile("Expected NPZ")
        with data as archive:
            arrays = {key: archive[key] for key in archive.files}
            if len(arrays) != len(archive.files) or not all(
                isinstance(a, np.ndarray) for a in arrays.values()
            ):
                raise ValueError("Invalid VAE archive entries")
        return arrays
    except (BadZipFile, KeyError, EOFError, ValueError):
        raise ValueError("Invalid or incompatible VAE checkpoint") from None
