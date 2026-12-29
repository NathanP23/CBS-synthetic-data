"""Integration checks for trusted local VAE checkpoints."""

from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
import torch
from cbs_synth.experiments.vae_checkpoint import load_vae, save_vae
from cbs_synth.models.vae import train_vae
from cbs_synth.preprocessing.standardization import Standardizer


def test_checkpoint_roundtrip_replay_and_no_pickle(tmp_path: Path) -> None:
    """Restore model, fitted scaling and history without changing caller RNG."""
    frame = pd.DataFrame({"a": [0.0, 2.0, 4.0], "b": [1.0, 3.0, 5.0]})
    scaler = Standardizer.fit(frame)
    model, history = train_vae(
        scaler.transform(frame), seed=12, epochs=2, latent_dim=3, sigma=0.7
    )
    expected = model.sample_prior(7, seed=31)
    path = tmp_path / "model.npz"
    save_vae(path, model, scaler, history)
    with np.load(path, allow_pickle=False) as archive:
        assert archive["version"].item() == "vae-1"
        assert archive["columns"].tolist() == ["a", "b"]
        assert archive["history"].shape == (2, 3)
        assert archive["history"].dtype == np.float64
        assert set(archive.files) == {
            "version",
            "torch_version",
            "columns",
            "means",
            "scales",
            "sigma",
            "history",
        } | set(model.state_dict())
        for name in archive.files:
            assert not archive[name].dtype.hasobject
    before = torch.random.get_rng_state().clone()
    restored, restored_scaler, restored_history = load_vae(path, columns=("a", "b"))
    assert torch.equal(torch.random.get_rng_state(), before)
    assert restored.sigma == pytest.approx(0.7)
    assert restored.latent_dim == 3 and not restored.training
    assert set(restored.state_dict()) == set(model.state_dict())
    for name, weight in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], weight, rtol=0, atol=0)
    assert restored_scaler == scaler and len(restored_history) == len(history)
    for left, right in zip(history, restored_history, strict=True):
        for name in ("total", "reconstruction", "kl"):
            torch.testing.assert_close(
                getattr(left, name), getattr(right, name), rtol=0, atol=0
            )
    torch.testing.assert_close(
        restored.sample_prior(7, seed=31), expected, rtol=0, atol=0
    )
    with pytest.raises(FileExistsError):
        save_vae(path, model, scaler, history)
    with pytest.raises(ValueError):
        load_vae(path, columns=("b", "a"))


def test_corrupt_checkpoint_is_rejected(tmp_path: Path) -> None:
    """Reject a malformed local NPZ instead of returning a partial model."""
    path = tmp_path / "broken.npz"
    np.savez(path, version=np.array("vae-1"), columns=np.array(["x"]))
    with pytest.raises(ValueError):
        load_vae(path, columns=("x",))


@pytest.mark.parametrize(
    "damage",
    ["shape", "dtype", "keys", "weight_shape", "weight_dtype", "weight_nonfinite"],
)
def test_checkpoint_rejects_invalid_arrays(tmp_path: Path, damage: str) -> None:
    """Reject malformed shape, dtype and unexpected NPZ keys in a trusted path."""
    frame = pd.DataFrame({"x": [0.0, 2.0]})
    scaler = Standardizer.fit(frame)
    model, history = train_vae(scaler.transform(frame), seed=2, epochs=1)
    original = tmp_path / "original.npz"
    save_vae(original, model, scaler, history)
    with np.load(original, allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    if damage == "shape":
        arrays["means"] = np.array([0.0, 1.0])
    elif damage == "dtype":
        arrays["means"] = np.array(["bad"])
    elif damage == "keys":
        arrays["unexpected"] = np.array([1])
    elif damage == "weight_shape":
        arrays["mean.bias"] = np.zeros(1, dtype=np.float32)
    elif damage == "weight_dtype":
        arrays["mean.bias"] = arrays["mean.bias"].astype(np.float64)
    else:
        arrays["mean.bias"][0] = np.nan
    damaged = tmp_path / "damaged.npz"
    np.savez(damaged, **arrays)
    with pytest.raises(ValueError):
        load_vae(damaged, columns=("x",))


def test_checkpoint_rejects_missing_and_symlink_paths(tmp_path: Path) -> None:
    """Reject missing inputs and symbolic links before loading checkpoint data."""
    missing = tmp_path / "missing.npz"
    with pytest.raises(FileNotFoundError):
        load_vae(missing, columns=("x",))
    target = tmp_path / "target.npz"
    np.savez(target, version=np.array("vae-1"))
    link = tmp_path / "link.npz"
    link.symlink_to(target)
    with pytest.raises(ValueError):
        load_vae(link, columns=("x",))


def test_checkpoint_rejects_traversal_and_malformed_archives(tmp_path: Path) -> None:
    """Reject traversal, invalid NPY ZIP entries and pickled object arrays."""
    with pytest.raises(ValueError):
        load_vae(tmp_path / ".." / "other.npz", columns=("x",))
    malformed = tmp_path / "malformed.npz"
    with ZipFile(malformed, "w") as archive:
        archive.writestr("version.npy", b"not a valid npy")
    with pytest.raises(ValueError):
        load_vae(malformed, columns=("x",))
    objects = tmp_path / "objects.npz"
    np.savez(objects, version=np.array([object()], dtype=object))
    with pytest.raises(ValueError):
        load_vae(objects, columns=("x",))


def test_silent_checkpoint_write_failure_is_detected(tmp_path: Path) -> None:
    """Reject a write that returns without creating a readable archive."""
    frame = pd.DataFrame({"x": [0.0, 2.0]})
    scaler = Standardizer.fit(frame)
    model, history = train_vae(scaler.transform(frame), seed=2, epochs=1)
    with (
        patch("cbs_synth.experiments.vae_checkpoint.np.savez", return_value=None),
        pytest.raises(ValueError),
    ):
        save_vae(tmp_path / "incomplete.npz", model, scaler, history)


def test_npy_payload_with_npz_suffix_is_rejected(tmp_path: Path) -> None:
    """Reject a valid NPY payload when an NPZ container is required."""
    path = tmp_path / "not_archive.npz"
    with path.open("wb") as stream:
        np.save(stream, np.array([1.0]))
    with pytest.raises(ValueError):
        load_vae(path, columns=("x",))


def test_checkpoint_write_readback_mismatch_is_rejected(tmp_path: Path) -> None:
    """Reject a checkpoint whose read-back arrays differ from what was written."""
    frame = pd.DataFrame({"x": [0.0, 2.0]})
    scaler = Standardizer.fit(frame)
    model, history = train_vae(scaler.transform(frame), seed=2, epochs=1)
    with (
        patch("cbs_synth.experiments.vae_checkpoint.read_archive", return_value={}),
        pytest.raises(ValueError),
    ):
        save_vae(tmp_path / "mismatch.npz", model, scaler, history)
