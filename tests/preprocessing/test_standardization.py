"""Known-answer checks for train-fitted continuous standardization."""

import math

import pandas as pd
import pytest
import torch
from cbs_synth.models.vae import GaussianVAE
from cbs_synth.preprocessing.standardization import Standardizer
from pandas.testing import assert_frame_equal


def test_known_transform_and_inverse_without_mutation() -> None:
    """Use population SD and restore feature order, units and RangeIndex."""
    training = pd.DataFrame({"a": [0.0, 2.0, 4.0], "b": [10.0, 14.0, 18.0]})
    before = training.copy(deep=True)
    fitted = Standardizer.fit(training)
    transformed = fitted.transform(training)
    expected = torch.tensor(
        [[-1.22474487, -1.22474487], [0, 0], [1.22474487, 1.22474487]]
    )
    assert transformed.dtype == torch.float32 and transformed.device.type == "cpu"
    torch.testing.assert_close(transformed, expected, atol=1e-6, rtol=0)
    restored = fitted.inverse_transform(transformed)
    assert list(restored.columns) == ["a", "b"] and restored.index.equals(
        pd.RangeIndex(3)
    )
    assert all(str(dtype) == "float64" for dtype in restored.dtypes)
    assert_frame_equal(restored, training, check_exact=False, atol=1e-6, rtol=0)
    assert_frame_equal(training, before)
    empty = fitted.inverse_transform(torch.empty((0, 2), dtype=torch.float32))
    assert empty.empty and list(empty.columns) == ["a", "b"]
    assert empty.index.equals(pd.RangeIndex(0))


def test_transform_uses_training_statistics_and_no_clipping() -> None:
    """Apply fitted mean/SD to new rows and allow values outside the training range."""
    fitted = Standardizer.fit(pd.DataFrame({"x": [0.0, 2.0]}))
    result = fitted.transform(pd.DataFrame({"x": [4.0]}))
    torch.testing.assert_close(result, torch.tensor([[3.0]]))
    assert fitted.inverse_transform(result).iloc[0, 0] == pytest.approx(4.0)


def test_standardized_values_work_with_vae() -> None:
    """Pass the float32 training tensor through the CPU VAE and inverse-transform output."""
    frame = pd.DataFrame({"a": [0.0, 2.0], "b": [1.0, 5.0]})
    fitted = Standardizer.fit(frame)
    x = fitted.transform(frame)
    model = GaussianVAE(2, latent_dim=2)
    prediction, _, _ = model(x, torch.zeros((2, 2)))
    restored = fitted.inverse_transform(prediction.detach())
    assert restored.shape == (2, 2) and list(restored.columns) == ["a", "b"]


@pytest.mark.parametrize(
    "frame",
    [
        pd.DataFrame(),
        pd.DataFrame({"a": [1.0, 1.0]}),
        pd.DataFrame({"a": [1.0, float("nan")]}),
        pd.DataFrame({"a": [1.0, float("inf")]}),
    ],
)
def test_rejects_empty_constant_and_nonfinite_training(frame: pd.DataFrame) -> None:
    """Reject training data with undefined scaling or nonfinite values."""
    with pytest.raises(ValueError):
        Standardizer.fit(frame)


@pytest.mark.parametrize("values", [[True, False], ["1", "2"], [1 + 2j, 2 + 3j]])
def test_rejects_nonnumeric_or_boolean_training(values: list[object]) -> None:
    """Reject unsupported feature dtypes using numeric validation semantics."""
    with pytest.raises(TypeError):
        Standardizer.fit(pd.DataFrame({"x": values}))


def test_rejects_schema_and_invalid_inverse() -> None:
    """Reject reordered features and invalid inverse shape, dtype and finite values."""
    frame = pd.DataFrame({"a": [0.0, 2.0], "b": [1.0, 3.0]})
    fitted = Standardizer.fit(frame)
    with pytest.raises(ValueError):
        fitted.transform(frame.reindex(columns=["b", "a"]))
    for value in (
        torch.zeros((1, 1)),
        torch.zeros(2),
        torch.zeros((1, 2), dtype=torch.float64),
        torch.full((1, 2), float("nan")),
    ):
        with pytest.raises(ValueError):
            fitted.inverse_transform(value)


def test_transform_overflow_is_explicit() -> None:
    """Reject finite source values whose standardized float32 result overflows."""
    fitted = Standardizer.fit(pd.DataFrame({"x": [0.0, 2.0]}))
    with pytest.raises(ArithmeticError):
        fitted.transform(pd.DataFrame({"x": [1e300]}))


def test_decimal_constant_is_rejected() -> None:
    """Reject a repeated decimal even if floating-point averaging could round."""
    with pytest.raises(ValueError):
        Standardizer.fit(pd.DataFrame({"x": [0.1, 0.1, 0.1]}))


def test_inverse_accepts_gradient_tensor_without_mutation() -> None:
    """Detach inverse inputs without altering their data or accumulated gradients."""
    fitted = Standardizer.fit(pd.DataFrame({"x": [0.0, 2.0]}))
    tensor = torch.tensor([[2.0]], requires_grad=True)
    result = fitted.inverse_transform(tensor)
    assert result.iloc[0, 0] == pytest.approx(3.0)
    assert tensor.requires_grad and tensor.grad is None and tensor.item() == 2.0


@pytest.mark.parametrize(
    ("columns", "means", "scales"),
    [
        (["x"], [0.0], [1.0]),
        (("x",), (0.0,), (float("inf"),)),
        (("x", "y"), (0.0,), (1.0,)),
        (("x",), (True,), (1.0,)),
        (("x",), (0.0,), (True,)),
        (("x",), ("bad",), (1.0,)),
        (("x",), (10**400,), (1.0,)),
        (("x",), (2**65,), (1.0,)),
    ],
)
def test_invalid_fitted_state(columns: object, means: object, scales: object) -> None:
    """Reject mutable, nonfinite or misaligned directly supplied fitted state."""
    with pytest.raises(ValueError):
        Standardizer(columns, means, scales)  # type: ignore[arg-type]


def test_inverse_overflow_is_explicit() -> None:
    """Reject inverse values that overflow in original float64 units."""
    fitted = Standardizer.fit(pd.DataFrame({"x": [-1e308, 1e308]}))
    with pytest.raises(ArithmeticError):
        fitted.inverse_transform(torch.tensor([[2.0]], dtype=torch.float32))


@pytest.mark.parametrize(
    "values", [[float(2**52), float(2**52 + 1)], [1.0, math.nextafter(1.0, 2.0)]]
)
def test_fit_rejects_training_centering_precision_loss(values: list[float]) -> None:
    """Reject fitted means whose rounding destroys symmetric standardized training values."""
    with pytest.raises(ArithmeticError):
        Standardizer.fit(pd.DataFrame({"x": values}))


def test_large_offset_with_representable_center_is_supported() -> None:
    """Retain well-resolved large offsets when the exact center is representable."""
    frame = pd.DataFrame({"x": [1e12, 1e12 + 2]})
    fitted = Standardizer.fit(frame)
    torch.testing.assert_close(fitted.transform(frame), torch.tensor([[-1.0], [1.0]]))


@pytest.mark.parametrize("gap, rejected", [(2**23 - 1, True), (2**23 + 1, False)])
def test_centering_precision_threshold(gap: int, rejected: bool) -> None:
    """Check both sides of the standardized mean-error tolerance using odd gaps."""
    frame = pd.DataFrame({"x": [float(2**52), float(2**52 + gap)]})
    if rejected:
        with pytest.raises(ArithmeticError):
            Standardizer.fit(frame)
    else:
        fitted = Standardizer.fit(frame)
        assert fitted.transform(frame).shape == (2, 1)


def test_nonconstant_subnormal_scale_underflow_is_arithmetic_failure() -> None:
    """Reject an unrepresentable SD for distinct smallest-subnormal training values."""
    with pytest.raises(ArithmeticError):
        Standardizer.fit(pd.DataFrame({"x": [0.0, math.ulp(0.0)]}))
