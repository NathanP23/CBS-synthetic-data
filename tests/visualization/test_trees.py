"""Tests for editable fitted-tree plots."""

from typing import cast

import pandas as pd
import pytest
from cbs_synth.chow_liu import ChowLiuModel
from cbs_synth.data import ColumnSchema, confirm_schema
from cbs_synth.visualization import plot_chow_liu_tree
from matplotlib.patches import FancyArrowPatch


def test_tree_displays_nodes_and_weights() -> None:
    """Display each model node and corresponding edge weight in nats; return none."""
    model = ChowLiuModel()
    model.root = "a"
    model.edges = (("a", "b"), ("b", "c"))
    model.mutual_information = pd.DataFrame(
        [[1, 0.25, 0], [0.25, 1, 0.125], [0, 0.125, 1]],
        index=["a", "b", "c"],
        columns=["a", "b", "c"],
    )
    axes = plot_chow_liu_tree(model).axes[0]
    texts = [text.get_text() for text in axes.texts]
    assert texts == ["0.25 nats", "0.125 nats", "a", "b", "c"]
    assert len(axes.patches) == 2
    assert all(isinstance(arrow, FancyArrowPatch) for arrow in axes.patches)
    assert "nats" in axes.get_title()


def test_unfitted_tree_raises() -> None:
    """Reject an unfitted model without returning a figure."""
    with pytest.raises(AttributeError):
        plot_chow_liu_tree(ChowLiuModel())


def test_tree_uses_fitted_model_and_handles_one_feature() -> None:
    """Display actual fitted trees including the edge-free single-feature case."""
    frame = pd.DataFrame({"x": ["a", "a", "b"], "y": ["u", "u", "v"]})
    columns = tuple(
        ColumnSchema(name, str(frame[name].dtype), "categorical", ("feature",))
        for name in frame.columns
    )
    model = ChowLiuModel().fit(confirm_schema(frame, columns, {}))
    axes = plot_chow_liu_tree(model).axes[0]
    assert len(axes.patches) == 1
    assert {text.get_text() for text in axes.texts}.issuperset({"x", "y"})
    single = cast(pd.DataFrame, frame[["x"]])
    one_model = ChowLiuModel().fit(confirm_schema(single, columns[:1], {}))
    single_axes = plot_chow_liu_tree(one_model).axes[0]
    assert len(single_axes.patches) == 0
    assert "x" in [text.get_text() for text in single_axes.texts]
