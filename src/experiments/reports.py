"""Build internal research tables and save verified artifacts for one run."""

import json
from itertools import combinations
from pathlib import Path
from typing import cast

import pandas as pd
from cbs_synth.chow_liu import ChowLiuModel
from cbs_synth.models.chow_liu import discrete_mutual_information
from cbs_synth.preprocessing import EqualWidthBinner
from cbs_synth.research_metrics import (
    aligned_frequencies,
    continuous_summary,
    jensen_shannon,
    kl_divergence,
    missing_source_mass,
    pearson_matrix,
)
from cbs_synth.visualization import (
    plot_chow_liu_tree,
    plot_continuous_distribution,
    plot_distribution_comparison,
    plot_joint_difference,
    plot_mutual_information,
)
from matplotlib.figure import Figure
from matplotlib.image import imread


def divergence_values(table: pd.DataFrame) -> dict[str, float]:
    """Return forward KL and JS in nats and missing mass for aligned frequencies.

    The source is the reference distribution. Invalid probabilities raise
    ValueError and a missing positive source cell gives infinite forward KL.
    """
    p = table["source_frequency"].tolist()
    r = table["generated_frequency"].tolist()
    return {
        "kl_nats": kl_divergence(p, r),
        "js_nats": jensen_shannon(p, r),
        "missing_source_mass": missing_source_mass(p, r),
    }


def comparison_tables(
    source: pd.DataFrame, generated: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Build empirical comparison tables for complete, aligned categorical frames.

    Marginals use zero-based feature positions. Pair differences are synthetic
    minus source in percentage points. Relative gaps are undefined at zero
    source mass. Each exact match counts once per generated row. Invalid
    schemas or probabilities propagate validation errors. No inputs are changed.
    """
    names = list(source.columns)
    joint = aligned_frequencies(source, generated, names)
    tables = {"joint": joint}
    summaries = []
    for i, name in enumerate(names):
        marginal = aligned_frequencies(source, generated, [name])
        tables[f"marginal_{i}"] = marginal
        summaries.append({"feature": name, **divergence_values(marginal)})
    for table in tables.values():
        reference = table["source_frequency"]
        gap = (table["generated_frequency"] - reference).abs()
        table["absolute_difference"] = gap
        table["relative_difference"] = gap.div(reference.where(reference > 0))
    tables["divergences"] = pd.DataFrame(summaries)
    tables["joint_divergence"] = pd.DataFrame([divergence_values(joint)])
    if len(names) >= 2:
        pair = aligned_frequencies(source, generated, names[:2])
        pair["difference_pp"] = 100 * (
            pair["generated_frequency"] - pair["source_frequency"]
        )
        tables["pair"] = pair
    tables["dependence"] = pd.DataFrame(
        [
            (
                left,
                right,
                discrete_mutual_information(
                    cast(pd.Series, source[left]), cast(pd.Series, source[right])
                ),
                discrete_mutual_information(
                    cast(pd.Series, generated[left]), cast(pd.Series, generated[right])
                ),
            )
            for left, right in combinations(names, 2)
        ],
        columns=[
            "feature_left",
            "feature_right",
            "source_mi_nats",
            "synthetic_mi_nats",
        ],
    )
    observed, sampled = (
        cast(pd.Series, joint["source_count"]),
        cast(pd.Series, joint["generated_count"]),
    )
    matching = int(sampled[observed > 0].sum())
    tables["matches"] = pd.DataFrame(
        [
            {
                "source_rows": len(source),
                "synthetic_rows": len(generated),
                "matching_synthetic_rows": matching,
                "source_singleton_combinations": int((observed == 1).sum()),
                "synthetic_singleton_combinations": int((sampled == 1).sum()),
            }
        ]
    )
    tables["combinations"] = pd.DataFrame(
        [
            {
                "source_distinct_combinations": int((observed > 0).sum()),
                "synthetic_distinct_combinations": int((sampled > 0).sum()),
                "matching_synthetic_rate": matching / len(generated),
            }
        ]
    )
    return tables


def source_figure(values: pd.Series, bins: int | None) -> Figure:
    """Return a source count plot, using a positive histogram bin count for numeric data.

    With bins=None, show category counts. Invalid bins raise ValueError.
    """
    figure = Figure(figsize=(7, 4), layout="constrained")
    axes = figure.subplots()
    if bins is None:
        counts = values.value_counts()
        axes.bar(range(len(counts)), counts.to_list())
        axes.set_xticks(
            range(len(counts)),
            [str(label) for label in counts.index],
            rotation=45,
            ha="right",
            parse_math=False,
        )
    else:
        axes.hist(values.tolist(), bins=bins, edgecolor="black")
    axes.set_title(f"Original distribution: {values.name}", parse_math=False)
    axes.set_xlabel(str(values.name), parse_math=False)
    axes.set_ylabel("Number of source rows")
    return figure


def grouping_figure(
    values: pd.Series, counts: pd.Series, edges: tuple[float, ...]
) -> Figure:
    """Return training counts in source units and fitted label order without I/O.

    Supply one count per fitted interval. Invalid histogram edges raise ValueError.
    """
    figure = Figure(figsize=(11, 4), layout="constrained")
    left, right = figure.subplots(1, 2)
    left.hist(
        values.tolist(), bins=1 if edges[0] == edges[-1] else edges, edgecolor="black"
    )
    left.set_title(f"Original values: {values.name}", parse_math=False)
    left.set_xlabel(str(values.name), parse_math=False)
    left.set_ylabel("Training rows")
    right.bar(range(len(counts)), counts.tolist())
    right.set_xticks(
        range(len(counts)),
        counts.index.tolist(),
        rotation=45,
        ha="right",
        parse_math=False,
    )
    right.set_title(f"Fitted groups: {values.name}", parse_math=False)
    right.set(xlabel="Group", ylabel="Training rows")
    return figure


def save_report_table(path: Path, table: pd.DataFrame) -> None:
    """Write one internal table as strict JSON records and verify the saved content.

    Undefined or inapplicable statistics use null and positive infinite KL uses "Infinity".
    Return nothing. Propagate serialization, exclusive creation and read errors.
    """
    records = table.astype(object).where(table.notna(), None).to_dict(orient="records")
    for record in records:
        if record.get("kl_nats") == float("inf"):
            record["kl_nats"] = "Infinity"
    text = json.dumps(records, allow_nan=False, ensure_ascii=False)
    with path.open("x", encoding="utf-8") as output:
        output.write(text)
    if json.loads(path.read_text(encoding="utf-8")) != json.loads(text):
        raise ValueError("Report table verification failed")


def save_report_figure(path: Path, figure: Figure) -> None:
    """Write an internal PNG exclusively and verify decoding. Return nothing or raise on failure."""
    with path.open("xb") as output:
        figure.savefig(output, format="png")
    imread(path)


def descriptive_tables(
    original: pd.DataFrame,
    grouped: pd.DataFrame,
    generated: pd.DataFrame,
    model: ChowLiuModel,
    fitted: dict[str, tuple[float, ...]],
) -> dict[str, pd.DataFrame]:
    """Return summaries of the original and grouped inputs and the generated table.

    The fitted model supplies empirical training MI in nats. Fitted edge keys
    select original numeric features for Pearson correlations, which can be
    undefined for constants. Inconsistent feature names raise KeyError.
    """
    tables: dict[str, pd.DataFrame] = {}
    summary = original.describe(include="all").T.rename_axis("feature").reset_index()
    summary["missing"] = original.isna().sum().to_list()
    summary["distinct_values"] = original.nunique().to_list()
    tables["source_summary"] = summary
    tables["comparison_summary"] = pd.concat(
        [
            frame.astype("string")
            .describe()
            .T.rename_axis("feature")
            .reset_index()
            .assign(dataset=label)
            for label, frame in (("Source", grouped), ("Synthetic", generated))
        ],
        ignore_index=True,
    )
    tables["information"] = pd.DataFrame(
        [
            {
                "feature_left": left,
                "feature_right": right,
                "mi_nats": float(model.mutual_information.at[left, right]),
            }
            for left in grouped.columns
            for right in grouped.columns
        ]
    )
    if fitted:
        tables["grouping_summary"] = pd.DataFrame(
            [
                {
                    "feature": name,
                    "original_distinct_values": original[name].nunique(),
                    "occupied_groups": grouped[name].nunique(),
                }
                for name in fitted
            ]
        )
    if len(fitted) > 1:
        correlation = cast(pd.DataFrame, original[list(fitted)]).corr(method="pearson")
        tables["pearson"] = pd.DataFrame(
            [
                {
                    "feature_left": left,
                    "feature_right": right,
                    "correlation": correlation.at[left, right],
                }
                for left in fitted
                for right in fitted
            ]
        )
    return tables


def save_continuous_report(
    run: Path, source: pd.DataFrame, synthetic: pd.DataFrame
) -> list[str]:
    """Save verified descriptive tables and empirical CDFs for a fresh VAE run.

    The two frames share ordered features in source units, with unpaired
    rows. Summaries use empirical moments (ddof=0) and linear percentiles.
    Pearson differences are synthetic minus source. Undefined values use
    JSON null. Return report filenames for the manifest. Propagate numeric,
    exclusive creation and verification errors so the run cannot complete.
    """
    folder = run / "report"
    folder.mkdir()
    summaries = pd.concat(
        {
            "source": continuous_summary(source),
            "synthetic": continuous_summary(synthetic),
        },
        names=["dataset", "feature"],
    ).reset_index()
    summaries["ddof"] = 0
    save_report_table(folder / "continuous_summary.json", summaries)

    original = pearson_matrix(source)
    generated = pearson_matrix(synthetic)
    differences = generated - original
    correlations = pd.DataFrame(
        [
            {
                "feature_left": left,
                "feature_right": right,
                "source": original.at[left, right],
                "synthetic": generated.at[left, right],
                "delta": differences.at[left, right],
            }
            for left in source.columns
            for right in source.columns
        ]
    )
    save_report_table(folder / "pearson.json", correlations)
    files = ["continuous_summary.json", "pearson.json"]
    for index, (name, values) in enumerate(source.items()):
        filename = f"distribution_{index}.png"
        figure = plot_continuous_distribution(
            values, cast(pd.Series, synthetic[name]), column_label=str(name)
        )
        save_report_figure(folder / filename, figure)
        files.append(filename)
    return files


def save_report(
    run: Path,
    original: pd.DataFrame,
    grouped: pd.DataFrame,
    generated: pd.DataFrame,
    model: ChowLiuModel,
    binner: EqualWidthBinner | None,
) -> list[str]:
    """Save tables and figures in a new report folder of a reserved internal run.

    Use original values for source plots, fitted groups for numeric comparisons
    and zero-based feature positions for filenames. Return verified basenames.
    Propagate calculation and I/O failures to the run's failure handler.
    """
    folder = run / "report"
    folder.mkdir()
    tables = comparison_tables(grouped, generated)
    fitted = binner.edges if binner is not None and binner.edges else {}
    tables.update(descriptive_tables(original, grouped, generated, model, fitted))
    for key, table in tables.items():
        save_report_table(folder / f"{key}.json", table)
    save_report_figure(folder / "tree.png", plot_chow_liu_tree(model))
    save_report_figure(
        folder / "mutual_information.png",
        plot_mutual_information(model.mutual_information),
    )
    if len(grouped.columns) >= 2:
        save_report_figure(
            folder / "joint_difference.png",
            plot_joint_difference(grouped, generated, *grouped.columns[:2]),
        )
    for i, name in enumerate(grouped.columns):
        values = cast(pd.Series, original[name])
        counts_by_value = (
            values.value_counts().rename_axis("value").reset_index(name="count")
        )
        save_report_table(folder / f"source_counts_{i}.json", counts_by_value)
        bins = binner.bin_count if binner is not None and name in fitted else None
        save_report_figure(
            folder / f"source_{i}.png",
            source_figure(values, bins),
        )
        save_report_figure(
            folder / f"distribution_{i}.png",
            plot_distribution_comparison(
                cast(pd.Series, grouped[name]),
                cast(pd.Series, generated[name]),
                column_label=name,
            ),
        )
        if name in fitted:
            edges = fitted[name]
            labels = [f"bin_{index}" for index in range(len(edges) - 1)]
            counts = (
                cast(pd.Series, grouped[name])
                .value_counts()
                .reindex(labels, fill_value=0)
            )
            intervals = pd.DataFrame(
                {
                    "group": labels,
                    "lower_bound": edges[:-1],
                    "upper_bound": edges[1:],
                    "upper_included": [
                        index == len(labels) - 1 for index in range(len(labels))
                    ],
                    "training_rows": counts.to_list(),
                }
            )
            save_report_table(folder / f"intervals_{i}.json", intervals)
            save_report_figure(
                folder / f"grouping_{i}.png",
                grouping_figure(values, counts, edges),
            )
    return sorted(path.name for path in folder.iterdir())
