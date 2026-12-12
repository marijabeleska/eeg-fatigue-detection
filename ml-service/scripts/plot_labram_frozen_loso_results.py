"""Plot the frozen-LaBraM LOSO sensitivity analysis for subject 08."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_ROOT = REPOSITORY_ROOT / "results" / "labram_frozen_loso_results"

COHORTS = (
    ("all_30_subjects", "All 30 subjects", "#3B6FB6"),
    ("without_subject_08", "Without subject 08", "#E07A2D"),
)
CONFIGURATIONS = (
    ("O1", "O1"),
    ("O1-O2", "O1/O2"),
    ("C3-C4-O1-O2", "C3/C4/O1/O2"),
)
DELTA_METRICS = (
    ("balanced_accuracy", "Balanced\naccuracy"),
    ("sensitivity_recall", "Sensitivity"),
    ("specificity", "Specificity"),
    ("f1", "F1"),
    ("roc_auc", "ROC AUC"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        type=Path,
        default=DEFAULT_RESULTS_ROOT,
        help="Directory containing all_30_subjects and without_subject_08.",
    )
    parser.add_argument(
        "--output-stem",
        type=Path,
        help="Output path without an extension; defaults inside results-root.",
    )
    return parser.parse_args()


def read_summaries(results_root: Path) -> dict[str, dict[str, dict[str, str]]]:
    summaries: dict[str, dict[str, dict[str, str]]] = {}
    expected_configurations = {configuration for configuration, _ in CONFIGURATIONS}

    for cohort, _, _ in COHORTS:
        path = results_root / cohort / "loso_summary_all_configurations.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing summary file: {path}")
        with path.open(encoding="utf-8", newline="") as csv_file:
            rows = list(csv.DictReader(csv_file))
        summaries[cohort] = {
            row["configuration"]: row
            for row in rows
            if row["configuration"] in expected_configurations
        }
        missing = expected_configurations - set(summaries[cohort])
        if missing:
            raise ValueError(f"Missing configurations in {path}: {sorted(missing)}")

    return summaries


def values_for(
    summaries: dict[str, dict[str, dict[str, str]]], cohort: str, metric: str
) -> np.ndarray:
    return np.asarray(
        [
            float(summaries[cohort][configuration][f"{metric}_mean"])
            for configuration, _ in CONFIGURATIONS
        ],
        dtype=float,
    )


def confidence_errors(
    summaries: dict[str, dict[str, dict[str, str]]], cohort: str, metric: str
) -> np.ndarray:
    means = values_for(summaries, cohort, metric)
    lows = np.asarray(
        [
            float(summaries[cohort][configuration][f"{metric}_ci95_low"])
            for configuration, _ in CONFIGURATIONS
        ],
        dtype=float,
    )
    highs = np.asarray(
        [
            float(summaries[cohort][configuration][f"{metric}_ci95_high"])
            for configuration, _ in CONFIGURATIONS
        ],
        dtype=float,
    )
    return np.vstack((means - lows, highs - means))


def plot_metric(
    axis: plt.Axes,
    summaries: dict[str, dict[str, dict[str, str]]],
    metric: str,
    title: str,
    y_limits: tuple[float, float],
    baseline: float | None = None,
) -> None:
    x = np.arange(len(CONFIGURATIONS), dtype=float)
    width = 0.34

    for index, (cohort, label, color) in enumerate(COHORTS):
        means = values_for(summaries, cohort, metric)
        errors = confidence_errors(summaries, cohort, metric)
        positions = x + (index - 0.5) * width
        bars = axis.bar(
            positions,
            means,
            width=width,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            label=label,
            yerr=errors,
            capsize=4,
            error_kw={"elinewidth": 1.1, "capthick": 1.1, "ecolor": "#333333"},
            zorder=3,
        )
        for bar, value in zip(bars, means):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + (y_limits[1] - y_limits[0]) * 0.025,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    if baseline is not None:
        axis.axhline(
            baseline,
            color="#606060",
            linestyle=(0, (4, 3)),
            linewidth=1.2,
            label="Majority baseline" if metric == "balanced_accuracy" else None,
            zorder=2,
        )

    axis.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=10)
    axis.set_xticks(x, [label for _, label in CONFIGURATIONS])
    axis.set_ylim(*y_limits)
    axis.set_ylabel("Mean score")
    axis.grid(axis="y", color="#D9D9D9", linewidth=0.8, alpha=0.75, zorder=1)
    axis.spines[["top", "right"]].set_visible(False)


def plot_delta_heatmap(
    axis: plt.Axes, summaries: dict[str, dict[str, dict[str, str]]]
) -> None:
    all_subjects = "all_30_subjects"
    without_subject = "without_subject_08"
    deltas = np.asarray(
        [
            [
                float(summaries[without_subject][configuration][f"{metric}_mean"])
                - float(summaries[all_subjects][configuration][f"{metric}_mean"])
                for metric, _ in DELTA_METRICS
            ]
            for configuration, _ in CONFIGURATIONS
        ],
        dtype=float,
    )

    limit = max(0.05, float(np.ceil(np.max(np.abs(deltas)) * 100) / 100))
    colormap = LinearSegmentedColormap.from_list(
        "subject_delta", ("#B4473D", "#F7F7F7", "#2D7D64")
    )
    image = axis.imshow(
        deltas,
        aspect="auto",
        cmap=colormap,
        norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit),
    )

    axis.set_xticks(
        np.arange(len(DELTA_METRICS)), [label for _, label in DELTA_METRICS]
    )
    axis.set_yticks(
        np.arange(len(CONFIGURATIONS)), [label for _, label in CONFIGURATIONS]
    )
    axis.tick_params(axis="x", labelsize=9)
    axis.set_title(
        "D  Change after excluding subject 08",
        loc="left",
        fontsize=13,
        fontweight="bold",
        pad=10,
    )

    for row in range(deltas.shape[0]):
        for column in range(deltas.shape[1]):
            value = deltas[row, column]
            text_color = "white" if abs(value) > limit * 0.56 else "#222222"
            axis.text(
                column,
                row,
                f"{value:+.3f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=10,
                fontweight="bold",
            )

    colorbar = axis.figure.colorbar(image, ax=axis, fraction=0.047, pad=0.03)
    colorbar.set_label("Without subject 08 − all 30", fontsize=9)
    colorbar.ax.tick_params(labelsize=8)
    axis.set_xticks(np.arange(-0.5, len(DELTA_METRICS), 1), minor=True)
    axis.set_yticks(np.arange(-0.5, len(CONFIGURATIONS), 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=2)
    axis.tick_params(which="minor", bottom=False, left=False)


def main() -> None:
    args = parse_args()
    results_root = args.results_root.resolve()
    output_stem = (
        args.output_stem.resolve()
        if args.output_stem
        else results_root / "labram_frozen_loso_comparison"
    )
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    summaries = read_summaries(results_root)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelcolor": "#222222",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
        }
    )
    figure, axes = plt.subplots(2, 2, figsize=(16, 10), constrained_layout=False)
    figure.patch.set_facecolor("white")

    plot_metric(
        axes[0, 0],
        summaries,
        "balanced_accuracy",
        "A  Balanced accuracy",
        (0.45, 0.72),
        baseline=0.5,
    )
    plot_metric(
        axes[0, 1],
        summaries,
        "roc_auc",
        "B  ROC AUC",
        (0.45, 0.82),
        baseline=0.5,
    )
    plot_metric(
        axes[1, 0],
        summaries,
        "f1",
        "C  F1 score",
        (0.0, 0.48),
        baseline=0.0,
    )
    plot_delta_heatmap(axes[1, 1], summaries)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper right",
        bbox_to_anchor=(0.965, 0.945),
        frameon=False,
        ncol=3,
        fontsize=10,
    )
    figure.suptitle(
        "Frozen LaBraM LOSO: all participants vs. exclusion of subject 08",
        x=0.06,
        y=0.975,
        ha="left",
        fontsize=20,
        fontweight="bold",
        color="#1F2A44",
    )
    figure.text(
        0.06,
        0.938,
        "Frozen encoder + logistic-regression probe; bars show subject-bootstrap 95% confidence intervals.",
        ha="left",
        fontsize=10.5,
        color="#505050",
    )
    figure.text(
        0.06,
        0.018,
        "Subject 08 has only four fatigue windows. The exclusion analysis reruns LOSO on 29 participants; "
        "therefore the changes reflect both cohort composition and retraining without subject 08.",
        ha="left",
        fontsize=9.5,
        color="#505050",
    )
    figure.subplots_adjust(left=0.075, right=0.955, top=0.87, bottom=0.09, hspace=0.34, wspace=0.24)

    png_path = output_stem.with_suffix(".png")
    figure.savefig(png_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)

    print(f"Saved: {png_path}")


if __name__ == "__main__":
    main()
