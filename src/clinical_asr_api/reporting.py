import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, confusion_matrix, roc_curve


def _slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_").lower()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _classification_plots(
    rows: list[dict[str, str]], target: str, evaluation: str, output_dir: Path
) -> list[str]:
    actual = [row["actual"] for row in rows]
    predicted = [row["predicted"] for row in rows]
    labels = sorted(set(actual) | set(predicted))
    matrix = confusion_matrix(actual, predicted, labels=labels)
    slug = _slug(f"{target}_{evaluation}")
    paths = []

    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis, label="Visits")
    axis.set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted class",
        ylabel="Actual class",
        title=f"{target}: {evaluation} confusion matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right")
    for row_index in range(len(labels)):
        for column_index in range(len(labels)):
            axis.text(column_index, row_index, str(matrix[row_index, column_index]),
                      ha="center", va="center")
    figure.tight_layout()
    filename = f"{slug}_confusion.png"
    figure.savefig(output_dir / filename, dpi=140)
    plt.close(figure)
    paths.append(filename)

    figure, axis = plt.subplots(figsize=(6, 5))
    probability_rows = [
        json.loads(row["class_probabilities"])
        for row in rows
        if row.get("class_probabilities")
    ]
    valid_rows = [row for row in rows if row.get("class_probabilities")]
    plotted = False
    for label in labels:
        binary_actual = [int(row["actual"] == label) for row in valid_rows]
        if len(set(binary_actual)) < 2:
            continue
        scores = [
            float(probabilities.get(label, 0.0))
            for probabilities in probability_rows
        ]
        false_positive_rate, true_positive_rate, _ = roc_curve(binary_actual, scores)
        axis.plot(
            false_positive_rate,
            true_positive_rate,
            label=f"{label} (AUC {auc(false_positive_rate, true_positive_rate):.2f})",
        )
        plotted = True
    if plotted:
        axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
        axis.set(
            xlabel="False positive rate",
            ylabel="Sensitivity",
            title=f"{target}: {evaluation} one-vs-rest ROC",
        )
        axis.legend(loc="lower right")
        figure.tight_layout()
        filename = f"{slug}_roc.png"
        figure.savefig(output_dir / filename, dpi=140)
        paths.append(filename)
    plt.close(figure)
    return paths


def _regression_plots(
    rows: list[dict[str, str]], target: str, evaluation: str, output_dir: Path
) -> list[str]:
    actual = np.asarray([float(row["actual"]) for row in rows])
    predicted = np.asarray([float(row["predicted"]) for row in rows])
    residuals = actual - predicted
    error_bar = float(np.quantile(np.abs(residuals), 0.90))
    slug = _slug(f"{target}_{evaluation}")

    figure, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].errorbar(
        actual,
        predicted,
        yerr=np.full(len(actual), error_bar),
        fmt="o",
        alpha=0.7,
        capsize=3,
    )
    low = float(min(actual.min(), predicted.min()))
    high = float(max(actual.max(), predicted.max()))
    axes[0].plot([low, high], [low, high], linestyle="--", color="gray")
    axes[0].set(
        xlabel="Actual score",
        ylabel="Predicted score",
        title=f"{target}: {evaluation} fit\nerror bars show empirical 90th-percentile OOF error",
    )
    axes[1].hist(residuals, bins=min(15, max(5, len(residuals) // 3)))
    axes[1].axvline(0, linestyle="--", color="gray")
    axes[1].set(
        xlabel="Actual - predicted",
        ylabel="Visits",
        title=f"{target}: {evaluation} residuals",
    )
    figure.tight_layout()
    filename = f"{slug}_fit_residuals.png"
    figure.savefig(output_dir / filename, dpi=140)
    plt.close(figure)
    return [filename]


def write_evaluation_report(
    predictions_path: Path,
    metrics_path: Path,
    output_dir: Path,
    coverage_path: Path | None = None,
) -> Path:
    predictions = _read_csv(predictions_path)
    metrics = _read_csv(metrics_path)
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in predictions:
        grouped[(row["evaluation"], row["target"])].append(row)

    plot_paths = []
    for (evaluation, target), rows in grouped.items():
        if rows[0]["task"] == "classification":
            plot_paths.extend(
                _classification_plots(rows, target, evaluation, output_dir)
            )
        else:
            plot_paths.extend(_regression_plots(rows, target, evaluation, output_dir))

    if coverage_path is not None:
        coverage = _read_csv(coverage_path)
        figure, axis = plt.subplots(figsize=(9, 4))
        question_ids = [row["question_id"] for row in coverage]
        missing_percent = [float(row["missing_percent"]) for row in coverage]
        axis.bar(question_ids, missing_percent, color="darkorange")
        axis.set(
            xlabel="Question",
            ylabel="Visits with missing/empty transcript (%)",
            ylim=(0, 100),
            title="Transcript coverage by question",
        )
        figure.tight_layout()
        filename = "question_coverage.png"
        figure.savefig(output_dir / filename, dpi=140)
        plt.close(figure)
        plot_paths.append(filename)

    report_path = output_dir / "summary.md"
    lines = [
        "# Synthetic research-model evaluation",
        "",
        "> Demonstration only. These generated records are not clinical data and",
        "> the resulting metrics do not estimate real-world performance.",
        "",
        f"Predictions: `{predictions_path.name}`  ",
        f"Metrics: `{metrics_path.name}`",
        *(
            [f"Question coverage: `{coverage_path.name}`"]
            if coverage_path is not None
            else []
        ),
        "",
        "| Evaluation | Training scope | Target | Status | Visits | Participants | Sensitivity (macro) | "
        "Specificity (macro) | Macro F1 | MAE | RMSE | R2 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    metric_fields = [
        "evaluation",
        "training_scope",
        "target",
        "status",
        "n_visits",
        "n_participants",
        "sensitivity_macro",
        "specificity_macro",
        "macro_f1",
        "mae",
        "rmse",
        "r2",
    ]
    for metric in metrics:
        values = [metric.get(field, "") for field in metric_fields]
        lines.append("| " + " | ".join(values) + " |")
        if metric.get("error"):
            lines.extend(["", f"Not run reason for `{metric['target']}`: {metric['error']}"])
    lines.extend(["", "## Plots", ""])
    if plot_paths:
        lines.extend(f"- [{path}]({path})" for path in sorted(plot_paths))
    else:
        lines.append("No plots were generated because no evaluation predictions were available.")
    lines.extend(
        [
            "",
            "Class probabilities are uncalibrated. Regression error bars show the",
            "empirical 90th-percentile absolute error from this evaluation set; they",
            "are descriptive, not guaranteed confidence intervals.",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
