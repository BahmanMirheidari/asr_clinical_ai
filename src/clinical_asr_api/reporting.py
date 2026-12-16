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
    rows: list[dict[str, str]], target: str, evaluation: str, output_dir: Path,
    suffix: str,
) -> list[str]:
    rows = [row for row in rows if row.get("predicted") not in {"", None}]
    if not rows:
        return []
    actual = [row["actual"] for row in rows]
    predicted = [row["predicted"] for row in rows]
    labels = sorted(set(actual) | set(predicted))
    matrix = confusion_matrix(actual, predicted, labels=labels)
    slug = _slug(f"{target}_{evaluation}_{suffix}")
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
    rows: list[dict[str, str]], target: str, evaluation: str, output_dir: Path,
    suffix: str,
) -> list[str]:
    rows = [row for row in rows if row.get("predicted") not in {"", None}]
    if not rows:
        return []
    actual = np.asarray([float(row["actual"]) for row in rows])
    predicted = np.asarray([float(row["predicted"]) for row in rows])
    residuals = actual - predicted
    error_bar = float(np.quantile(np.abs(residuals), 0.90))
    slug = _slug(f"{target}_{evaluation}_{suffix}")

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


def write_inference_plot(
    reference_data: dict[str, dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    output_path: Path,
) -> None:
    classification_targets = [
        target
        for target, data in reference_data.items()
        if data.get("task") == "classification" and target in predictions
    ]
    regression_targets = [
        target
        for target, data in reference_data.items()
        if data.get("task") == "regression" and target in predictions
    ]
    rows = len(classification_targets) + len(regression_targets)
    figure, axes = plt.subplots(
        rows,
        1,
        figsize=(9, max(4, rows * 2.8)),
        squeeze=False,
    )
    axis_index = 0

    for target in classification_targets:
        axis = axes[axis_index, 0]
        axis_index += 1
        values = reference_data[target].get("values", [])
        counts = {label: values.count(label) for label in sorted(set(values))}
        classes = sorted(set(counts) | set(predictions[target]["class_probabilities"]))
        total = max(sum(counts.values()), 1)
        cohort_shares = [counts.get(label, 0) / total for label in classes]
        probabilities = [
            predictions[target]["class_probabilities"].get(label, 0.0)
            for label in classes
        ]
        positions = np.arange(len(classes))
        width = 0.38
        axis.bar(positions - width / 2, cohort_shares, width, label="Training cohort share")
        axis.bar(positions + width / 2, probabilities, width, label="Model probability")
        axis.set(
            xticks=positions,
            xticklabels=classes,
            ylim=(0, 1),
            ylabel="Share / probability",
            title=f"{target}: new-participant output vs training cohort",
        )
        axis.legend(loc="upper right")

    for target in regression_targets:
        axis = axes[axis_index, 0]
        axis_index += 1
        values = [float(value) for value in reference_data[target].get("values", [])]
        prediction = predictions[target]
        estimate = float(prediction["estimate"])
        interval = prediction.get("empirical_90pct_interval")
        axis.boxplot(values, vert=False, positions=[0], widths=0.35, showfliers=True)
        jitter = np.random.default_rng(42).uniform(-0.08, 0.08, size=len(values))
        axis.scatter(values, jitter, alpha=0.45, s=16, label="Training visits")
        if interval is not None:
            lower, upper = (float(interval[0]), float(interval[1]))
            axis.errorbar(
                estimate,
                -0.22,
                xerr=[[max(0.0, estimate - lower)], [max(0.0, upper - estimate)]],
                fmt="D",
                capsize=4,
                color="darkorange",
                label="New estimate and empirical error band",
            )
        else:
            axis.scatter(
                [estimate], [-0.22], marker="D", color="darkorange", label="New estimate"
            )
        axis.set(
            yticks=[0],
            yticklabels=["Training distribution"],
            xlabel="Score",
            title=f"{target}: new-participant estimate vs training cohort",
        )
        axis.legend(loc="upper right")

    figure.suptitle(
        "Research-only reference view; cohort ranges and empirical error bands "
        "are not clinical thresholds or confidence intervals"
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=140)
    plt.close(figure)


def write_evaluation_report(
    predictions_path: Path,
    metrics_path: Path,
    output_dir: Path,
    coverage_path: Path | None = None,
    suffix: str = "tfidf",
    participant_predictions_path: Path | None = None,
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
                _classification_plots(rows, target, evaluation, output_dir, suffix)
            )
        else:
            plot_paths.extend(
                _regression_plots(rows, target, evaluation, output_dir, suffix)
            )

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
        filename = f"question_coverage_{suffix}.png"
        figure.savefig(output_dir / filename, dpi=140)
        plt.close(figure)
        plot_paths.append(filename)

    report_path = output_dir / f"summary_{suffix}.md"
    lines = [
        "# Synthetic research-model evaluation",
        "",
        "> Demonstration only. These generated records are not clinical data and",
        "> the resulting metrics do not estimate real-world performance.",
        "",
        f"Predictions: `{predictions_path.name}`  ",
        *(
            [f"Participant aggregates: `{participant_predictions_path.name}`  "]
            if participant_predictions_path is not None
            else []
        ),
        f"Metrics: `{metrics_path.name}`",
        *(
            [f"Question coverage: `{coverage_path.name}`"]
            if coverage_path is not None
            else []
        ),
        "",
        "| Evaluation | Unit | Training scope | Target | Status | Observations | Participants | "
        "ROC AUC (95% CI) | Sensitivity (macro) | Specificity (macro) | Macro F1 (95% CI) | "
        "MAE (95% CI) | RMSE (95% CI) | R2 (95% CI) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def metric_with_ci(row: dict[str, str], metric_name: str) -> str:
        value = row.get(metric_name, "")
        if value == "":
            return ""
        lower = row.get(f"{metric_name}_ci95_lower", "")
        upper = row.get(f"{metric_name}_ci95_upper", "")
        if lower == "" or upper == "":
            return f"{float(value):.3f} (CI unavailable)"
        return f"{float(value):.3f} [{float(lower):.3f}, {float(upper):.3f}]"

    for metric in metrics:
        values = [
            metric.get("evaluation", ""),
            metric.get("unit", "visit"),
            metric.get("training_scope", ""),
            metric.get("target", ""),
            metric.get("status", ""),
            metric.get("n_observations", metric.get("n_visits", "")),
            metric.get("n_participants", ""),
            metric_with_ci(metric, "roc_auc"),
            metric.get("sensitivity_macro", ""),
            metric.get("specificity_macro", ""),
            metric_with_ci(metric, "macro_f1"),
            metric_with_ci(metric, "mae"),
            metric_with_ci(metric, "rmse"),
            metric_with_ci(metric, "r2"),
        ]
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
            "The metric intervals are participant-cluster bootstrap percentile",
            "intervals (500 resamples); rows with too few valid class-preserving",
            "resamples may have no interval. When class probabilities are available,",
            "AUC is macro one-vs-rest; hard-label-only agentic predictions have no AUC.",
            "Participant aggregate predictions use mean visit scores/predictions;",
            "diagnosis uses the modal actual visit label and mean probabilities when",
            "available, otherwise majority vote over visit-level predicted labels.",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
