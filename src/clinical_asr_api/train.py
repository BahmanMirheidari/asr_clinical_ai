import argparse
import csv
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
    r2_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

from clinical_asr_api.reporting import write_evaluation_report
from clinical_asr_api.storage import connect
from clinical_asr_api.text_features import (
    ENCODER_DEFAULTS,
    encode_question_features,
    parse_question_transcripts,
)


def load_training_rows(database: str | Path) -> list[dict[str, Any]]:
    with connect(database) as connection:
        rows = connection.execute(
            "SELECT v.participant_id, v.visit_id, "
            "GROUP_CONCAT(CASE WHEN trim(r.text) <> '' "
            "THEN r.question_id || ': ' || r.text END, char(10)) AS transcript, "
            "o.diagnosis, o.phq9_total, o.gad7_total, o.moca_total, o.moca_subscores "
            "FROM visits v "
            "LEFT JOIN responses r ON r.visit_pk = v.id "
            "LEFT JOIN outcomes o ON o.visit_pk = v.id "
            "GROUP BY v.id ORDER BY v.participant_id, v.visit_id"
        ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["transcript"] = (item["transcript"] or "").strip()
        item["moca_subscores"] = json.loads(item["moca_subscores"] or "{}")
        result.append(item)
    return result


def _target_rows(
    rows: list[dict[str, Any]], target: str
) -> list[list[dict[str, Any]]]:
    samples = []
    for row in rows:
        value = row.get(target) if target != "moca_subscores" else None
        name = target
        if target == "moca_subscores":
            scores = row["moca_subscores"]
            if not isinstance(scores, dict):
                continue
            for subscore, score in scores.items():
                if score is not None and row["transcript"]:
                    samples.append(
                        {
                            **row,
                            "target": f"moca_subscores.{subscore}",
                            "value": float(score),
                            "task": "regression",
                        }
                    )
            continue
        if value is None or not row["transcript"]:
            continue
        task = "classification" if target == "diagnosis" else "regression"
        samples.append(
            {
                **row,
                "target": name,
                "value": str(value) if task == "classification" else float(value),
                "task": task,
            }
        )
    targets = sorted({sample["target"] for sample in samples})
    sample_sets: list[list[dict[str, Any]]] = []
    for name in targets:
        selected = [sample for sample in samples if sample["target"] == name]
        sample_sets.append(selected)
    return sample_sets


def _strata(
    y: list[Any], groups: list[str], task: str, folds: int, target: str
) -> np.ndarray:
    if task == "classification":
        labels = np.asarray(y, dtype=object)
    else:
        values = np.asarray(y, dtype=float)
        unique_groups = len(set(groups))
        max_bins = min(5, unique_groups // folds)
        labels = None
        for bins in range(max_bins, 1, -1):
            order = np.lexsort((np.random.default_rng(42).random(len(values)), values))
            candidate = np.empty(len(values), dtype=int)
            candidate[order] = np.minimum(
                np.arange(len(values)) * bins // len(values), bins - 1
            )
            if all(
                len({groups[index] for index, value in enumerate(candidate) if value == label})
                >= folds
                for label in np.unique(candidate)
            ):
                labels = candidate
                break
        if labels is None:
            raise ValueError(
                f"Cannot stratify regression target {target!r} across {folds} folds; "
                "need more participants and score variation"
            )

    for label in np.unique(labels):
        label_groups = {
            groups[index] for index, value in enumerate(labels) if value == label
        }
        if len(label_groups) < folds:
            raise ValueError(
                f"Cannot stratify target {target!r}: class/bin {label!r} occurs in "
                f"{len(label_groups)} participants, fewer than {folds} folds"
            )
    return labels


def _pipeline(task: str, backend: str = "tfidf"):
    estimator = (
        LogisticRegression(max_iter=1000, class_weight="balanced")
        if task == "classification"
        else Ridge(alpha=1.0)
    )
    if backend != "tfidf":
        return estimator
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
    )
    return make_pipeline(vectorizer, estimator)


def _transformer_feature_cache(
    rows: list[dict[str, Any]], backend: str, encoder_model: str | None
) -> dict[tuple[str, str], np.ndarray]:
    feature_cache = {}
    for row in rows:
        if not row["transcript"]:
            continue
        key = (row["participant_id"], row["visit_id"])
        feature_cache[key] = encode_question_features(
            parse_question_transcripts(row["transcript"]), backend, encoder_model
        )[0]
    return feature_cache


def _metric_row(
    evaluation: str,
    target: str,
    task: str,
    actual: list[Any],
    predicted: list[Any],
    groups: list[str],
    probabilities: list[dict[str, float]] | None = None,
    include_ci: bool = False,
    unit: str = "visit",
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "evaluation": evaluation,
        "target": target,
        "task": task,
        "status": "completed",
        "error": "",
        "n_visits": len(actual) if unit == "visit" else "",
        "n_observations": len(actual),
        "n_participants": len(set(groups)),
        "unit": unit,
    }
    values = _metric_values(actual, predicted, task, probabilities)
    result.update(values)
    if include_ci and actual:
        result["ci_method"] = "participant-cluster bootstrap percentile interval; 500 resamples"
        intervals = _cluster_bootstrap_intervals(
            actual, predicted, groups, task, probabilities
        )
        for metric, (lower, upper) in intervals.items():
            result[f"{metric}_ci95_lower"] = lower
            result[f"{metric}_ci95_upper"] = upper
    return result


def _metric_values(
    actual: list[Any],
    predicted: list[Any],
    task: str,
    probabilities: list[dict[str, float]] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    if task == "classification":
        labels = sorted(
            set(actual)
            | set(predicted)
            | ({label for row in probabilities for label in row} if probabilities else set())
        )
        matrix = confusion_matrix(actual, predicted, labels=labels)
        true_positive = np.diag(matrix)
        false_negative = matrix.sum(axis=1) - true_positive
        false_positive = matrix.sum(axis=0) - true_positive
        true_negative = matrix.sum() - true_positive - false_negative - false_positive
        sensitivity = np.divide(
            true_positive,
            true_positive + false_negative,
            out=np.zeros_like(true_positive, dtype=float),
            where=(true_positive + false_negative) != 0,
        )
        specificity = np.divide(
            true_negative,
            true_negative + false_positive,
            out=np.zeros_like(true_negative, dtype=float),
            where=(true_negative + false_positive) != 0,
        )
        for index, label in enumerate(labels):
            label_slug = re.sub(r"[^a-zA-Z0-9]+", "_", str(label)).strip("_").lower()
            result[f"sensitivity_{label_slug}"] = float(sensitivity[index])
            result[f"specificity_{label_slug}"] = float(specificity[index])
        result.update(
            {
                "accuracy": accuracy_score(actual, predicted),
                "balanced_accuracy": float(sensitivity.mean()),
                "macro_f1": f1_score(actual, predicted, average="macro", zero_division=0),
                "sensitivity_macro": float(sensitivity.mean()),
                "specificity_macro": float(specificity.mean()),
            }
        )
        if probabilities and len(labels) >= 2:
            probability_matrix = np.asarray(
                [[row.get(label, 0.0) for label in labels] for row in probabilities],
                dtype=float,
            )
            if len(set(actual)) != len(labels):
                result["roc_auc"] = None
                return result
            try:
                if len(labels) == 2:
                    result["roc_auc"] = float(
                        roc_auc_score(
                            np.asarray(actual) == labels[1], probability_matrix[:, 1]
                        )
                    )
                else:
                    result["roc_auc"] = float(
                        roc_auc_score(
                            actual,
                            probability_matrix,
                            labels=labels,
                            multi_class="ovr",
                            average="macro",
                        )
                    )
            except ValueError:
                result["roc_auc"] = None
    else:
        result.update(
            {
                "mae": mean_absolute_error(actual, predicted),
                "rmse": math.sqrt(mean_squared_error(actual, predicted)),
                "r2": r2_score(actual, predicted) if len(actual) > 1 else None,
            }
        )
    return result


def _cluster_bootstrap_intervals(
    actual: list[Any],
    predicted: list[Any],
    groups: list[str],
    task: str,
    probabilities: list[dict[str, float]] | None,
    n_resamples: int = 500,
) -> dict[str, tuple[float, float]]:
    rows_by_group: dict[str, list[int]] = defaultdict(list)
    for index, group in enumerate(groups):
        rows_by_group[group].append(index)
    unique_groups = sorted(rows_by_group)
    if len(unique_groups) < 2:
        return {}

    samples: dict[str, list[float]] = defaultdict(list)
    generator = np.random.default_rng(42)
    for _ in range(n_resamples):
        selected_groups = generator.choice(unique_groups, size=len(unique_groups), replace=True)
        selected_indices = [
            row_index
            for group in selected_groups
            for row_index in rows_by_group[str(group)]
        ]
        if task == "classification" and len(
            set(actual[index] for index in selected_indices)
        ) < len(set(actual)):
            continue
        bootstrap_values = _metric_values(
            [actual[index] for index in selected_indices],
            [predicted[index] for index in selected_indices],
            task,
            (
                [probabilities[index] for index in selected_indices]
                if probabilities is not None
                else None
            ),
        )
        for metric, value in bootstrap_values.items():
            if isinstance(value, (int, float)) and np.isfinite(value):
                samples[metric].append(float(value))

    return {
        metric: (
            float(np.quantile(values, 0.025)),
            float(np.quantile(values, 0.975)),
        )
        for metric, values in samples.items()
        if len(values) >= max(30, n_resamples // 10)
    }


def _aggregate_participant_predictions(
    predictions: list[dict[str, Any]], backend: str
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in predictions:
        key = (
            row["evaluation"],
            row["training_scope"],
            row["target"],
            row["task"],
            row["participant_id"],
        )
        grouped[key].append(row)

    aggregated = []
    for key, rows in sorted(grouped.items()):
        evaluation, training_scope, target, task, participant_id = key
        actual_values = [
            value.item() if isinstance(value, np.generic) else value
            for value in (row["actual"] for row in rows)
        ]
        predicted_values = [
            value.item() if isinstance(value, np.generic) else value
            for value in (row["predicted"] for row in rows)
        ]
        result: dict[str, Any] = {
            "model_backend": backend,
            "evaluation": evaluation,
            "training_scope": training_scope,
            "target": target,
            "task": task,
            "unit": "participant",
            "participant_id": participant_id,
            "n_visits_aggregated": len(rows),
            "actual_visit_values": json.dumps(actual_values),
            "predicted_visit_values": json.dumps(predicted_values),
            "class_probabilities": "",
        }
        if task == "classification":
            actual_counts = Counter(str(value) for value in actual_values)
            result["actual"] = sorted(
                actual_counts, key=lambda label: (-actual_counts[label], label)
            )[0]
            probability_rows = [
                json.loads(row["class_probabilities"])
                for row in rows
                if row.get("class_probabilities")
            ]
            if probability_rows:
                classes = sorted(
                    set(actual_counts)
                    | {label for probability_row in probability_rows for label in probability_row}
                )
                mean_probabilities = {
                    label: float(
                        np.mean([probability_row.get(label, 0.0) for probability_row in probability_rows])
                    )
                    for label in classes
                }
                result["predicted"] = sorted(
                    mean_probabilities, key=lambda label: (-mean_probabilities[label], label)
                )[0]
                result["class_probabilities"] = json.dumps(
                    mean_probabilities, sort_keys=True
                )
            else:
                prediction_counts = Counter(str(value) for value in predicted_values)
                result["predicted"] = sorted(
                    prediction_counts,
                    key=lambda label: (-prediction_counts[label], label),
                )[0]
                result["class_probabilities"] = ""
        else:
            result["actual"] = float(np.mean([float(value) for value in actual_values]))
            result["predicted"] = float(
                np.mean([float(value) for value in predicted_values])
            )
        aggregated.append(result)
    return aggregated


def _prediction_rows(
    evaluation: str,
    training_scope: str,
    target: str,
    task: str,
    fold: int,
    samples: list[dict[str, Any]],
    test_indices: np.ndarray,
    predicted: np.ndarray,
    probabilities: np.ndarray | None,
    classes: list[Any] | None,
) -> list[dict[str, Any]]:
    result = []
    for position, sample_index in enumerate(test_indices):
        sample = samples[int(sample_index)]
        result.append(
            {
                "evaluation": evaluation,
                "training_scope": training_scope,
                "target": target,
                "task": task,
                "fold": fold,
                "participant_id": sample["participant_id"],
                "visit_id": sample["visit_id"],
                "actual": sample["value"],
                "predicted": predicted[position],
                "class_probabilities": (
                    json.dumps(
                        {label: float(probabilities[position][index]) for index, label in enumerate(classes)},
                        sort_keys=True,
                    )
                    if probabilities is not None and classes is not None
                    else ""
                ),
            }
        )
    return result


def _make_splits(
    samples: list[dict[str, Any]],
    target: str,
    task: str,
    folds: int,
    random_state: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    if task == "classification" and len({sample["value"] for sample in samples}) < 2:
        raise ValueError(f"Classification target {target!r} has fewer than two classes")
    y = [sample["value"] for sample in samples]
    groups = [sample["participant_id"] for sample in samples]
    texts = [sample["transcript"] for sample in samples]
    strata = _strata(y, groups, task, folds, target)
    splitter = StratifiedGroupKFold(
        n_splits=folds, shuffle=True, random_state=random_state
    )
    return list(splitter.split(texts, strata, groups))


def _evaluate(
    samples: list[dict[str, Any]],
    target: str,
    task: str,
    evaluation: str,
    training_scope: str,
    splits: list[tuple[np.ndarray, np.ndarray]],
    backend: str = "tfidf",
    feature_cache: dict[tuple[str, str], np.ndarray] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    y = [sample["value"] for sample in samples]
    groups = [sample["participant_id"] for sample in samples]
    texts = [sample["transcript"] for sample in samples]
    features = (
        np.vstack(
            [feature_cache[(sample["participant_id"], sample["visit_id"])] for sample in samples]
        )
        if backend != "tfidf" and feature_cache is not None
        else None
    )

    prediction_rows = []
    actual_all: list[Any] = []
    predicted_all: list[Any] = []
    group_all: list[str] = []
    probabilities_all: list[dict[str, float]] = []
    fold_metrics = []
    for fold_number, (train_indices, test_indices) in enumerate(splits, start=1):
        model = _pipeline(task, backend)
        train_x = [texts[i] for i in train_indices] if features is None else features[train_indices]
        test_x = [texts[i] for i in test_indices] if features is None else features[test_indices]
        model.fit(train_x, [y[i] for i in train_indices])
        predicted = model.predict(test_x)
        probabilities = (
            model.predict_proba(test_x)
            if task == "classification"
            else None
        )
        classes = (
            (
                model.named_steps["logisticregression"].classes_
                if backend == "tfidf"
                else model.classes_
            )
            if task == "classification"
            else None
        )
        prediction_rows.extend(
            _prediction_rows(
                evaluation,
                training_scope,
                target,
                task,
                fold_number,
                samples,
                test_indices,
                predicted,
                probabilities,
                list(classes) if classes is not None else None,
            )
        )
        actual_all.extend(y[i] for i in test_indices)
        predicted_all.extend(predicted.tolist())
        group_all.extend(groups[i] for i in test_indices)
        if probabilities is not None and classes is not None:
            probabilities_all.extend(
                {
                    str(label): float(probabilities[position, class_index])
                    for class_index, label in enumerate(classes)
                }
                for position in range(len(test_indices))
            )
        fold_metrics.append(
            _metric_row(
                f"{evaluation}_fold_{fold_number}",
                target,
                task,
                [y[i] for i in test_indices],
                predicted.tolist(),
                [groups[i] for i in test_indices],
            )
        )
    metrics = _metric_row(
        evaluation,
        target,
        task,
        actual_all,
        predicted_all,
        group_all,
        probabilities_all if probabilities_all else None,
        include_ci=True,
    )
    metrics["training_scope"] = training_scope
    if evaluation == "cv":
        for metric in ("accuracy", "balanced_accuracy", "macro_f1",
                       "sensitivity_macro", "specificity_macro", "mae", "rmse", "r2"):
            fold_values = [
                row[metric]
                for row in fold_metrics
                if isinstance(row.get(metric), (int, float))
            ]
            if fold_values:
                metrics[f"{metric}_fold_mean"] = float(np.mean(fold_values))
                metrics[f"{metric}_fold_sd"] = float(np.std(fold_values))
    return prediction_rows, metrics


def _not_run_metric(
    evaluation: str,
    training_scope: str,
    target: str,
    task: str,
    samples: list[dict[str, Any]],
    error: ValueError,
) -> dict[str, Any]:
    return {
        "evaluation": evaluation,
        "training_scope": training_scope,
        "target": target,
        "task": task,
        "status": "not_run",
        "error": str(error),
        "n_visits": len(samples),
        "n_observations": len(samples),
        "n_participants": len({sample["participant_id"] for sample in samples}),
        "unit": "visit",
    }


def run_evaluation(
    database: str | Path,
    output_dir: str | Path,
    cv_folds: int = 5,
    backend: str = "tfidf",
    encoder_model: str | None = None,
) -> tuple[Path, Path]:
    if cv_folds < 2:
        raise ValueError("cv_folds must be at least 2")
    if backend not in {"tfidf", *ENCODER_DEFAULTS}:
        raise ValueError(f"Unsupported model backend: {backend}")
    if backend == "tfidf" and encoder_model:
        raise ValueError("--encoder-model can only be used with roberta or bert")
    if backend != "tfidf":
        encoder_model = encoder_model or ENCODER_DEFAULTS[backend]
    rows = load_training_rows(database)
    definitions = [
        ("diagnosis", "classification"),
        ("phq9_total", "regression"),
        ("gad7_total", "regression"),
        ("moca_total", "regression"),
        ("moca_subscores", "regression"),
    ]
    if not any(_target_rows(rows, target) for target, _ in definitions):
        raise ValueError(
            "No labeled visits with nonempty transcripts were found. Import the "
            "outcomes CSV and matching ASR JSON into this database before evaluation. "
            "For the bundled demo, run: python -m clinical_asr_api.import_data "
            "--database data/research.sqlite3 --outcomes-csv examples/outcomes.csv "
            "--visits-json examples/asr_json"
        )
    feature_cache = (
        _transformer_feature_cache(rows, backend, encoder_model)
        if backend != "tfidf"
        else None
    )
    all_predictions = []
    all_metrics = []
    for key, task in definitions:
        target_sets = _target_rows(rows, key)
        if not target_sets:
            target_sets = [[]]
        for samples in target_sets:
            target = samples[0]["target"] if samples else key
            target_task = samples[0]["task"] if samples else task
            try:
                holdout_splits = _make_splits(
                    samples, target, target_task, folds=5, random_state=42
                )
            except ValueError as error:
                all_metrics.append(
                    _not_run_metric(
                        "holdout", "reserved_test", target, target_task, samples, error
                    )
                )
                cv_samples = samples
                cv_scope = "full_cohort_no_holdout"
            else:
                holdout_train, _ = holdout_splits[0]
                holdout_predictions, holdout_metrics = _evaluate(
                    samples,
                    target,
                    target_task,
                    "holdout",
                    "reserved_test",
                    holdout_splits[:1],
                    backend,
                    feature_cache,
                )
                all_predictions.extend(holdout_predictions)
                all_metrics.append(holdout_metrics)
                cv_samples = [samples[int(index)] for index in holdout_train]
                cv_scope = "holdout_training_partition"

            try:
                cv_splits = _make_splits(
                    cv_samples,
                    target,
                    target_task,
                    folds=cv_folds,
                    random_state=43,
                )
                cv_predictions, cv_metrics = _evaluate(
                    cv_samples,
                    target,
                    target_task,
                    "cv",
                    cv_scope,
                    cv_splits,
                    backend,
                    feature_cache,
                )
            except ValueError as error:
                all_metrics.append(
                    _not_run_metric(
                        "cv", cv_scope, target, target_task, cv_samples, error
                    )
                )
            else:
                all_predictions.extend(cv_predictions)
                all_metrics.append(cv_metrics)

    if backend != "tfidf":
        incomplete = [
            f"{row['target']} ({row['evaluation']}): {row['error']}"
            for row in all_metrics
            if row["status"] != "completed"
        ]
        if incomplete:
            raise ValueError(
                f"{backend} evaluation did not complete for all targets: "
                + "; ".join(incomplete)
            )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    participant_predictions = _aggregate_participant_predictions(
        all_predictions, backend
    )
    participant_groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in participant_predictions:
        key = (row["evaluation"], row["training_scope"], row["target"], row["task"])
        participant_groups[key].append(row)
    for (evaluation, training_scope, target, task), participant_rows in participant_groups.items():
        participant_metrics = _metric_row(
            evaluation,
            target,
            task,
            [row["actual"] for row in participant_rows],
            [row["predicted"] for row in participant_rows],
            [row["participant_id"] for row in participant_rows],
            (
                [json.loads(row["class_probabilities"]) for row in participant_rows]
                if task == "classification"
                else None
            ),
            include_ci=True,
            unit="participant",
        )
        participant_metrics["training_scope"] = training_scope
        participant_metrics["model_backend"] = backend
        all_metrics.append(participant_metrics)

    prediction_path = output / f"predictions_{backend}.csv"
    participant_prediction_path = output / f"predictions_participant_{backend}.csv"
    metric_path = output / f"metrics_{backend}.csv"
    prediction_fields = [
        "evaluation",
        "training_scope",
        "target",
        "task",
        "model_backend",
        "fold",
        "participant_id",
        "visit_id",
        "actual",
        "predicted",
        "class_probabilities",
    ]
    for row in all_predictions:
        row["model_backend"] = backend
    for row in all_metrics:
        row["model_backend"] = backend
    metric_fields = sorted({key for row in all_metrics for key in row})
    _write_csv(prediction_path, prediction_fields, all_predictions)
    _write_csv(
        participant_prediction_path,
        [
            "model_backend",
            "evaluation",
            "training_scope",
            "target",
            "task",
            "unit",
            "participant_id",
            "n_visits_aggregated",
            "actual",
            "predicted",
            "actual_visit_values",
            "predicted_visit_values",
            "class_probabilities",
        ],
        participant_predictions,
    )
    _write_csv(metric_path, metric_fields, all_metrics)
    coverage_path = _write_question_coverage(database, output, backend)
    write_evaluation_report(
        prediction_path,
        metric_path,
        output,
        coverage_path,
        suffix=backend,
        participant_predictions_path=participant_prediction_path,
    )
    return prediction_path, metric_path


def fit_final_models(
    database: str | Path,
    model_dir: str | Path,
    predictions_path: str | Path,
    backend: str = "tfidf",
    encoder_model: str | None = None,
) -> Path:
    if backend not in {"tfidf", *ENCODER_DEFAULTS}:
        raise ValueError(f"Unsupported model backend: {backend}")
    if backend != "tfidf":
        encoder_model = encoder_model or ENCODER_DEFAULTS[backend]
    rows = load_training_rows(database)
    cv_errors: dict[str, list[float]] = {}
    with Path(predictions_path).open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["evaluation"] == "cv" and row["task"] == "regression":
                cv_errors.setdefault(row["target"], []).append(
                    abs(float(row["actual"]) - float(row["predicted"]))
                )

    output = Path(model_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "backend": backend,
        "encoder_model": encoder_model,
        "models": [],
        "not_run": [],
    }
    feature_cache = (
        _transformer_feature_cache(rows, backend, encoder_model)
        if backend != "tfidf"
        else None
    )
    definitions = [
        ("diagnosis", "classification"),
        ("phq9_total", "regression"),
        ("gad7_total", "regression"),
        ("moca_total", "regression"),
        ("moca_subscores", "regression"),
    ]
    for key, task in definitions:
        for samples in _target_rows(rows, key):
            target = samples[0]["target"]
            values = [sample["value"] for sample in samples]
            if task == "classification" and len(set(values)) < 2:
                manifest["not_run"].append(
                    {"target": target, "reason": "Fewer than two diagnosis classes"}
                )
                continue
            model = _pipeline(task, backend)
            training_x = (
                [sample["transcript"] for sample in samples]
                if backend == "tfidf"
                else np.vstack(
                    [
                        feature_cache[(sample["participant_id"], sample["visit_id"])]
                        for sample in samples
                    ]
                )
            )
            model.fit(
                training_x,
                values,
            )
            filename = (
                re.sub(r"[^a-zA-Z0-9_-]+", "_", target).lower()
                + f"_{backend}.joblib"
            )
            q90_error = (
                float(np.quantile(cv_errors[target], 0.90))
                if task == "regression" and cv_errors.get(target)
                else None
            )
            bundle = {
                "target": target,
                "task": task,
                "backend": backend,
                "encoder_model": encoder_model,
                "model": model,
                "training_values": values,
                "classes": (
                    list(
                        model.named_steps["logisticregression"].classes_
                        if backend == "tfidf"
                        else model.classes_
                    )
                    if task == "classification"
                    else None
                ),
                "cv_abs_error_q90": q90_error,
                "training_visits": len(samples),
                "training_participants": len(
                    {sample["participant_id"] for sample in samples}
                ),
            }
            dump(bundle, output / filename)
            manifest["models"].append(
                {"target": target, "task": task, "file": filename}
            )
    manifest_path = output / f"manifest_{backend}.json"
    if not any(item["target"] == "diagnosis" for item in manifest["models"]):
        raise ValueError(
            f"No diagnosis model was fitted for backend {backend!r}; "
            "check that the training data contains at least two diagnosis classes"
        )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_question_coverage(
    database: str | Path, output_dir: Path, backend: str = "tfidf"
) -> Path:
    with connect(database) as connection:
        total_visits = connection.execute("SELECT COUNT(*) FROM visits").fetchone()[0]
        questions = {
            row["question_id"]
            for row in connection.execute(
                "SELECT DISTINCT question_id FROM responses"
            ).fetchall()
        }
        questions.update(f"Q{number}" for number in range(1, 15))
        nonempty = {
            row["question_id"]: row["visit_count"]
            for row in connection.execute(
                "SELECT question_id, COUNT(DISTINCT visit_pk) AS visit_count "
                "FROM responses WHERE trim(text) <> '' GROUP BY question_id"
            ).fetchall()
        }
    rows = []
    for question_id in sorted(
        questions, key=lambda value: int(value[1:]) if value.startswith("Q") and value[1:].isdigit() else 99
    ):
        present = nonempty.get(question_id, 0)
        rows.append(
            {
                "question_id": question_id,
                "total_visits": total_visits,
                "nonempty_transcripts": present,
                "missing_or_empty": total_visits - present,
                "missing_percent": (
                    round(100 * (total_visits - present) / total_visits, 2)
                    if total_visits
                    else 0
                ),
            }
        )
    path = output_dir / f"question_coverage_{backend}.csv"
    _write_csv(
        path,
        [
            "model_backend",
            "question_id",
            "total_visits",
            "nonempty_transcripts",
            "missing_or_empty",
            "missing_percent",
        ],
        [{"model_backend": backend, **row} for row in rows],
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate transcript models using participant-grouped splits"
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=Path(os.getenv("CLINICAL_ASR_DB", "data/research.sqlite3")),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/evaluation"))
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument(
        "--model-backend",
        choices=["tfidf", "roberta", "bert"],
        default="tfidf",
        help="Text feature backend; transformer choices use frozen pretrained embeddings",
    )
    parser.add_argument(
        "--encoder-model",
        help="Optional Hugging Face model ID (transformer backends only)",
    )
    parser.add_argument("--fit-final", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=Path("data/models"))
    args = parser.parse_args()
    try:
        prediction_path, metric_path = run_evaluation(
            args.database,
            args.output_dir,
            args.cv_folds,
            args.model_backend,
            args.encoder_model,
        )
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Predictions written to {prediction_path}")
    print(f"Metrics written to {metric_path}")
    print(f"Report written to {args.output_dir / f'summary_{args.model_backend}.md'}")
    with metric_path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["status"] == "not_run":
                print(f"Not run: {row['target']} ({row['evaluation']}): {row['error']}")
    if args.fit_final:
        manifest_path = fit_final_models(
            args.database,
            args.model_dir,
            prediction_path,
            args.model_backend,
            args.encoder_model,
        )
        print(f"Final refit model manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
