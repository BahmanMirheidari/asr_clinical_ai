import argparse
import csv
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

from clinical_asr_api.reporting import write_evaluation_report
from clinical_asr_api.storage import connect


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


def _pipeline(task: str):
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
    )
    estimator = (
        LogisticRegression(max_iter=1000, class_weight="balanced")
        if task == "classification"
        else Ridge(alpha=1.0)
    )
    return make_pipeline(vectorizer, estimator)


def _metric_row(
    evaluation: str, target: str, task: str, actual: list[Any], predicted: list[Any], groups: list[str]
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "evaluation": evaluation,
        "target": target,
        "task": task,
        "status": "completed",
        "error": "",
        "n_visits": len(actual),
        "n_participants": len(set(groups)),
    }
    if task == "classification":
        labels = sorted(set(actual) | set(predicted))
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
                "balanced_accuracy": balanced_accuracy_score(actual, predicted),
                "macro_f1": f1_score(actual, predicted, average="macro", zero_division=0),
                "sensitivity_macro": float(sensitivity.mean()),
                "specificity_macro": float(specificity.mean()),
            }
        )
    else:
        result.update(
            {
                "mae": mean_absolute_error(actual, predicted),
                "rmse": math.sqrt(mean_squared_error(actual, predicted)),
                "r2": r2_score(actual, predicted) if len(actual) > 1 else None,
            }
        )
    return result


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
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    y = [sample["value"] for sample in samples]
    groups = [sample["participant_id"] for sample in samples]
    texts = [sample["transcript"] for sample in samples]

    prediction_rows = []
    actual_all: list[Any] = []
    predicted_all: list[Any] = []
    group_all: list[str] = []
    fold_metrics = []
    for fold_number, (train_indices, test_indices) in enumerate(splits, start=1):
        model = _pipeline(task)
        model.fit([texts[i] for i in train_indices], [y[i] for i in train_indices])
        predicted = model.predict([texts[i] for i in test_indices])
        probabilities = (
            model.predict_proba([texts[i] for i in test_indices])
            if task == "classification"
            else None
        )
        classes = (
            model.named_steps["logisticregression"].classes_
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
        evaluation, target, task, actual_all, predicted_all, group_all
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
        "n_participants": len({sample["participant_id"] for sample in samples}),
    }


def run_evaluation(
    database: str | Path, output_dir: str | Path, cv_folds: int = 5
) -> tuple[Path, Path]:
    if cv_folds < 2:
        raise ValueError("cv_folds must be at least 2")
    rows = load_training_rows(database)
    definitions = [
        ("diagnosis", "classification"),
        ("phq9_total", "regression"),
        ("gad7_total", "regression"),
        ("moca_total", "regression"),
        ("moca_subscores", "regression"),
    ]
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

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    prediction_path = output / "predictions.csv"
    metric_path = output / "metrics.csv"
    prediction_fields = [
        "evaluation",
        "training_scope",
        "target",
        "task",
        "fold",
        "participant_id",
        "visit_id",
        "actual",
        "predicted",
        "class_probabilities",
    ]
    metric_fields = sorted({key for row in all_metrics for key in row})
    _write_csv(prediction_path, prediction_fields, all_predictions)
    _write_csv(metric_path, metric_fields, all_metrics)
    coverage_path = _write_question_coverage(database, output)
    write_evaluation_report(prediction_path, metric_path, output, coverage_path)
    return prediction_path, metric_path


def fit_final_models(
    database: str | Path, model_dir: str | Path, predictions_path: str | Path
) -> Path:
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
    manifest: dict[str, Any] = {"models": [], "not_run": []}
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
            model = _pipeline(task)
            model.fit(
                [sample["transcript"] for sample in samples],
                values,
            )
            filename = re.sub(r"[^a-zA-Z0-9_-]+", "_", target).lower() + ".joblib"
            q90_error = (
                float(np.quantile(cv_errors[target], 0.90))
                if task == "regression" and cv_errors.get(target)
                else None
            )
            bundle = {
                "target": target,
                "task": task,
                "model": model,
                "classes": (
                    list(model.named_steps["logisticregression"].classes_)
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
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_question_coverage(database: str | Path, output_dir: Path) -> Path:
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
    path = output_dir / "question_coverage.csv"
    _write_csv(
        path,
        [
            "question_id",
            "total_visits",
            "nonempty_transcripts",
            "missing_or_empty",
            "missing_percent",
        ],
        rows,
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate transcript baselines using participant-grouped splits"
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=Path(os.getenv("CLINICAL_ASR_DB", "data/research.sqlite3")),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/evaluation"))
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--fit-final", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=Path("data/models"))
    args = parser.parse_args()
    prediction_path, metric_path = run_evaluation(
        args.database, args.output_dir, args.cv_folds
    )
    print(f"Predictions written to {prediction_path}")
    print(f"Metrics written to {metric_path}")
    print(f"Report written to {args.output_dir / 'summary.md'}")
    with metric_path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["status"] == "not_run":
                print(f"Not run: {row['target']} ({row['evaluation']}): {row['error']}")
    if args.fit_final:
        manifest_path = fit_final_models(
            args.database, args.model_dir, prediction_path
        )
        print(f"Final refit model manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
