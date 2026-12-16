import argparse
import csv
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

from clinical_asr_api.reporting import write_evaluation_report
from clinical_asr_api.storage import connect
from clinical_asr_api.train import (
    _aggregate_participant_predictions,
    _make_splits,
    _metric_row,
    _not_run_metric,
    _target_rows,
    _write_csv,
    load_training_rows,
)


TARGETS = [
    ("diagnosis", "classification"),
    ("phq9_total", "regression"),
    ("gad7_total", "regression"),
    ("moca_total", "regression"),
    ("moca_subscores", "regression"),
]
CLASSIFICATION_METRICS = [
    "accuracy", "balanced_accuracy", "macro_f1", "sensitivity_macro",
    "specificity_macro", "roc_auc",
]
REGRESSION_METRICS = ["mae", "rmse", "r2"]


def _training_example_document(sample: dict[str, Any], target: str):
    from langchain_core.documents import Document

    return Document(
        page_content=(
            "Human-reviewed training example. Use as a precedent, not as a rule.\n"
            f"Target: {target}\n"
            f"Human label or score: {sample['value']}\n"
            f"Transcript:\n{sample['transcript']}"
        ),
        metadata={
            "source": "training_fold_example",
            "participant_id": str(sample["participant_id"]),
            "visit_id": str(sample["visit_id"]),
            "target": target,
        },
    )


def _requested_value(proposal: dict[str, Any], target: str) -> Any:
    if target == "diagnosis":
        return proposal.get("diagnosis_label")
    if target == "phq9_total":
        return proposal.get("phq9_total")
    if target == "gad7_total":
        return proposal.get("gad7_total")
    if target == "moca_total":
        return proposal.get("moca_total")
    if target.startswith("moca_subscores."):
        subscore = target.split(".", 1)[1]
        return proposal.get("moca_subscores", {}).get(subscore)
    return None


def _normalize_prediction(value: Any, task: str, samples: list[dict[str, Any]]) -> Any:
    if value is None:
        return None
    if task == "classification":
        known_labels = {str(sample["value"]).casefold(): str(sample["value"]) for sample in samples}
        return known_labels.get(str(value).strip().casefold())
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fold_prediction_rows(
    samples: list[dict[str, Any]],
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    target: str,
    task: str,
    evaluation: str,
    training_scope: str,
    fold: int,
    protocol_documents: list[Any],
    predictor_factory: Callable[[list[Any], str], Callable[[str], dict[str, Any]]],
    progress_callback: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    training_samples = [samples[int(index)] for index in train_indices]
    test_samples = [samples[int(index)] for index in test_indices]
    train_participants = {str(sample["participant_id"]) for sample in training_samples}
    test_participants = {str(sample["participant_id"]) for sample in test_samples}
    if train_participants & test_participants:
        raise AssertionError("Participant leakage between fold evidence and held-out rows")

    documents = list(protocol_documents)
    documents.extend(_training_example_document(sample, target) for sample in training_samples)
    document_participants = {
        str(document.metadata.get("participant_id"))
        for document in documents
        if document.metadata.get("participant_id") is not None
    }
    if document_participants - train_participants:
        raise AssertionError("RAG evidence includes participants outside this fold's training set")

    if progress_callback is not None:
        progress_callback(
            f"Preparing {evaluation} fold {fold} for {target}: "
            f"{len(training_samples)} training examples, {len(test_samples)} held-out visits"
        )
    predict = predictor_factory(documents, target)
    result = []
    for position, sample in enumerate(test_samples, start=1):
        if progress_callback is not None:
            progress_callback(
                f"{evaluation} fold {fold}, {target}: "
                f"visit {position}/{len(test_samples)} ({sample['participant_id']}/{sample['visit_id']})"
            )
        error = ""
        proposal: dict[str, Any] = {}
        try:
            proposal = predict(sample["transcript"])
            if not isinstance(proposal, dict):
                proposal = {}
                error = "Agentic model returned a non-object response"
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
        value = _normalize_prediction(_requested_value(proposal, target), task, samples)
        result.append(
            {
                "model_backend": "llama_rag_agentic",
                "evaluation": evaluation,
                "training_scope": training_scope,
                "target": target,
                "task": task,
                "fold": fold,
                "participant_id": sample["participant_id"],
                "visit_id": sample["visit_id"],
                "actual": sample["value"],
                "predicted": value,
                "prediction_status": "completed" if value is not None else "unanswered",
                "error": error,
                "class_probabilities": "",
                "rationale_json": json.dumps(
                    {
                        "rationale_findings": proposal.get("rationale_findings", []),
                        "limitations": proposal.get("limitations", []),
                        "retrieved_sources": proposal.get("retrieved_sources", []),
                    },
                    ensure_ascii=True,
                    sort_keys=True,
                ),
            }
        )
    return result


def _agentic_metrics(prediction_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in prediction_rows:
        groups[(row["evaluation"], row["training_scope"], row["target"], row["task"])].append(row)

    metrics = []
    for (evaluation, training_scope, target, task), rows in groups.items():
        answered = [row for row in rows if row["predicted"] is not None]
        if not answered:
            metrics.append(
                {
                    "evaluation": evaluation,
                    "training_scope": training_scope,
                    "target": target,
                    "task": task,
                    "unit": "visit",
                    "status": "not_run",
                    "error": "Agentic model returned no usable predictions",
                    "n_visits": len(rows),
                    "n_observations": 0,
                    "n_participants": len({row["participant_id"] for row in rows}),
                    "n_unanswered": len(rows),
                    "model_backend": "llama_rag_agentic",
                    "auc_status": "not_available",
                }
            )
            continue
        metric = {
            **_metric_row(
                evaluation,
                target,
                task,
                [row["actual"] for row in answered],
                [row["predicted"] for row in answered],
                [str(row["participant_id"]) for row in answered],
                include_ci=bool(answered),
                unit="visit",
            ),
            "training_scope": training_scope,
            "model_backend": "llama_rag_agentic",
            "n_unanswered": len(rows) - len(answered),
            "auc_status": (
                "not_available: agentic output does not provide class probabilities"
                if task == "classification"
                else "not_applicable"
            ),
        }
        metrics.append(metric)

    participant_rows = _aggregate_participant_predictions(
        [row for row in prediction_rows if row["predicted"] is not None],
        "llama_rag_agentic",
    )
    participant_groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in participant_rows:
        participant_groups[(row["evaluation"], row["training_scope"], row["target"], row["task"])].append(row)
    for (evaluation, training_scope, target, task), rows in participant_groups.items():
        metric = {
            **_metric_row(
                evaluation,
                target,
                task,
                [row["actual"] for row in rows],
                [row["predicted"] for row in rows],
                [str(row["participant_id"]) for row in rows],
                include_ci=True,
                unit="participant",
            ),
            "training_scope": training_scope,
            "model_backend": "llama_rag_agentic",
            "n_unanswered": 0,
            "auc_status": (
                "not_available: agentic output does not provide class probabilities"
                if task == "classification"
                else "not_applicable"
            ),
        }
        metrics.append(metric)
    return metrics


def _write_metric_comparison(
    agentic_metrics_path: Path,
    classical_metrics_path: Path,
    output_dir: Path,
    model_suffix: str,
) -> Path:
    agentic_suffix = re.sub(r"[^a-zA-Z0-9_-]+", "_", model_suffix).strip("_").lower()
    agentic_prediction_stem = agentic_metrics_path.stem.replace(
        "metrics_agentic_", "predictions_agentic_", 1
    )
    agentic_predictions_path = agentic_metrics_path.with_name(
        f"{agentic_prediction_stem}.csv"
    )
    agentic_participant_predictions_path = agentic_metrics_path.with_name(
        f"predictions_agentic_participant_{agentic_suffix}.csv"
    )
    classical_suffix = re.sub(
        r"[^a-zA-Z0-9_-]+", "_", classical_metrics_path.stem.replace("metrics_", "", 1)
    ).strip("_").lower()
    classical_prediction_stem = classical_metrics_path.stem.replace(
        "metrics_", "predictions_", 1
    )
    classical_predictions_path = classical_metrics_path.with_name(
        f"{classical_prediction_stem}.csv"
    )
    classical_participant_predictions_path = classical_metrics_path.with_name(
        f"predictions_participant_{classical_suffix}.csv"
    )

    def sample_ids(
        path: Path,
        evaluation: str,
        target: str,
        unit: str,
    ) -> set[str] | None:
        if not path.is_file():
            return None
        with path.open(newline="", encoding="utf-8") as file:
            rows = csv.DictReader(file)
            return {
                (
                    str(row["participant_id"])
                    if unit == "participant"
                    else f"{row['participant_id']}::{row['visit_id']}"
                )
                for row in rows
                if row.get("evaluation") == evaluation
                and row.get("target") == target
                and row.get("predicted") not in {"", None}
            }

    with agentic_metrics_path.open(newline="", encoding="utf-8") as file:
        agentic_rows = list(csv.DictReader(file))
    with classical_metrics_path.open(newline="", encoding="utf-8") as file:
        classical_rows = list(csv.DictReader(file))
    classical_by_key = {
        (row["evaluation"], row["target"], row.get("unit", "visit")): row
        for row in classical_rows
    }
    comparison_rows = []
    for agentic in agentic_rows:
        key = (
            agentic["evaluation"],
            agentic["target"],
            agentic.get("unit", "visit"),
        )
        classical = classical_by_key.get(key, {})
        metric_names = (
            CLASSIFICATION_METRICS
            if agentic.get("task") == "classification"
            else REGRESSION_METRICS
        )
        classic_count = classical.get("n_observations", "")
        agentic_count = agentic.get("n_observations", "")
        classic_participants = classical.get("n_participants", "")
        agentic_participants = agentic.get("n_participants", "")
        same_sample_counts = (
            classic_count != ""
            and agentic_count != ""
            and classic_count == agentic_count
            and classic_participants == agentic_participants
        )
        agentic_ids = sample_ids(
            agentic_participant_predictions_path
            if key[2] == "participant"
            else agentic_predictions_path,
            key[0],
            key[1],
            key[2],
        )
        classical_ids = sample_ids(
            classical_participant_predictions_path
            if key[2] == "participant"
            else classical_predictions_path,
            key[0],
            key[1],
            key[2],
        )
        same_sample_ids = (
            agentic_ids == classical_ids
            if agentic_ids is not None and classical_ids is not None
            else None
        )
        paired_delta_valid = bool(same_sample_counts and same_sample_ids is True)
        row: dict[str, Any] = {
            "evaluation": agentic.get("evaluation", ""),
            "target": agentic.get("target", ""),
            "task": agentic.get("task", ""),
            "unit": agentic.get("unit", ""),
            "classical_status": classical.get("status", "missing"),
            "agentic_status": agentic.get("status", ""),
            "classical_n_observations": classic_count,
            "agentic_n_observations": agentic_count,
            "classical_n_participants": classic_participants,
            "agentic_n_participants": agentic_participants,
            "agentic_n_unanswered": agentic.get("n_unanswered", ""),
            "same_sample_counts": same_sample_counts,
            "same_sample_ids": (
                same_sample_ids if same_sample_ids is not None else "unverified"
            ),
            "paired_delta_valid": paired_delta_valid,
        }
        for metric_name in metric_names:
            classic_value = classical.get(metric_name, "")
            agentic_value = agentic.get(metric_name, "")
            row[f"{metric_name}_classical"] = classic_value
            row[f"{metric_name}_classical_ci95_lower"] = classical.get(
                f"{metric_name}_ci95_lower", ""
            )
            row[f"{metric_name}_classical_ci95_upper"] = classical.get(
                f"{metric_name}_ci95_upper", ""
            )
            row[f"{metric_name}_agentic"] = agentic_value
            row[f"{metric_name}_agentic_ci95_lower"] = agentic.get(
                f"{metric_name}_ci95_lower", ""
            )
            row[f"{metric_name}_agentic_ci95_upper"] = agentic.get(
                f"{metric_name}_ci95_upper", ""
            )
            if paired_delta_valid and classic_value != "" and agentic_value != "":
                row[f"{metric_name}_agentic_minus_classical"] = (
                    float(agentic_value) - float(classic_value)
                )
            else:
                row[f"{metric_name}_agentic_minus_classical"] = ""
        comparison_rows.append(row)

    comparison_path = output_dir / (
        f"comparison_{classical_suffix}_vs_agentic_{agentic_suffix}.csv"
    )
    fields = sorted({field for row in comparison_rows for field in row})
    _write_csv(comparison_path, fields, comparison_rows)
    return comparison_path


def run_agentic_evaluation(
    database: str | Path,
    output_dir: str | Path,
    protocol_dir: str | Path | None = None,
    cv_folds: int = 5,
    model: str = "llama3.1",
    base_url: str = "http://127.0.0.1:11434",
    embedding_model: str = "nomic-embed-text",
    retrieval_k: int = 5,
    predictor_factory: Callable[[list[Any], str], Callable[[str], dict[str, Any]]] | None = None,
    targets: list[str] | None = None,
    evaluation_scope: str = "both",
    progress_callback: Callable[[str], None] | None = None,
    classical_metrics_path: str | Path | None = None,
) -> dict[str, Path]:
    if evaluation_scope not in {"both", "holdout", "cv"}:
        raise ValueError("evaluation_scope must be one of: both, holdout, cv")
    if predictor_factory is None:
        from langchain_core.documents import Document
        from clinical_asr_api.evidence_graph import create_evidence_graph, _read_documents

        protocol_documents = _read_documents(protocol_dir) if protocol_dir is not None else []

        def make_predictor(documents: list[Any], requested_target: str):
            graph = create_evidence_graph(
                index_dir=None,
                model=model,
                base_url=base_url,
                embedding_model=embedding_model,
                retrieval_k=retrieval_k,
                documents=documents,
                run_evidence_analysis=False,
            )

            def predict(transcript: str) -> dict[str, Any]:
                result = graph.invoke(
                    {"transcript": transcript, "requested_target": requested_target}
                )
                return result.get("agentic_prediction", {})

            return predict

        predictor_factory = make_predictor
    else:
        protocol_documents = []
        if protocol_dir is not None:
            from clinical_asr_api.evidence_graph import _read_documents

            protocol_documents = _read_documents(protocol_dir)

    rows = load_training_rows(database)
    all_predictions: list[dict[str, Any]] = []
    all_skipped: list[dict[str, Any]] = []
    selected_targets = set(targets or [key for key, _ in TARGETS])
    unknown_targets = selected_targets - {key for key, _ in TARGETS}
    if unknown_targets:
        raise ValueError(f"Unsupported agentic evaluation targets: {sorted(unknown_targets)}")
    for target_key, task in TARGETS:
        if target_key not in selected_targets:
            continue
        target_sets = _target_rows(rows, target_key)
        for samples in target_sets:
            target = str(samples[0]["target"])
            try:
                holdout_splits = _make_splits(samples, target, task, folds=5, random_state=42)
            except ValueError as error:
                all_skipped.extend(
                    [
                        _not_run_metric("holdout", "reserved_test", target, task, samples, error),
                        _not_run_metric("cv", "full_cohort_no_holdout", target, task, samples, error),
                    ]
                )
                continue

            holdout_train, holdout_test = holdout_splits[0]
            if evaluation_scope in {"both", "holdout"}:
                all_predictions.extend(
                    _fold_prediction_rows(
                    samples,
                    holdout_train,
                    holdout_test,
                    target,
                    task,
                    "holdout",
                    "reserved_test",
                    1,
                    protocol_documents,
                    predictor_factory,
                    progress_callback,
                )
                )
            cv_samples = [samples[int(index)] for index in holdout_train]
            try:
                cv_splits = _make_splits(
                    cv_samples, target, task, folds=cv_folds, random_state=43
                )
            except ValueError as error:
                all_skipped.append(
                    _not_run_metric(
                        "cv", "holdout_training_partition", target, task, cv_samples, error
                    )
                )
                continue

            if evaluation_scope in {"both", "cv"}:
                for fold_number, (train_indices, test_indices) in enumerate(cv_splits, start=1):
                    all_predictions.extend(
                        _fold_prediction_rows(
                        cv_samples,
                        train_indices,
                        test_indices,
                        target,
                        task,
                        "cv",
                        "holdout_training_partition",
                        fold_number,
                        protocol_documents,
                        predictor_factory,
                        progress_callback,
                    )
                    )

    if not all_predictions and not all_skipped:
        raise ValueError("No labeled target samples with nonempty transcripts were found")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    suffix = re.sub(r"[^a-zA-Z0-9_-]+", "_", model).strip("_").lower()
    prediction_path = output / f"predictions_agentic_{suffix}.csv"
    participant_path = output / f"predictions_agentic_participant_{suffix}.csv"
    metrics_path = output / f"metrics_agentic_{suffix}.csv"
    summary_path = output / f"summary_agentic_{suffix}.md"
    participant_predictions = _aggregate_participant_predictions(
        [row for row in all_predictions if row["predicted"] is not None],
        "llama_rag_agentic",
    )
    metrics = _agentic_metrics(all_predictions) + all_skipped
    for row in all_predictions:
        row["llama_model"] = model
    for row in metrics:
        row["llama_model"] = model
    _write_csv(
        prediction_path,
        [
            "model_backend", "evaluation", "training_scope", "target", "task",
            "llama_model", "fold", "participant_id", "visit_id", "actual", "predicted",
            "prediction_status", "error", "class_probabilities", "rationale_json",
        ],
        all_predictions,
    )
    _write_csv(
        participant_path,
        [
            "model_backend", "evaluation", "training_scope", "target", "task",
            "unit", "participant_id", "n_visits_aggregated", "actual", "predicted",
            "actual_visit_values", "predicted_visit_values", "class_probabilities",
        ],
        participant_predictions,
    )
    metric_fields = sorted({key for row in metrics for key in row})
    _write_csv(metrics_path, metric_fields, metrics)
    write_evaluation_report(
        prediction_path,
        metrics_path,
        output,
        suffix=f"agentic_{suffix}",
        participant_predictions_path=participant_path,
    )
    generated_summary = output / f"summary_agentic_{suffix}.md"
    if generated_summary != summary_path and generated_summary.exists():
        generated_summary.replace(summary_path)
    paths = {
        "predictions": prediction_path,
        "participant_predictions": participant_path,
        "metrics": metrics_path,
        "summary": summary_path,
    }
    if classical_metrics_path is not None:
        comparison_path = _write_metric_comparison(
            metrics_path,
            Path(classical_metrics_path),
            output,
            suffix,
        )
        paths["comparison"] = comparison_path
        with summary_path.open("a", encoding="utf-8") as file:
            file.write(
                "\n## Classical comparison\n\n"
                f"Paired metric table: `{comparison_path.name}`. Delta columns are "
                "only populated when observation and participant counts match.\n"
            )
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate local Llama/RAG proposals on the classical participant-grouped splits"
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=Path(os.getenv("CLINICAL_ASR_DB", "data/research.sqlite3")),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/agentic_evaluation"))
    parser.add_argument(
        "--protocol-dir",
        type=Path,
        help="Optional fixed directory of approved protocol/codebook documents",
    )
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--model", default=os.getenv("CLINICAL_ASR_OLLAMA_MODEL", "llama3.1"))
    parser.add_argument(
        "--ollama-url",
        default=os.getenv("CLINICAL_ASR_OLLAMA_URL", "http://127.0.0.1:11434"),
    )
    parser.add_argument(
        "--embedding-model",
        default=os.getenv("CLINICAL_ASR_OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
    )
    parser.add_argument("--retrieval-k", type=int, default=5)
    parser.add_argument(
        "--evaluation-scope",
        choices=["both", "holdout", "cv"],
        default="both",
        help="Run the reserved holdout, training-partition CV, or both",
    )
    parser.add_argument(
        "--targets",
        default="diagnosis,phq9_total,gad7_total,moca_total,moca_subscores",
        help="Comma-separated training targets to evaluate",
    )
    parser.add_argument(
        "--classical-metrics",
        type=Path,
        help="Optional metrics_<backend>.csv from the classical evaluation for a side-by-side comparison",
    )
    parser.add_argument(
        "--compare-existing",
        action="store_true",
        help="Create a comparison from existing agentic and classical metric files without rerunning Ollama",
    )
    args = parser.parse_args()
    if args.compare_existing:
        if args.classical_metrics is None:
            parser.error("--compare-existing requires --classical-metrics")
        suffix = re.sub(r"[^a-zA-Z0-9_-]+", "_", args.model).strip("_").lower()
        agentic_metrics_path = args.output_dir / f"metrics_agentic_{suffix}.csv"
        if not agentic_metrics_path.is_file():
            parser.error(f"Existing agentic metrics file not found: {agentic_metrics_path}")
        agentic_predictions_path = args.output_dir / f"predictions_agentic_{suffix}.csv"
        participant_predictions_path = (
            args.output_dir / f"predictions_agentic_participant_{suffix}.csv"
        )
        summary_path = args.output_dir / f"summary_agentic_{suffix}.md"
        write_evaluation_report(
            agentic_predictions_path,
            agentic_metrics_path,
            args.output_dir,
            suffix=f"agentic_{suffix}",
            participant_predictions_path=participant_predictions_path,
        )
        comparison_path = _write_metric_comparison(
            agentic_metrics_path,
            args.classical_metrics,
            args.output_dir,
            suffix,
        )
        if summary_path.is_file():
            with summary_path.open("a", encoding="utf-8") as file:
                file.write(
                    "\n## Classical comparison\n\n"
                    f"Paired metric table: `{comparison_path.name}`. Delta columns are "
                    "only populated when observation and participant counts match.\n"
                )
        print(f"Comparison written to {comparison_path}")
        return
    try:
        paths = run_agentic_evaluation(
            args.database,
            args.output_dir,
            args.protocol_dir,
            args.cv_folds,
            args.model,
            args.ollama_url,
            args.embedding_model,
            args.retrieval_k,
            targets=[target.strip() for target in args.targets.split(",") if target.strip()],
            evaluation_scope=args.evaluation_scope,
            progress_callback=lambda message: print(message, flush=True),
            classical_metrics_path=args.classical_metrics,
        )
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    for name, path in paths.items():
        print(f"{name.replace('_', ' ').title()} written to {path}")


if __name__ == "__main__":
    main()
