import json
import os
import re
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
import numpy as np
from joblib import load

from clinical_asr_api.schemas import OutcomeInput, PredictionInput, VisitInput
from clinical_asr_api.reporting import write_inference_plot
from clinical_asr_api.storage import get_participant, initialize, save_outcome, save_visit
from clinical_asr_api.text_features import (
    ENCODER_DEFAULTS,
    encode_question_features,
)


def _question_id(record: PredictionInput) -> str:
    if record.question_id:
        return record.question_id
    match = re.search(r"_Q(\d+)(?:_[^.]*)?\.[^.]+$", record.audio_file, re.I)
    return f"Q{match.group(1)}" if match else "Q1"


def _session_dir_name(record: PredictionInput) -> str:
    stem = Path(record.audio_file).stem
    return re.sub(r"_Q\d+$", "", stem, flags=re.I)


def _question_weighted_terms(
    bundle: dict[str, Any],
    question_texts: dict[str, str],
    predicted_class: str | None,
) -> dict[str, list[dict[str, Any]]]:
    model = bundle["model"]
    vectorizer = model.named_steps["tfidfvectorizer"]
    if bundle["task"] == "classification":
        estimator = model.named_steps["logisticregression"]
        classes = [str(label) for label in estimator.classes_]
        class_index = classes.index(predicted_class)
        if len(classes) == 2:
            weights = estimator.coef_[0]
            if class_index == 0:
                weights = -weights
        else:
            weights = estimator.coef_[class_index]
    else:
        weights = model.named_steps["ridge"].coef_

    terms = vectorizer.get_feature_names_out()
    result = {}
    for question_id, text in question_texts.items():
        features = vectorizer.transform([f"{question_id}: {text}"])
        contributions = features.multiply(weights).toarray()[0]
        order = np.argsort(np.abs(contributions))[::-1]
        selected = [
            {
                "term": str(terms[index]),
                "signed_contribution": round(float(contributions[index]), 4),
            }
            for index in order
            if contributions[index] != 0 and str(terms[index]) != question_id.lower()
        ][:3]
        result[question_id] = selected
    return result


def _question_embedding_contributions(
    bundle: dict[str, Any],
    feature_row: np.ndarray,
    predicted_class: str | None,
    question_ids: set[str],
) -> dict[str, float]:
    model = bundle["model"]
    weights = model.coef_
    if bundle["task"] == "classification":
        classes = [str(label) for label in model.classes_]
        class_index = classes.index(predicted_class)
        if len(classes) == 2:
            weights = weights[0] if class_index == 1 else -weights[0]
        else:
            weights = weights[class_index]
    else:
        weights = weights.reshape(-1)
    feature_width = feature_row.shape[1]
    embedding_width = feature_width // 14
    result = {}
    for index in range(14):
        question_id = f"Q{index + 1}"
        if question_id in question_ids:
            start = index * embedding_width
            stop = start + embedding_width
            result[question_id] = float(
                np.dot(feature_row[0, start:stop], weights[start:stop])
            )
    return result


def create_app(
    database: str | Path | None = None,
    model_dir: str | Path | None = None,
    evidence_runner: Any | None = None,
    prediction_dir: str | Path | None = None,
) -> FastAPI:
    db_path = Path(database or os.getenv("CLINICAL_ASR_DB", "data/research.sqlite3"))
    models_path = Path(
        model_dir or os.getenv("CLINICAL_ASR_MODEL_DIR", "data/models")
    )
    plots_path = Path(
        prediction_dir
        or os.getenv("CLINICAL_ASR_PREDICTION_DIR", str(models_path / "prediction_plots"))
    )
    model_backend = os.getenv("CLINICAL_ASR_MODEL_BACKEND", "tfidf").lower()
    if model_backend not in {"tfidf", *ENCODER_DEFAULTS}:
        raise ValueError(
            "CLINICAL_ASR_MODEL_BACKEND must be one of: tfidf, roberta, bert"
        )
    rag_enabled = os.getenv("CLINICAL_ASR_RAG_ENABLED", "false").lower() in {
        "1",
        "true",
        "yes",
    }
    if rag_enabled and evidence_runner is None:
        try:
            from clinical_asr_api.evidence_graph import create_evidence_graph
        except ImportError as error:
            raise RuntimeError(
                "RAG is enabled but optional dependencies are missing; "
                "install the project with the rag extra"
            ) from error
        evidence_runner = create_evidence_graph(
            index_dir=os.getenv("CLINICAL_ASR_RAG_INDEX", "data/rag_index"),
            model=os.getenv("CLINICAL_ASR_OLLAMA_MODEL", "llama3.1"),
            base_url=os.getenv(
                "CLINICAL_ASR_OLLAMA_URL", "http://127.0.0.1:11434"
            ),
            embedding_model=os.getenv(
                "CLINICAL_ASR_OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"
            ),
        )
    initialize(db_path)
    app = FastAPI(
        title="Clinical ASR Research API",
        version="0.1.0",
        description="Local research prototype; not for clinical decision-making.",
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/participants/{participant_id}/visits", status_code=201)
    def add_visit(participant_id: str, visit: VisitInput) -> dict[str, str]:
        if participant_id != visit.participant_id:
            raise HTTPException(
                status_code=422, detail="Path participant_id must match request body"
            )
        visit_data = visit.model_dump(mode="json")
        save_visit(db_path, visit_data)
        return {"participant_id": participant_id, "visit_id": visit.visit_id}

    @app.post("/participants/{participant_id}/visits/{visit_id}/outcome")
    def add_outcome(
        participant_id: str, visit_id: str, outcome: OutcomeInput
    ) -> dict[str, str]:
        saved = save_outcome(
            db_path, participant_id, visit_id, outcome.model_dump(mode="json")
        )
        if not saved:
            raise HTTPException(status_code=404, detail="Visit not found")
        return {"status": "saved"}

    @app.get("/participants/{participant_id}")
    def participant(participant_id: str) -> dict[str, Any]:
        result = get_participant(db_path, participant_id)
        if result is None:
            raise HTTPException(status_code=404, detail="Participant not found")
        return result

    @app.get("/prediction-plots/{backend}/{plot_id}")
    def prediction_plot(backend: str, plot_id: str) -> FileResponse:
        if backend not in {"tfidf", *ENCODER_DEFAULTS}:
            raise HTTPException(status_code=404, detail="Prediction plot not found")
        if not re.fullmatch(r"[a-f0-9]{32}", plot_id):
            raise HTTPException(status_code=404, detail="Prediction plot not found")
        plot_path = plots_path / f"{plot_id}_{backend}.png"
        if not plot_path.is_file():
            raise HTTPException(status_code=404, detail="Prediction plot not found")
        return FileResponse(plot_path, media_type="image/png")

    @app.post("/predict")
    def predict(
        record: PredictionInput | list[PredictionInput],
    ) -> dict[str, Any]:
        manifest_path = models_path / f"manifest_{model_backend}.json"
        if model_backend == "tfidf" and not manifest_path.is_file():
            manifest_path = models_path / "manifest.json"
        if not manifest_path.is_file():
            raise HTTPException(
                status_code=503,
                detail="No fitted models found; run training with --fit-final first",
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        records = record if isinstance(record, list) else [record]
        session_dirs = {_session_dir_name(item) for item in records}
        if len(session_dirs) != 1:
            raise HTTPException(
                status_code=422,
                detail="All ASR JSON records in one prediction request must belong to one visit",
            )
        by_question: dict[str, list[str]] = defaultdict(list)
        input_files = []
        for item in records:
            input_files.append(item.audio_file)
            if item.transcript.strip():
                by_question[_question_id(item)].append(item.transcript.strip())
        question_texts = {
            question_id: " ".join(texts)
            for question_id, texts in sorted(
                by_question.items(),
                key=lambda pair: int(pair[0][1:]) if pair[0].startswith("Q") and pair[0][1:].isdigit() else 99,
            )
        }
        if not question_texts:
            raise HTTPException(
                status_code=422, detail="At least one request transcript must be nonempty"
            )
        model_text = "\n".join(
            f"{question_id}: {text}" for question_id, text in question_texts.items()
        )
        backend = manifest.get("backend", model_backend)
        if backend != model_backend:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Loaded model backend is {backend!r}; set "
                    "CLINICAL_ASR_MODEL_BACKEND to match it"
                ),
            )
        feature_row = (
            encode_question_features(
                question_texts,
                backend,
                manifest.get("encoder_model") or ENCODER_DEFAULTS[backend],
            )
            if backend != "tfidf"
            else None
        )
        model_input = [model_text] if feature_row is None else feature_row
        predictions: dict[str, Any] = {}
        reference_data: dict[str, dict[str, Any]] = {}
        for entry in manifest["models"]:
            bundle = load(models_path / entry["file"])
            model = bundle["model"]
            reference_data[bundle["target"]] = {
                "task": bundle["task"],
                "values": bundle.get("training_values", []),
            }
            if bundle["task"] == "classification":
                predicted_class = str(model.predict(model_input)[0])
                probabilities = model.predict_proba(model_input)[0]
                classes = [str(label) for label in bundle["classes"]]
                predictions[bundle["target"]] = {
                    "predicted_class": predicted_class,
                    "class_probabilities": {
                        label: float(probability)
                        for label, probability in zip(classes, probabilities)
                    },
                    "probabilities_calibrated": False,
                    (
                        "model_weighted_terms_by_question"
                        if backend == "tfidf"
                        else "model_embedding_contributions_by_question"
                    ): (
                        _question_weighted_terms(bundle, question_texts, predicted_class)
                        if backend == "tfidf"
                        else _question_embedding_contributions(
                            bundle, feature_row, predicted_class, set(question_texts)
                        )
                    ),
                }
            else:
                estimate = float(model.predict(model_input)[0])
                error = bundle["cv_abs_error_q90"]
                predictions[bundle["target"]] = {
                    "estimate": estimate,
                    "empirical_90pct_interval": (
                        [estimate - error, estimate + error] if error is not None else None
                    ),
                    "interval_is_formal_confidence_interval": False,
                    (
                        "model_weighted_terms_by_question"
                        if backend == "tfidf"
                        else "model_embedding_contributions_by_question"
                    ): (
                        _question_weighted_terms(bundle, question_texts, None)
                        if backend == "tfidf"
                        else _question_embedding_contributions(
                            bundle, feature_row, None, set(question_texts)
                        )
                    ),
                }
        if not predictions:
            raise HTTPException(
                status_code=503, detail="No fitted target models are available"
            )
        evidence_analysis = None
        agentic_prediction = None
        if evidence_runner is not None:
            try:
                result = evidence_runner.invoke(
                    {"transcript": model_text, "predictions": predictions}
                )
                evidence_analysis = result.get("report")
                agentic_prediction = result.get("agentic_prediction")
            except Exception:
                evidence_analysis = {
                    "status": "unavailable",
                    "findings": [],
                    "limitations": [
                        "Local evidence retrieval or Llama analysis was unavailable. "
                        "The supervised model outputs are unchanged."
                    ],
                    "retrieved_sources": [],
                }
                agentic_prediction = {
                    "status": "unavailable",
                    "model_backend": "llama_rag_agentic",
                    "diagnosis_label": None,
                    "phq9_total": None,
                    "gad7_total": None,
                    "moca_total": None,
                    "moca_subscores": {},
                    "rationale_findings": [],
                    "limitations": [
                        "Local Llama/RAG proposal generation was unavailable. "
                        "Classical predictions are reported separately and unchanged."
                    ],
                    "retrieved_sources": [],
                }
        plot_id = uuid.uuid4().hex
        write_inference_plot(
            reference_data, predictions, plots_path / f"{plot_id}_{backend}.png"
        )
        return {
            "model_backend": backend,
            "input_files": input_files,
            "question_transcripts": question_texts,
            "questions_missing_or_empty": [
                f"Q{number}"
                for number in range(1, 15)
                if f"Q{number}" not in question_texts
            ],
            "predictions": predictions,
            "evidence_analysis": evidence_analysis,
            "agentic_prediction": agentic_prediction,
            "visualization_url": f"/prediction-plots/{backend}/{plot_id}",
            "notice": (
                "Research prototype only. Predictions are not clinical advice; "
                "metrics require labeled evaluation data and cannot be computed "
                "from this unlabeled request. Weighted terms show model associations, "
                "not clinical facts or causal explanations. Optional Llama evidence "
                "findings are hypothesis-generating and do not change predictions."
                " Agentic proposals are a separate, unvalidated output and do not "
                "replace the supervised model or human review."
            ),
        }

    return app


app = create_app()
