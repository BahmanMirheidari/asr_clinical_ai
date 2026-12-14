import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
import numpy as np
from joblib import load

from clinical_asr_api.schemas import OutcomeInput, PredictionInput, VisitInput
from clinical_asr_api.storage import get_participant, initialize, save_outcome, save_visit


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


def create_app(
    database: str | Path | None = None,
    model_dir: str | Path | None = None,
) -> FastAPI:
    db_path = Path(database or os.getenv("CLINICAL_ASR_DB", "data/research.sqlite3"))
    models_path = Path(
        model_dir or os.getenv("CLINICAL_ASR_MODEL_DIR", "data/models")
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

    @app.post("/predict")
    def predict(
        record: PredictionInput | list[PredictionInput],
    ) -> dict[str, Any]:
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
        predictions: dict[str, Any] = {}
        for entry in manifest["models"]:
            bundle = load(models_path / entry["file"])
            model = bundle["model"]
            if bundle["task"] == "classification":
                predicted_class = str(model.predict([model_text])[0])
                probabilities = model.predict_proba([model_text])[0]
                classes = [str(label) for label in bundle["classes"]]
                predictions[bundle["target"]] = {
                    "predicted_class": predicted_class,
                    "class_probabilities": {
                        label: float(probability)
                        for label, probability in zip(classes, probabilities)
                    },
                    "probabilities_calibrated": False,
                    "model_weighted_terms_by_question": _question_weighted_terms(
                        bundle, question_texts, predicted_class
                    ),
                }
            else:
                estimate = float(model.predict([model_text])[0])
                error = bundle["cv_abs_error_q90"]
                predictions[bundle["target"]] = {
                    "estimate": estimate,
                    "empirical_90pct_interval": (
                        [estimate - error, estimate + error] if error is not None else None
                    ),
                    "interval_is_formal_confidence_interval": False,
                    "model_weighted_terms_by_question": _question_weighted_terms(
                        bundle, question_texts, None
                    ),
                }
        if not predictions:
            raise HTTPException(
                status_code=503, detail="No fitted target models are available"
            )
        return {
            "input_files": input_files,
            "question_transcripts": question_texts,
            "questions_missing_or_empty": [
                f"Q{number}"
                for number in range(1, 15)
                if f"Q{number}" not in question_texts
            ],
            "predictions": predictions,
            "notice": (
                "Research prototype only. Predictions are not clinical advice; "
                "metrics require labeled evaluation data and cannot be computed "
                "from this unlabeled request. Weighted terms show model associations, "
                "not clinical facts or causal explanations."
            ),
        }

    return app


app = create_app()
