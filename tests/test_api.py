import asyncio
import csv
import json
from collections import defaultdict
from pathlib import Path

import httpx
import pytest

from clinical_asr_api.import_data import import_outcomes, import_visits
from clinical_asr_api.main import create_app
from clinical_asr_api.storage import (
    get_participant,
    initialize,
    save_outcome,
    save_visit,
)
from clinical_asr_api.train import fit_final_models, run_evaluation


def request(app, method, path, body=None):
    async def send():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.request(method, path, json=body)

    return asyncio.run(send())


def test_repeat_visits_and_outcomes_are_retrievable(tmp_path):
    app = create_app(tmp_path / "test.sqlite3")
    first = {
        "participant_id": "P001",
        "visit_id": "visit-1",
        "recorded_at": "2026-01-02T10:00:00Z",
        "responses": [
            {
                "question_id": "Q1",
                "text": "A sample transcript.",
                "timestamp": "2026-01-02T10:01:00Z",
            }
        ],
    }
    second = {**first, "visit_id": "visit-2", "responses": []}

    assert request(app, "POST", "/participants/P001/visits", first).status_code == 201
    assert request(app, "POST", "/participants/P001/visits", second).status_code == 201
    assert (
        request(
            app,
            "POST",
            "/participants/P001/visits/visit-1/outcome",
            {"gad7_total": 5, "moca_subscores": {"attention": 4}},
        ).status_code
        == 200
    )

    response = request(app, "GET", "/participants/P001")
    assert response.status_code == 200
    body = response.json()
    assert [visit["visit_id"] for visit in body["visits"]] == ["visit-1", "visit-2"]
    assert body["visits"][0]["responses"][0]["question_id"] == "Q1"
    assert body["visits"][0]["outcome"]["gad7_total"] == 5
    assert body["visits"][1]["outcome"] is None


def test_visit_update_replaces_transcript_without_erasing_outcome(tmp_path):
    app = create_app(tmp_path / "test.sqlite3")
    url = "/participants/P001/visits"
    visit = {
        "participant_id": "P001",
        "visit_id": "visit-1",
        "responses": [{"question_id": "Q1", "text": "Original."}],
    }
    assert request(app, "POST", url, visit).status_code == 201
    assert (
        request(
            app,
            "POST",
            "/participants/P001/visits/visit-1/outcome",
            {"phq9_total": 7},
        ).status_code
        == 200
    )
    updated = {**visit, "responses": [{"question_id": "Q1", "text": "Corrected."}]}
    assert request(app, "POST", url, updated).status_code == 201

    result = request(app, "GET", "/participants/P001").json()["visits"][0]
    assert result["responses"][0]["text"] == "Corrected."
    assert result["outcome"]["phq9_total"] == 7


def test_rejects_negative_score_and_unknown_visit(tmp_path):
    app = create_app(tmp_path / "test.sqlite3")
    invalid = request(
        app, "POST", "/participants/P001/visits/visit-1/outcome", {"gad7_total": -1}
    )
    missing = request(
        app, "POST", "/participants/P001/visits/visit-1/outcome", {"gad7_total": 1}
    )
    assert invalid.status_code == 422
    assert missing.status_code == 404


def test_imports_example_json_and_csv(tmp_path):
    root = Path(__file__).parents[1]
    database = tmp_path / "import.sqlite3"
    csv_path = root / "examples/outcomes.csv"

    assert import_outcomes(database, csv_path) == 94
    assert import_visits(database, root / "examples/asr_json") == 282
    asr_files = sorted((root / "examples/asr_json").glob("*.json"))
    assert len(asr_files) == 282
    assert sum(
        not json.loads(path.read_text(encoding="utf-8"))["transcript"]
        for path in asr_files
    ) == 14
    for question_number, expected_duration in ((1, 20.0), (2, 60.0), (3, 60.0)):
        record = next(
            data
            for path in asr_files
            if path.name.endswith(f"_Q{question_number}.json")
            for data in [json.loads(path.read_text(encoding="utf-8"))]
            if data["transcript"]
        )
        assert record["duration"] == expected_duration
        assert record["word_count"] == len(record["transcript"].split())
        if question_number == 3:
            assert all(
                word.strip(",.").lower().startswith("p")
                for word in record["transcript"].split()
            )
        if question_number == 2:
            animals = {
                "ant", "bear", "cat", "deer", "dog", "dolphin", "eagle", "fox",
                "frog", "goat", "horse", "lion", "monkey", "mouse", "otter",
                "panda", "rabbit", "sheep", "tiger", "whale", "zebra",
            }
            assert all(
                word.strip(",.").lower() in animals
                for word in record["transcript"].split()
            )
    with csv_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    participants_by_class = defaultdict(lambda: defaultdict(int))
    for row in rows:
        participants_by_class[row["DIAG"]][row["research_ID"]] += 1
    assert len(participants_by_class["dementia"]) == 10
    assert sorted(participants_by_class["dementia"].values()) == [2] * 5 + [3] * 5
    assert len(participants_by_class["MCI"]) == 20
    assert sorted(participants_by_class["MCI"].values()) == [1] * 5 + [2] * 5 + [3] * 10
    assert len(participants_by_class["HC"]) == 22
    assert sorted(participants_by_class["HC"].values()) == [1] * 20 + [2] * 2
    assert sum(int(row["PHQ-9"]) < 5 for row in rows) == 75
    assert sum(int(row["GAD-7"]) <= 5 for row in rows) == 75
    assert sum(int(row["MoCA Total score"]) > 25 for row in rows) == 84
    assert max(int(row["PHQ-9"]) for row in rows) == 27
    assert max(int(row["GAD-7"]) for row in rows) == 21
    assert all(
        sum(int(row[name]) for name in (
            "MoCA Visuospatial / Executive",
            "MoCA Naming",
            "MoCA Attention",
            "MoCA Language",
            "MoCA Abstraction",
            "MoCA Delayed Recall",
            "MoCA Orientation",
        )) == int(row["MoCA Total score"])
        for row in rows
    )

    participant = get_participant(database, "D001")
    assert participant is not None
    assert len(participant["visits"]) == 3
    first_visit = next(v for v in participant["visits"] if v["visit_id"] == "D001_visit1")
    assert first_visit["outcome"]["diagnosis"] == "dementia"
    assert [response["question_id"] for response in first_visit["responses"]] == [
        "Q1",
        "Q2",
        "Q3",
    ]
    assert first_visit["responses"][0]["audio_file"] == "SYN_D001_V01_Q1.wav"
    assert any(response["word_timestamps"] for response in first_visit["responses"])


def test_still_imports_legacy_visit_and_outcome_formats(tmp_path):
    database = tmp_path / "legacy.sqlite3"
    visits_file = tmp_path / "legacy-visits.json"
    outcomes_file = tmp_path / "legacy-outcomes.csv"
    visits_file.write_text(
        json.dumps(
            {
                "participant_id": "P100",
                "visit_id": "visit-1",
                "responses": [{"question_id": "Q1", "text": "Synthetic legacy transcript."}],
            }
        ),
        encoding="utf-8",
    )
    outcomes_file.write_text(
        'participant_id,visit_id,diagnosis,gad7_total,phq9_total,moca_total,moca_subscores\n'
        'P100,visit-1,synthetic_label,5,3,26,"{""attention"":4}"\n',
        encoding="utf-8",
    )

    assert import_visits(database, visits_file) == 1
    assert import_outcomes(database, outcomes_file) == 1
    participant = get_participant(database, "P100")
    assert participant is not None
    assert participant["visits"][0]["outcome"]["moca_subscores"]["attention"] == 4


def test_imports_research_csv_and_asr_json(tmp_path):
    database = tmp_path / "research.sqlite3"
    csv_file = tmp_path / "outcomes.tsv"
    csv_file.write_text(
        "research_ID\tpseudo_unq_id\tdir_name\tDIAG\tage\tgender\tPHQ-9\tGAD-7\t"
        "MoCA Visuospatial / Executive\tMoCA Naming\tMoCA Attention\tMoCA Language\t"
        "MoCA Abstraction\tMoCA Delayed Recall\tMoCA Orientation\tMoCA Total score\n"
        "P001\tvisit-1\tdir001\tDepression\t42\tfemale\t8\t6\t3\t2\t4\t1\t2\t4\t5\t27\n"
        "P002\tvisit-2\tdir002\tXX\tX\tXX\tX\t\tXX\t2\tX\t1\t\tX\t5\t\n",
        encoding="utf-8",
    )
    json_file = tmp_path / "dir001_Q1.json"
    json_file.write_text(
        json.dumps(
            {
                "audio_file": "dir001_Q1.wav",
                "audio_path": "/audio/dir001_Q1.wav",
                "duration": 28.14,
                "transcript": "I am feeling okay.",
                "word_count": 4,
                "word_timestamps": [{"word": "I", "start": 0.0, "end": 0.65}],
            }
        ),
        encoding="utf-8",
    )

    assert import_outcomes(database, csv_file) == 2
    assert import_visits(database, json_file) == 1

    participant = get_participant(database, "P001")
    assert participant is not None
    visit = participant["visits"][0]
    assert visit["outcome"]["phq9_total"] == 8
    assert visit["outcome"]["moca_subscores"]["delayed_recall"] == 4
    assert visit["responses"][0]["question_id"] == "Q1"
    assert visit["responses"][0]["duration"] == 28.14
    assert visit["responses"][0]["word_timestamps"][0]["word"] == "I"
    missing_visit = get_participant(database, "P002")["visits"][0]
    assert missing_visit["outcome"]["diagnosis"] is None
    assert missing_visit["outcome"]["age"] is None
    assert missing_visit["outcome"]["gender"] is None
    assert missing_visit["outcome"]["phq9_total"] is None
    assert missing_visit["outcome"]["gad7_total"] is None
    assert missing_visit["outcome"]["moca_subscores"] == {
        "naming": 2.0,
        "language": 1.0,
        "orientation": 5.0,
    }


def test_evaluation_predictions_keep_participants_grouped(tmp_path, monkeypatch):
    database = tmp_path / "training.sqlite3"
    initialize(database)
    for index in range(20):
        participant_id = f"P{index:02}"
        diagnosis = "A" if index % 2 == 0 else "B"
        visit_id = "visit-1"
        save_visit(
            database,
            {
                "participant_id": participant_id,
                "visit_id": visit_id,
                "recorded_at": None,
                "dir_name": None,
                "responses": [
                    {
                        "question_id": "Q1",
                        "text": f"transcript class {diagnosis} token{index}",
                        "timestamp": None,
                    }
                ],
            },
        )
        save_outcome(
            database,
            participant_id,
            visit_id,
            {
                "diagnosis": diagnosis,
                "phq9_total": float(index + 1),
                "gad7_total": float(index + 2),
                "moca_total": float(20 + index),
                "age": None,
                "gender": None,
                "moca_subscores": {"attention": float(index % 5 + 1)},
            },
        )
    save_visit(
        database,
        {
            "participant_id": "P00",
            "visit_id": "visit-2",
            "recorded_at": None,
            "dir_name": None,
            "responses": [
                {
                    "question_id": "Q1",
                    "text": "repeat visit class A additional words",
                    "timestamp": None,
                }
            ],
        },
    )
    save_outcome(
        database,
        "P00",
        "visit-2",
        {
            "diagnosis": "A",
            "phq9_total": 2.0,
            "gad7_total": 3.0,
            "moca_total": 21.0,
            "age": None,
            "gender": None,
            "moca_subscores": {"attention": 2.0},
        },
    )

    output_dir = tmp_path / "results"
    predictions_path, metrics_path = run_evaluation(database, output_dir)
    participant_predictions_path = output_dir / "predictions_participant_tfidf.csv"
    with predictions_path.open(newline="", encoding="utf-8") as file:
        predictions = list(csv.DictReader(file))
    with metrics_path.open(newline="", encoding="utf-8") as file:
        metrics = list(csv.DictReader(file))
    with participant_predictions_path.open(newline="", encoding="utf-8") as file:
        participant_predictions = list(csv.DictReader(file))

    diagnosis_cv = [
        row for row in predictions if row["target"] == "diagnosis" and row["evaluation"] == "cv"
    ]
    diagnosis_holdout = [
        row
        for row in predictions
        if row["target"] == "diagnosis" and row["evaluation"] == "holdout"
    ]
    cv_participants = {row["participant_id"] for row in diagnosis_cv}
    holdout_participants = {row["participant_id"] for row in diagnosis_holdout}
    assert cv_participants.isdisjoint(holdout_participants)
    assert cv_participants | holdout_participants == {
        f"P{index:02}" for index in range(20)
    }
    assert len({row["fold"] for row in diagnosis_cv}) == 5
    for evaluation_rows in (diagnosis_cv, diagnosis_holdout):
        folds_by_participant = defaultdict(set)
        for row in evaluation_rows:
            folds_by_participant[row["participant_id"]].add(row["fold"])
        assert all(len(folds) == 1 for folds in folds_by_participant.values())
    assert {
        (row["target"], row["evaluation"]) for row in metrics
    } >= {
        ("diagnosis", "cv"),
        ("phq9_total", "cv"),
        ("moca_subscores.attention", "holdout"),
    }
    assert all(row["class_probabilities"] for row in diagnosis_cv)
    assert (output_dir / "summary_tfidf.md").is_file()
    assert (output_dir / "diagnosis_cv_tfidf_confusion.png").is_file()
    metrics_by_target = {row["target"]: row for row in metrics if row["evaluation"] == "cv"}
    assert metrics_by_target["diagnosis"]["sensitivity_macro"]
    assert metrics_by_target["phq9_total"]["rmse"]
    assert metrics_by_target["phq9_total"]["training_scope"] == "holdout_training_partition"
    assert (output_dir / "predictions_participant_tfidf.csv").is_file()
    p00_aggregates = [
        row
        for row in participant_predictions
        if row["target"] == "diagnosis" and row["participant_id"] == "P00"
    ]
    assert p00_aggregates
    assert all(int(row["n_visits_aggregated"]) == 2 for row in p00_aggregates)
    diagnosis_cv_metrics = next(
        row
        for row in metrics
        if row["target"] == "diagnosis"
        and row["evaluation"] == "cv"
        and row["unit"] == "visit"
    )
    assert diagnosis_cv_metrics["roc_auc"]
    assert diagnosis_cv_metrics["roc_auc_ci95_lower"]
    assert diagnosis_cv_metrics["roc_auc_ci95_upper"]
    assert diagnosis_cv_metrics["macro_f1_ci95_lower"]
    assert any(
        row["target"] == "phq9_total"
        and row["evaluation"] == "cv"
        and row["unit"] == "participant"
        and row.get("rmse_ci95_lower")
        for row in metrics
    )

    model_dir = tmp_path / "models"
    manifest_path = fit_final_models(database, model_dir, predictions_path)
    assert manifest_path.is_file()
    app = create_app(tmp_path / "predict.sqlite3", model_dir)
    prediction = request(
        app,
        "POST",
        "/predict",
        [
            {
                "audio_file": "new_session_Q1.wav",
                "transcript": "A new synthetic transcript.",
            },
            {"audio_file": "new_session_Q2.wav", "transcript": ""},
            {
                "audio_file": "new_session_Q3.wav",
                "transcript": "paper, picture, people.",
            },
            {
                "audio_file": "new_session_Q14.wav",
                "transcript": "A person walks beside the table.",
            },
        ],
    )
    assert prediction.status_code == 200
    response_body = prediction.json()
    assert set(response_body["question_transcripts"]) == {"Q1", "Q3", "Q14"}
    assert "Q2" in response_body["questions_missing_or_empty"]
    assert "Q14" not in response_body["questions_missing_or_empty"]
    prediction_body = response_body["predictions"]
    assert prediction_body["diagnosis"]["class_probabilities"]
    assert response_body["evidence_analysis"] is None
    plot_response = request(app, "GET", response_body["visualization_url"])
    assert plot_response.status_code == 200
    assert plot_response.headers["content-type"] == "image/png"
    assert set(
        prediction_body["diagnosis"]["model_weighted_terms_by_question"]
    ) == {"Q1", "Q3", "Q14"}
    assert prediction_body["phq9_total"]["empirical_90pct_interval"]

    import numpy as np
    from clinical_asr_api import main as api_module
    from clinical_asr_api import train as training_module

    def fake_features(question_texts, backend, model_name=None):
        features = np.zeros((1, 28), dtype=np.float32)
        for question_id, text in question_texts.items():
            position = (int(question_id[1:]) - 1) * 2
            features[0, position] = 1.0 if "class A" in text else -1.0
            features[0, position + 1] = len(text)
        return features

    monkeypatch.setattr(training_module, "encode_question_features", fake_features)
    roberta_predictions, roberta_metrics = run_evaluation(
        database, output_dir, backend="roberta"
    )
    assert roberta_predictions.name == "predictions_roberta.csv"
    assert roberta_metrics.name == "metrics_roberta.csv"
    assert (output_dir / "summary_roberta.md").is_file()
    with roberta_metrics.open(newline="", encoding="utf-8") as file:
        assert {row["model_backend"] for row in csv.DictReader(file)} == {"roberta"}

    roberta_manifest = fit_final_models(
        database, model_dir, roberta_predictions, backend="roberta"
    )
    assert roberta_manifest.name == "manifest_roberta.json"
    monkeypatch.setattr(api_module, "encode_question_features", fake_features)
    monkeypatch.setenv("CLINICAL_ASR_MODEL_BACKEND", "roberta")
    roberta_app = create_app(tmp_path / "roberta-predict.sqlite3", model_dir)
    roberta_response = request(
        roberta_app,
        "POST",
        "/predict",
        {"audio_file": "unseen_roberta_Q1.wav", "transcript": "new response"},
    )
    assert roberta_response.status_code == 200
    roberta_body = roberta_response.json()
    assert roberta_body["model_backend"] == "roberta"
    assert "/prediction-plots/roberta/" in roberta_body["visualization_url"]
    assert roberta_body["predictions"]["diagnosis"][
        "model_embedding_contributions_by_question"
    ]


def test_evaluation_rejects_database_without_labeled_transcripts(tmp_path):
    database = tmp_path / "empty.sqlite3"
    initialize(database)

    with pytest.raises(ValueError, match="No labeled visits with nonempty transcripts"):
        run_evaluation(database, tmp_path / "evaluation")


def test_agentic_evaluation_reuses_classical_splits_and_excludes_heldout_evidence(tmp_path):
    from clinical_asr_api.evaluate_agentic import run_agentic_evaluation
    from clinical_asr_api.train import _make_splits, _target_rows, load_training_rows

    database = tmp_path / "agentic-training.sqlite3"
    initialize(database)
    for index in range(20):
        participant_id = f"A{index:02}"
        diagnosis = "HC" if index % 2 == 0 else "MCI"
        save_visit(
            database,
            {
                "participant_id": participant_id,
                "visit_id": "visit-1",
                "recorded_at": None,
                "dir_name": None,
                "responses": [
                    {
                        "question_id": "Q1",
                        "text": f"participant={participant_id} synthetic response",
                        "timestamp": None,
                    }
                ],
            },
        )
        save_outcome(
            database,
            participant_id,
            "visit-1",
            {
                "diagnosis": diagnosis,
                "phq9_total": None,
                "gad7_total": None,
                "moca_total": None,
                "age": None,
                "gender": None,
                "moca_subscores": {},
            },
        )

    indexed_participants_by_split = []

    def predictor_factory(documents, requested_target):
        assert requested_target == "diagnosis"
        indexed_participants = {
            document.metadata["participant_id"]
            for document in documents
            if document.metadata.get("participant_id")
        }
        indexed_participants_by_split.append(indexed_participants)

        def predict(transcript):
            test_participant = transcript.split("participant=", 1)[1].split()[0]
            assert test_participant not in indexed_participants
            return {"diagnosis_label": "HC", "rationale_findings": []}

        return predict

    output = run_agentic_evaluation(
        database,
        tmp_path / "agentic-results",
        predictor_factory=predictor_factory,
        targets=["diagnosis"],
    )
    with output["predictions"].open(newline="", encoding="utf-8") as file:
        agentic_rows = list(csv.DictReader(file))

    samples = _target_rows(load_training_rows(database), "diagnosis")[0]
    holdout_splits = _make_splits(samples, "diagnosis", "classification", 5, 42)
    holdout_train, holdout_test = holdout_splits[0]
    expected_holdout = {samples[int(index)]["participant_id"] for index in holdout_test}
    cv_samples = [samples[int(index)] for index in holdout_train]
    cv_splits = _make_splits(cv_samples, "diagnosis", "classification", 5, 43)
    expected_cv = {
        (fold, cv_samples[int(index)]["participant_id"])
        for fold, (_, test_indices) in enumerate(cv_splits, start=1)
        for index in test_indices
    }
    actual_holdout = {
        row["participant_id"] for row in agentic_rows if row["evaluation"] == "holdout"
    }
    actual_cv = {
        (int(row["fold"]), row["participant_id"])
        for row in agentic_rows
        if row["evaluation"] == "cv"
    }
    assert actual_holdout == expected_holdout
    assert actual_cv == expected_cv
    assert len(indexed_participants_by_split) == 6
    assert output["participant_predictions"].is_file()
    assert output["metrics"].is_file()
    assert output["summary"].is_file()


def test_agentic_classical_comparison_requires_matching_sample_counts(tmp_path):
    from clinical_asr_api.evaluate_agentic import _write_metric_comparison

    agentic_path = tmp_path / "metrics_agentic_llama3_1.csv"
    classical_path = tmp_path / "metrics_roberta.csv"
    rows = {
        agentic_path: [
            {
                "evaluation": "holdout",
                "target": "diagnosis",
                "task": "classification",
                "unit": "visit",
                "status": "completed",
                "n_observations": "1",
                "n_participants": "1",
                "n_unanswered": "0",
                "accuracy": "0.6",
                "accuracy_ci95_lower": "0.4",
                "accuracy_ci95_upper": "0.8",
            },
            {
                "evaluation": "cv",
                "target": "phq9_total",
                "task": "regression",
                "unit": "visit",
                "status": "completed",
                "n_observations": "1",
                "n_participants": "1",
                "n_unanswered": "1",
                "mae": "2.0",
            },
        ],
        classical_path: [
            {
                "evaluation": "holdout",
                "target": "diagnosis",
                "task": "classification",
                "unit": "visit",
                "status": "completed",
                "n_observations": "1",
                "n_participants": "1",
                "accuracy": "0.8",
                "roc_auc": "0.9",
            },
            {
                "evaluation": "cv",
                "target": "phq9_total",
                "task": "regression",
                "unit": "visit",
                "status": "completed",
                "n_observations": "1",
                "n_participants": "1",
                "mae": "1.0",
            },
            {
                "evaluation": "cv",
                "target": "phq9_total",
                "task": "regression",
                "unit": "visit",
                "status": "completed",
                "n_observations": "2",
                "n_participants": "2",
                "mae": "1.0",
            },
        ],
    }
    for path, records in rows.items():
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=sorted({key for row in records for key in row}))
            writer.writeheader()
            writer.writerows(records)
    prediction_rows = {
        tmp_path / "predictions_agentic_llama3_1.csv": [
            {"evaluation": "holdout", "target": "diagnosis", "participant_id": "P1", "visit_id": "V1", "predicted": "HC"},
            {"evaluation": "cv", "target": "phq9_total", "participant_id": "P1", "visit_id": "V2", "predicted": "3"},
        ],
        tmp_path / "predictions_roberta.csv": [
            {"evaluation": "holdout", "target": "diagnosis", "participant_id": "P1", "visit_id": "V1", "predicted": "HC"},
            {"evaluation": "cv", "target": "phq9_total", "participant_id": "P1", "visit_id": "V2", "predicted": "4"},
            {"evaluation": "cv", "target": "phq9_total", "participant_id": "P2", "visit_id": "V2", "predicted": "5"},
        ],
    }
    for path, records in prediction_rows.items():
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

    output_path = _write_metric_comparison(
        agentic_path, classical_path, tmp_path, "llama3_1"
    )
    with output_path.open(newline="", encoding="utf-8") as file:
        comparison_rows = list(csv.DictReader(file))
    classification_comparison = next(
        row for row in comparison_rows if row["target"] == "diagnosis"
    )
    regression_comparison = next(
        row for row in comparison_rows if row["target"] == "phq9_total"
    )

    assert classification_comparison["paired_delta_valid"] == "True"
    assert classification_comparison["same_sample_ids"] == "True"
    assert float(classification_comparison["accuracy_agentic_minus_classical"]) == pytest.approx(-0.2)
    assert classification_comparison["roc_auc_agentic"] == ""
    assert regression_comparison["paired_delta_valid"] == "False"
    assert regression_comparison["same_sample_ids"] == "False"
    assert regression_comparison["mae_agentic_minus_classical"] == ""


def test_transformer_question_features_keep_question_positions():
    import numpy as np

    from clinical_asr_api.text_features import encode_question_features

    calls = []

    def fake_encoder(texts, model_name):
        calls.append((texts, model_name))
        return np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

    features = encode_question_features(
        {"Q1": "first response", "Q3": "third response"},
        "roberta",
        encoder=fake_encoder,
    )

    assert features.shape == (1, 28)
    assert np.array_equal(features[0, 0:2], [1.0, 2.0])
    assert np.array_equal(features[0, 2:4], [0.0, 0.0])
    assert np.array_equal(features[0, 4:6], [3.0, 4.0])
    assert calls == [(["first response", "third response"], "FacebookAI/roberta-base")]


def test_transformer_dependency_guidance_for_intel_macos_python_313():
    from clinical_asr_api.text_features import transformer_dependency_guidance

    message = transformer_dependency_guidance(
        system="darwin", machine="x86_64", python_version=(3, 13)
    )

    assert "Python 3.12 environment" in message
    assert "https://pypi.org/simple" in message


def test_evidence_graph_adds_findings_without_changing_predictions(tmp_path):
    database = tmp_path / "training.sqlite3"
    initialize(database)
    for participant_id, diagnosis in (("P001", "HC"), ("P002", "MCI")):
        save_visit(
            database,
            {
                "participant_id": participant_id,
                "visit_id": "visit-1",
                "recorded_at": None,
                "dir_name": None,
                "responses": [{"question_id": "Q1", "text": f"{diagnosis} words", "timestamp": None}],
            },
        )
        save_outcome(
            database,
            participant_id,
            "visit-1",
            {
                "diagnosis": diagnosis,
                "phq9_total": None,
                "gad7_total": None,
                "moca_total": None,
                "age": None,
                "gender": None,
                "moca_subscores": {},
            },
        )
    output_dir = tmp_path / "results"
    predictions_path, _ = run_evaluation(database, output_dir)
    model_dir = tmp_path / "models"
    fit_final_models(database, model_dir, predictions_path)

    class EvidenceRunner:
        def invoke(self, state):
            assert "diagnosis" in state["predictions"]
            assert "transcript class" in state["transcript"]
            return {
                "report": {"findings": [], "limitations": ["test"]},
                "agentic_prediction": {
                    "model_backend": "llama_rag_agentic",
                    "diagnosis_label": "HC",
                    "phq9_total": 2,
                    "gad7_total": 1,
                    "moca_total": 28,
                    "moca_subscores": {},
                    "rationale_findings": [],
                    "limitations": [],
                    "retrieved_sources": [],
                },
            }

    app = create_app(
        tmp_path / "predict.sqlite3", model_dir, evidence_runner=EvidenceRunner()
    )
    response = request(
        app,
        "POST",
        "/predict",
        {"audio_file": "new_session_Q1.wav", "transcript": "transcript class new"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["evidence_analysis"]["limitations"] == ["test"]
    assert body["agentic_prediction"]["diagnosis_label"] == "HC"
    assert body["agentic_prediction"]["model_backend"] == "llama_rag_agentic"
    assert body["predictions"]["diagnosis"]["predicted_class"] in {"HC", "MCI"}


def test_rag_indexer_normalizes_csv_and_json_sources(tmp_path):
    pytest.importorskip("langchain_ollama")
    pytest.importorskip("langgraph")
    from clinical_asr_api import evidence_graph

    source_dir = tmp_path / "approved_sources"
    source_dir.mkdir()
    (source_dir / "protocol.md").write_text("Approved protocol excerpt.", encoding="utf-8")
    (source_dir / "labels.csv").write_text(
        "label,description\nHC,Human-reviewed example\n", encoding="utf-8"
    )
    (source_dir / "records.json").write_text(
        json.dumps([{"transcript": "example one"}, {"transcript": "example two"}]),
        encoding="utf-8",
    )

    index_dir = tmp_path / "rag_index"
    assert evidence_graph.index_knowledge(source_dir, index_dir) == 4
    indexed = json.loads((index_dir / "documents.json").read_text(encoding="utf-8"))
    assert len(indexed) == 4
    assert any(document["metadata"].get("row") == 2 for document in indexed)
    assert sum(document["metadata"].get("entry", 0) > 0 for document in indexed) == 2

    class FakeEmbeddings:
        def embed_documents(self, texts):
            return [[float(index + 1), 1.0] for index, _ in enumerate(texts)]

        def embed_query(self, text):
            return [1.0, 1.0]

    class FakeStructuredModel:
        def with_structured_output(self, schema):
            self.schema = schema
            return self

        def invoke(self, messages):
            if self.schema is evidence_graph.AgenticPrediction:
                return evidence_graph.AgenticPrediction(
                    diagnosis_label="MCI",
                    phq9_total=8,
                    gad7_total=4,
                    moca_total=24,
                    moca_subscores={"attention": 4},
                    rationale_findings=[
                        evidence_graph.AgenticFinding(
                            target="diagnosis_label",
                            transcript_quote="example one",
                            rationale="A test-only cited rationale.",
                            source_ids=["S1", "unknown"],
                        ),
                        evidence_graph.AgenticFinding(
                            target="phq9_total",
                            transcript_quote="not in transcript",
                            rationale="Fabricated quote",
                            source_ids=["S1"],
                        ),
                    ],
                    limitations=[],
                )
            return evidence_graph.EvidenceReport(
                findings=[
                    evidence_graph.EvidenceFinding(
                        target="diagnosis",
                        transcript_quote="example one",
                        observation="Quoted example text",
                        interpretation="A test-only observation",
                        source_ids=["S1", "unknown"],
                    ),
                    evidence_graph.EvidenceFinding(
                        target="diagnosis",
                        transcript_quote="not in transcript",
                        observation="Fabricated quote",
                        interpretation="Must be rejected",
                        source_ids=["S1"],
                    ),
                ],
                limitations=[],
            )

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(
        evidence_graph, "_embeddings", lambda base_url, embedding_model: FakeEmbeddings()
    )
    monkeypatch.setattr(
        evidence_graph, "ChatOllama", lambda **kwargs: FakeStructuredModel()
    )
    try:
        graph = evidence_graph.create_evidence_graph(
            index_dir, "local-test-model", "http://localhost", "local-test-embeddings"
        )
        result = graph.invoke(
            {"transcript": "example one", "predictions": {"diagnosis": "HC"}}
        )
    finally:
        monkeypatch.undo()
    assert len(result["report"]["findings"]) == 1
    assert result["report"]["findings"][0]["source_ids"] == ["S1"]
    assert result["report"]["retrieved_sources"][0]["source"]
    agentic = result["agentic_prediction"]
    assert agentic["diagnosis_label"] == "MCI"
    assert agentic["phq9_total"] == 8
    assert len(agentic["rationale_findings"]) == 1
    assert agentic["rationale_findings"][0]["source_ids"] == ["S1"]
    assert agentic["model_backend"] == "llama_rag_agentic"


def test_rag_index_cli_reports_empty_source_directory(tmp_path, monkeypatch, capsys):
    pytest.importorskip("langchain_ollama")
    from clinical_asr_api import evidence_graph

    source_dir = tmp_path / "empty_sources"
    source_dir.mkdir()
    monkeypatch.setattr(
        "sys.argv",
        [
            "evidence_graph",
            "--source-dir",
            str(source_dir),
            "--index-dir",
            str(tmp_path / "index"),
        ],
    )

    with pytest.raises(SystemExit) as error:
        evidence_graph.main()

    assert error.value.code == 2
    assert "No supported, nonempty source files found" in capsys.readouterr().err
