import asyncio
import csv
import json
from collections import defaultdict
from pathlib import Path

import httpx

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


def test_evaluation_predictions_keep_participants_grouped(tmp_path):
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
    with predictions_path.open(newline="", encoding="utf-8") as file:
        predictions = list(csv.DictReader(file))
    with metrics_path.open(newline="", encoding="utf-8") as file:
        metrics = list(csv.DictReader(file))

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
    assert (output_dir / "summary.md").is_file()
    assert (output_dir / "diagnosis_cv_confusion.png").is_file()
    metrics_by_target = {row["target"]: row for row in metrics if row["evaluation"] == "cv"}
    assert metrics_by_target["diagnosis"]["sensitivity_macro"]
    assert metrics_by_target["phq9_total"]["rmse"]
    assert metrics_by_target["phq9_total"]["training_scope"] == "holdout_training_partition"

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
    assert set(
        prediction_body["diagnosis"]["model_weighted_terms_by_question"]
    ) == {"Q1", "Q3", "Q14"}
    assert prediction_body["phq9_total"]["empirical_90pct_interval"]
