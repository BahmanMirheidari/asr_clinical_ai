import json
import sqlite3
from pathlib import Path
from typing import Any


SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS participants (
    participant_id TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS visits (
    id INTEGER PRIMARY KEY,
    participant_id TEXT NOT NULL REFERENCES participants(participant_id),
    visit_id TEXT NOT NULL,
    recorded_at TEXT,
    dir_name TEXT,
    UNIQUE (participant_id, visit_id)
);
CREATE TABLE IF NOT EXISTS responses (
    id INTEGER PRIMARY KEY,
    visit_pk INTEGER NOT NULL REFERENCES visits(id) ON DELETE CASCADE,
    question_id TEXT NOT NULL,
    text TEXT NOT NULL,
    timestamp TEXT,
    audio_file TEXT,
    audio_path TEXT,
    duration REAL,
    word_count INTEGER,
    word_timestamps TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS outcomes (
    visit_pk INTEGER PRIMARY KEY REFERENCES visits(id) ON DELETE CASCADE,
    diagnosis TEXT,
    gad7_total REAL,
    phq9_total REAL,
    moca_total REAL,
    age REAL,
    gender TEXT,
    moca_subscores TEXT NOT NULL
);
"""


def connect(database: str | Path) -> sqlite3.Connection:
    path = Path(database)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize(database: str | Path) -> None:
    with connect(database) as connection:
        connection.executescript(SCHEMA)
        visit_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(visits)")
        }
        if "dir_name" not in visit_columns:
            connection.execute("ALTER TABLE visits ADD COLUMN dir_name TEXT")

        response_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(responses)")
        }
        for name, definition in {
            "audio_file": "TEXT",
            "audio_path": "TEXT",
            "duration": "REAL",
            "word_count": "INTEGER",
            "word_timestamps": "TEXT NOT NULL DEFAULT '[]'",
        }.items():
            if name not in response_columns:
                connection.execute(
                    f"ALTER TABLE responses ADD COLUMN {name} {definition}"
                )

        outcome_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(outcomes)")
        }
        if "age" not in outcome_columns:
            connection.execute("ALTER TABLE outcomes ADD COLUMN age REAL")
        if "gender" not in outcome_columns:
            connection.execute("ALTER TABLE outcomes ADD COLUMN gender TEXT")


def save_visit(database: str | Path, visit: dict[str, Any]) -> None:
    with connect(database) as connection:
        connection.execute(
            "INSERT INTO participants (participant_id) VALUES (?) "
            "ON CONFLICT (participant_id) DO NOTHING",
            (visit["participant_id"],),
        )
        connection.execute(
            "INSERT INTO visits (participant_id, visit_id, recorded_at, dir_name) "
            "VALUES (?, ?, ?, ?) ON CONFLICT (participant_id, visit_id) "
            "DO UPDATE SET recorded_at = excluded.recorded_at, "
            "dir_name = COALESCE(excluded.dir_name, visits.dir_name)",
            (
                visit["participant_id"],
                visit["visit_id"],
                visit["recorded_at"],
                visit.get("dir_name"),
            ),
        )
        row = connection.execute(
            "SELECT id FROM visits WHERE participant_id = ? AND visit_id = ?",
            (visit["participant_id"], visit["visit_id"]),
        ).fetchone()
        connection.execute("DELETE FROM responses WHERE visit_pk = ?", (row["id"],))
        connection.executemany(
            "INSERT INTO responses (visit_pk, question_id, text, timestamp) "
            "VALUES (?, ?, ?, ?)",
            [
                (row["id"], response["question_id"], response["text"], response["timestamp"])
                for response in visit["responses"]
            ],
        )


def find_visit_by_dir_name(
    database: str | Path, dir_name: str
) -> tuple[str, str] | None:
    with connect(database) as connection:
        row = connection.execute(
            "SELECT participant_id, visit_id FROM visits WHERE dir_name = ? LIMIT 1",
            (dir_name,),
        ).fetchone()
    return (row["participant_id"], row["visit_id"]) if row else None


def save_asr_response(
    database: str | Path, participant_id: str, visit_id: str, response: dict[str, Any]
) -> bool:
    with connect(database) as connection:
        visit = connection.execute(
            "SELECT id FROM visits WHERE participant_id = ? AND visit_id = ?",
            (participant_id, visit_id),
        ).fetchone()
        if visit is None:
            return False
        connection.execute(
            "DELETE FROM responses WHERE visit_pk = ? AND question_id = ?",
            (visit["id"], response["question_id"]),
        )
        connection.execute(
            "INSERT INTO responses "
            "(visit_pk, question_id, text, timestamp, audio_file, audio_path, "
            "duration, word_count, word_timestamps) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                visit["id"],
                response["question_id"],
                response["text"],
                response.get("timestamp"),
                response.get("audio_file"),
                response.get("audio_path"),
                response.get("duration"),
                response.get("word_count"),
                json.dumps(response.get("word_timestamps", []), sort_keys=True),
            ),
        )
        return True


def save_outcome(
    database: str | Path, participant_id: str, visit_id: str, outcome: dict[str, Any]
) -> bool:
    with connect(database) as connection:
        visit = connection.execute(
            "SELECT id FROM visits WHERE participant_id = ? AND visit_id = ?",
            (participant_id, visit_id),
        ).fetchone()
        if visit is None:
            return False
        connection.execute(
            "INSERT INTO outcomes "
            "(visit_pk, diagnosis, gad7_total, phq9_total, moca_total, age, gender, "
            "moca_subscores) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT (visit_pk) DO UPDATE SET "
            "diagnosis = excluded.diagnosis, gad7_total = excluded.gad7_total, "
            "phq9_total = excluded.phq9_total, moca_total = excluded.moca_total, "
            "age = excluded.age, gender = excluded.gender, "
            "moca_subscores = excluded.moca_subscores",
            (
                visit["id"],
                outcome["diagnosis"],
                outcome["gad7_total"],
                outcome["phq9_total"],
                outcome["moca_total"],
                outcome["age"],
                outcome["gender"],
                json.dumps(outcome["moca_subscores"], sort_keys=True),
            ),
        )
        return True


def get_participant(database: str | Path, participant_id: str) -> dict[str, Any] | None:
    with connect(database) as connection:
        participant = connection.execute(
            "SELECT participant_id FROM participants WHERE participant_id = ?",
            (participant_id,),
        ).fetchone()
        if participant is None:
            return None

        visits = connection.execute(
            "SELECT id, visit_id, recorded_at FROM visits "
            "WHERE participant_id = ? ORDER BY recorded_at, visit_id",
            (participant_id,),
        ).fetchall()
        result = {"participant_id": participant_id, "visits": []}
        for visit in visits:
            responses = connection.execute(
                "SELECT question_id, text, timestamp, audio_file, audio_path, "
                "duration, word_count, word_timestamps FROM responses "
                "WHERE visit_pk = ? ORDER BY id",
                (visit["id"],),
            ).fetchall()
            outcome = connection.execute(
                "SELECT diagnosis, gad7_total, phq9_total, moca_total, age, gender, "
                "moca_subscores "
                "FROM outcomes WHERE visit_pk = ?",
                (visit["id"],),
            ).fetchone()
            response_items = []
            for response in responses:
                item = dict(response)
                item["word_timestamps"] = json.loads(item["word_timestamps"])
                response_items.append(item)
            result["visits"].append(
                {
                    "visit_id": visit["visit_id"],
                    "recorded_at": visit["recorded_at"],
                    "responses": response_items,
                    "outcome": (
                        {
                            **dict(outcome),
                            "moca_subscores": json.loads(outcome["moca_subscores"]),
                        }
                        if outcome
                        else None
                    ),
                }
            )
        return result
