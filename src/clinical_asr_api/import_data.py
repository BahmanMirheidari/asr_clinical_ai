import argparse
import csv
import json
import os
import re
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from clinical_asr_api.schemas import OutcomeInput, VisitInput
from clinical_asr_api.storage import (
    find_visit_by_dir_name,
    initialize,
    save_asr_response,
    save_outcome,
    save_visit,
)


def _asr_json_files(source: Path) -> list[Path]:
    if source.is_dir():
        return sorted(path for path in source.rglob("*") if path.suffix.lower() == ".json")
    return [source]


def _dir_name_from_audio(audio_file: str) -> str:
    name = Path(audio_file).name
    match = re.match(r"^(.*)_Q\d+(?:_[^.]*)?\.[^.]+$", name, flags=re.I)
    if match:
        return match.group(1)
    return re.sub(r"\.[^.]+$", "", name)


def _question_id(audio_file: str) -> str:
    match = re.search(r"_Q(\d+)(?:_[^.]*)?\.[^.]+$", audio_file, flags=re.I)
    return f"Q{match.group(1)}" if match else "Q1"


def _cell_value(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return None if cleaned.casefold() in {"", "x", "xx"} else cleaned


def import_visits(database: str | Path, source: str | Path) -> int:
    initialize(database)
    count = 0
    for json_file in _asr_json_files(Path(source)):
        data = json.loads(json_file.read_text(encoding="utf-8"))
        records = data if isinstance(data, list) else [data]
        for index, value in enumerate(records, start=1):
            if {"audio_file", "transcript"} <= set(value):
                audio_file = str(value["audio_file"])
                dir_name = str(value.get("dir_name") or _dir_name_from_audio(audio_file))
                visit_key = find_visit_by_dir_name(database, dir_name)
                if visit_key is None:
                    raise ValueError(
                        f"ASR JSON item {json_file.name}:{index} has unknown dir_name "
                        f"{dir_name!r}; import the outcomes CSV first"
                    )
                response = {
                    "question_id": str(value.get("question_id") or _question_id(audio_file)),
                    "text": str(value["transcript"]),
                    "timestamp": None,
                    "audio_file": audio_file,
                    "audio_path": value.get("audio_path"),
                    "duration": value.get("duration"),
                    "word_count": value.get("word_count"),
                    "word_timestamps": value.get("word_timestamps", []),
                }
                if not save_asr_response(database, visit_key[0], visit_key[1], response):
                    raise ValueError(f"Could not save ASR JSON item {json_file.name}:{index}")
                count += 1
            else:
                try:
                    visit = VisitInput.model_validate(value)
                except ValidationError as error:
                    raise ValueError(
                        f"Invalid visit JSON item {json_file.name}:{index}: {error}"
                    ) from error
                save_visit(database, visit.model_dump(mode="json"))
                count += 1
    return count


def import_outcomes(database: str | Path, source: str | Path) -> int:
    initialize(database)
    count = 0
    with Path(source).open(newline="", encoding="utf-8-sig") as file:
        sample = file.read(4096)
        file.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t;")
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(file, dialect=dialect)
        fieldnames = [(name or "").strip() for name in (reader.fieldnames or [])]
        if len(fieldnames) != len(reader.fieldnames or []):
            reader.fieldnames = fieldnames

        participant_headers = ("research_ID", "participant_id")
        visit_headers = ("pseudo_unq_id", "visit_id")
        dir_headers = ("dir_name",)
        has_participant = any(name in fieldnames for name in participant_headers)
        has_visit = any(name in fieldnames for name in visit_headers)
        if not has_participant or not has_visit:
            raise ValueError(
                "Outcomes CSV must include research_ID/pseudo_unq_id or "
                "participant_id/visit_id columns"
            )

        for line_number, row in enumerate(reader, start=2):
            normalized = {(key or "").strip(): value for key, value in row.items()}
            participant_id = next(
                (
                    value
                    for name in participant_headers
                    if (value := _cell_value(normalized.get(name))) is not None
                ),
                "",
            )
            visit_id = next(
                (
                    value
                    for name in visit_headers
                    if (value := _cell_value(normalized.get(name))) is not None
                ),
                "",
            )
            dir_name = next(
                (
                    value
                    for name in dir_headers
                    if (value := _cell_value(normalized.get(name))) is not None
                ),
                "",
            )
            if not participant_id or not visit_id:
                raise ValueError(
                    f"Outcomes CSV row {line_number} requires participant and visit identifiers"
                )

            def number(*names: str) -> float | None:
                value = next(
                    (
                        cell
                        for name in names
                        if (cell := _cell_value(normalized.get(name))) is not None
                    ),
                    None,
                )
                if value is None:
                    return None
                try:
                    return float(value)
                except ValueError as error:
                    raise ValueError(
                        f"Invalid numeric value for {names[0]} in outcomes CSV row {line_number}"
                    ) from error

            subscores = {
                "visuospatial_executive": number("MoCA Visuospatial / Executive"),
                "naming": number("MoCA Naming"),
                "attention": number("MoCA Attention"),
                "language": number("MoCA Language"),
                "abstraction": number("MoCA Abstraction"),
                "delayed_recall": number("MoCA Delayed Recall"),
                "orientation": number("MoCA Orientation"),
            }
            subscores = {key: value for key, value in subscores.items() if value is not None}
            diagnosis_value = _cell_value(normalized.get("DIAG"))
            if diagnosis_value is None:
                diagnosis_value = _cell_value(normalized.get("diagnosis"))
            diagnosis = diagnosis_value
            legacy_subscores = _cell_value(normalized.get("moca_subscores"))
            if legacy_subscores:
                try:
                    parsed_legacy = json.loads(legacy_subscores)
                    if isinstance(parsed_legacy, dict):
                        subscores.update(
                            {key: float(value) for key, value in parsed_legacy.items()}
                        )
                except (json.JSONDecodeError, TypeError, ValueError) as error:
                    raise ValueError(
                        f"Invalid moca_subscores in outcomes CSV row {line_number}: {error}"
                    ) from error
            values: dict[str, Any] = {
                "diagnosis": diagnosis,
                "gad7_total": number("GAD-7", "gad7_total"),
                "phq9_total": number("PHQ-9", "phq9_total"),
                "moca_total": number("MoCA Total score", "moca_total"),
                "age": number("age"),
                "gender": _cell_value(normalized.get("gender")),
                "moca_subscores": subscores,
            }
            try:
                outcome = OutcomeInput.model_validate(values)
            except ValidationError as error:
                raise ValueError(f"Invalid outcomes CSV row {line_number}: {error}") from error
            save_visit(
                database,
                {
                    "participant_id": participant_id,
                    "visit_id": visit_id,
                    "recorded_at": None,
                    "dir_name": dir_name or None,
                    "responses": [],
                },
            )
            if not save_outcome(
                database,
                participant_id,
                visit_id,
                outcome.model_dump(mode="json"),
            ):
                raise ValueError(
                    f"Outcomes CSV row {line_number} references an unknown visit "
                    f"({participant_id}, {visit_id})"
                )
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import ASR JSON files and research outcomes CSV/TSV"
    )
    parser.add_argument("--visits-json", type=Path)
    parser.add_argument("--outcomes-csv", type=Path)
    parser.add_argument(
        "--database",
        type=Path,
        default=Path(os.getenv("CLINICAL_ASR_DB", "data/research.sqlite3")),
    )
    args = parser.parse_args()
    if not args.visits_json and not args.outcomes_csv:
        parser.error("provide at least one of --visits-json or --outcomes-csv")

    initialize(args.database)
    if args.outcomes_csv:
        print(f"Imported {import_outcomes(args.database, args.outcomes_csv)} outcomes")
    if args.visits_json:
        print(f"Imported {import_visits(args.database, args.visits_json)} ASR records")


if __name__ == "__main__":
    main()
