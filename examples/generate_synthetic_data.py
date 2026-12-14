import csv
import json
import random
from pathlib import Path


ROOT = Path(__file__).parent
ASR_DIR = ROOT / "asr_json"
CSV_PATH = ROOT / "outcomes.csv"
SEED = 20261214
CSV_FIELDS = [
    "research_ID",
    "pseudo_unq_id",
    "dir_name",
    "DIAG",
    "age",
    "gender",
    "PHQ-9",
    "GAD-7",
    "MoCA Visuospatial / Executive",
    "MoCA Naming",
    "MoCA Attention",
    "MoCA Language",
    "MoCA Abstraction",
    "MoCA Delayed Recall",
    "MoCA Orientation",
    "MoCA Total score",
]
MOCA_SUBSCORES = [
    ("MoCA Visuospatial / Executive", 5),
    ("MoCA Naming", 3),
    ("MoCA Attention", 6),
    ("MoCA Language", 3),
    ("MoCA Abstraction", 2),
    ("MoCA Delayed Recall", 5),
    ("MoCA Orientation", 6),
]


def _weighted_integer_scores(
    total: int, low_max: int, middle_min: int, middle_max: int, high_min: int, high_max: int
) -> list[int]:
    low_count = round(total * 0.80)
    middle_count = round(total * 0.15)
    high_count = total - low_count - middle_count
    scores = [RNG.randint(0, low_max) for _ in range(low_count)]
    scores.extend(RNG.randint(middle_min, middle_max) for _ in range(middle_count))
    scores.extend(RNG.randint(high_min, high_max) for _ in range(high_count))
    scores[-1] = high_max
    RNG.shuffle(scores)
    return scores


def _moca_components(total_score: int) -> dict[str, int]:
    scores = {name: maximum for name, maximum in MOCA_SUBSCORES}
    deficit = sum(maximum for _, maximum in MOCA_SUBSCORES) - total_score
    while deficit:
        available = [name for name, _ in MOCA_SUBSCORES if scores[name] > 0]
        name = RNG.choice(available)
        scores[name] -= 1
        deficit -= 1
    return scores


def _participant_plan() -> list[tuple[str, str, int]]:
    plan = []
    plan.extend(("D", "dementia", visits) for visits in [3] * 5 + [2] * 5)
    plan.extend(("M", "MCI", visits) for visits in [3] * 10 + [2] * 5 + [1] * 5)
    plan.extend(("H", "HC", visits) for visits in [1] * 20 + [2] * 2)
    return plan


def _transcript(diagnosis: str, question_number: int) -> str:
    if question_number == 1:
        scene_details = [
            "A person is standing beside a table.",
            "A small dog is looking at a ball.",
            "A cup sits beside a plate.",
            "The window is open near a chair.",
            "A bag is resting on the floor.",
        ]
        detail_count = RNG.randint(1, 3) if diagnosis == "dementia" else RNG.randint(3, 5)
        details = RNG.sample(scene_details, detail_count)
        if diagnosis == "dementia" and RNG.random() < 0.25:
            return RNG.choice(["A person there.", "I see a table.", "Um, a dog."])
        return " ".join(details)

    if question_number == 2:
        animals = [
            "ant", "bear", "cat", "deer", "dog", "dolphin", "eagle", "fox",
            "frog", "goat", "horse", "lion", "monkey", "mouse", "otter",
            "panda", "rabbit", "sheep", "tiger", "whale", "zebra",
        ]
        answer_count = (
            RNG.randint(2, 6)
            if diagnosis == "dementia"
            else RNG.randint(6, 12 if diagnosis == "MCI" else 13)
        )
        return ", ".join(RNG.sample(animals, answer_count))

    p_words = [
        "pencil", "paper", "people", "purple", "picture", "pocket", "planet",
        "pillow", "paperclip", "parade", "pepper", "puzzle", "piano", "pocketbook",
        "paint", "puddle", "parcel", "peach", "porch", "patient", "purpose",
        "popular", "prepare", "protect", "promise", "perfect", "present",
        "pleasant", "possible", "perhaps",
    ]
    answer_count = (
        RNG.randint(1, 5)
        if diagnosis == "dementia"
        else RNG.randint(6, 12 if diagnosis == "MCI" else 13)
    )
    return ", ".join(RNG.sample(p_words, answer_count))


def _word_timestamps(
    text: str, duration: float
) -> list[dict[str, float | str]]:
    timestamps = []
    words = text.split()
    interval = duration / max(len(words), 1)
    for index, word in enumerate(words):
        start = index * interval + RNG.uniform(0, interval * 0.15)
        word_duration = min(RNG.uniform(0.16, 0.58), interval * 0.65)
        timestamps.append(
            {
                "word": word,
                "start": round(start, 2),
                "end": round(start + word_duration, 2),
                "confidence": round(RNG.uniform(0.90, 0.995), 3),
            }
        )
    return timestamps


def generate() -> tuple[int, int]:
    ASR_DIR.mkdir(parents=True, exist_ok=True)
    phq_scores = _weighted_integer_scores(94, 4, 5, 10, 11, 27)
    gad_scores = _weighted_integer_scores(94, 5, 6, 12, 13, 21)
    moca_scores = [RNG.randint(26, 30) for _ in range(84)]
    moca_scores.extend(RNG.randint(15, 24) for _ in range(10))
    moca_scores[0] = 30
    RNG.shuffle(moca_scores)

    existing = {path.name for path in ASR_DIR.glob("*.json")}
    json_rows = []
    csv_rows = []
    visit_index = 0
    group_counts = {"D": 0, "M": 0, "H": 0}
    for prefix, diagnosis, visit_count in _participant_plan():
        group_counts[prefix] += 1
        participant_id = f"{prefix}{group_counts[prefix]:03d}"
        for visit_number in range(1, visit_count + 1):
            visit_index += 1
            visit_id = f"{participant_id}_visit{visit_number}"
            dir_name = f"SYN_{participant_id}_V{visit_number:02d}"
            for question_number in range(1, 4):
                audio_file = f"{dir_name}_Q{question_number}.wav"
                json_name = f"{dir_name}_Q{question_number}.json"
                transcript = _transcript(diagnosis, question_number)
                duration = 20.0 if question_number == 1 else 60.0
                timestamps = _word_timestamps(transcript, duration)
                json_rows.append(
                    (
                        json_name,
                        {
                            "audio_file": audio_file,
                            "audio_path": f"synthetic_audio/{audio_file}",
                            "duration": duration,
                            "transcript": transcript,
                            "word_count": len(transcript.split()),
                            "word_timestamps": timestamps,
                        },
                    )
                )
            components = _moca_components(moca_scores[visit_index - 1])
            row = {
                "research_ID": participant_id,
                "pseudo_unq_id": visit_id,
                "dir_name": dir_name,
                "DIAG": diagnosis,
                "age": RNG.randint(50, 85),
                "gender": RNG.choice(["F", "M"]),
                "PHQ-9": phq_scores[visit_index - 1],
                "GAD-7": gad_scores[visit_index - 1],
                "MoCA Total score": moca_scores[visit_index - 1],
                **components,
            }
            if visit_index == 1:
                row["age"] = "XX"
                row["gender"] = "X"
            csv_rows.append(row)

    expected = {name for name, _ in json_rows}
    unexpected = existing - expected
    if unexpected:
        raise ValueError(
            f"Refusing to overwrite an ASR directory containing unrelated JSON files: "
            f"{sorted(unexpected)}"
        )
    missing_indices = set(
        RNG.sample(range(len(json_rows)), round(len(json_rows) * 0.05))
    )
    while any(
        sum(
            index not in missing_indices
            for index in range(visit_index * 3, visit_index * 3 + 3)
        )
        == 0
        for visit_index in range(len(csv_rows))
    ):
        missing_indices = set(
            RNG.sample(range(len(json_rows)), round(len(json_rows) * 0.05))
        )
    for index, (name, record) in enumerate(json_rows):
        if index in missing_indices:
            record = {**record, "transcript": "", "word_count": 0, "word_timestamps": []}
        (ASR_DIR / name).write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
    with CSV_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)

    return len(csv_rows), len(json_rows)


RNG = random.Random(SEED)


if __name__ == "__main__":
    visits, records = generate()
    print(f"Wrote {visits} synthetic outcome rows and {records} ASR JSON files.")
