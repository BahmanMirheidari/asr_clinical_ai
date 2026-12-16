from collections.abc import Callable
from functools import lru_cache
import platform
import sys

import numpy as np


ENCODER_DEFAULTS = {
    "roberta": "FacebookAI/roberta-base",
    "bert": "google-bert/bert-base-uncased",
}
QUESTION_COUNT = 14


def transformer_dependency_guidance(
    system: str | None = None,
    machine: str | None = None,
    python_version: tuple[int, int] | None = None,
) -> str:
    selected_system = system or sys.platform
    selected_machine = machine or platform.machine()
    selected_version = python_version or sys.version_info[:2]
    if (
        selected_system == "darwin"
        and selected_machine == "x86_64"
        and selected_version >= (3, 13)
    ):
        return (
            "Official PyTorch wheels are not available for Intel macOS with "
            "Python 3.13+. Create a Python 3.12 environment and install from "
            "public PyPI, for example: python3.12 -m venv .venv-roberta, then "
            ".venv-roberta/bin/python -m pip install --index-url "
            "https://pypi.org/simple -e '.[test,transformers]'."
        )
    return (
        "Transformer backends require PyTorch and Transformers. Install them "
        "with `.venv/bin/python -m pip install -e '.[test,transformers]'` "
        "using a package index that provides a compatible PyTorch wheel."
    )


def encode_question_features(
    question_texts: dict[str, str],
    backend: str,
    model_name: str | None = None,
    encoder: Callable[[list[str], str], np.ndarray] | None = None,
) -> np.ndarray:
    if backend not in ENCODER_DEFAULTS:
        raise ValueError(f"Unsupported transformer backend: {backend}")
    selected_model = model_name or ENCODER_DEFAULTS[backend]
    question_ids = [f"Q{number}" for number in range(1, QUESTION_COUNT + 1)]
    texts = [question_texts.get(question_id, "").strip() for question_id in question_ids]
    present_positions = [index for index, text in enumerate(texts) if text]
    if not present_positions:
        raise ValueError("At least one nonempty question transcript is required")
    if encoder is None:
        encoder = _load_encoder(selected_model)

    embeddings = np.asarray(
        encoder([texts[index] for index in present_positions], selected_model),
        dtype=np.float32,
    )
    if embeddings.ndim != 2 or embeddings.shape[0] != len(present_positions):
        raise ValueError("Encoder must return one 2D embedding row per input text")

    result = np.zeros((QUESTION_COUNT, embeddings.shape[1]), dtype=np.float32)
    for row_index, question_position in enumerate(present_positions):
        result[question_position] = embeddings[row_index]
    return result.reshape(1, -1)


@lru_cache(maxsize=3)
def _load_encoder(model_name: str) -> Callable[[list[str], str], np.ndarray]:
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as error:
        raise RuntimeError(transformer_dependency_guidance()) from error

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()

    def encode(texts: list[str], _: str) -> np.ndarray:
        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        with torch.inference_mode():
            output = model(**encoded)
            token_embeddings = output.last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).to(token_embeddings.dtype)
            pooled = (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return pooled.cpu().numpy().astype(np.float32)

    return encode


def question_embedding_contributions(
    feature_row: np.ndarray,
    coefficients: np.ndarray,
    question_ids: list[str],
) -> dict[str, float]:
    feature_width = feature_row.shape[1]
    if feature_width % QUESTION_COUNT:
        return {}
    embedding_width = feature_width // QUESTION_COUNT
    weights = np.asarray(coefficients).reshape(-1)
    if weights.size != feature_width:
        return {}
    return {
        question_id: float(
            np.dot(
                feature_row[0, index * embedding_width : (index + 1) * embedding_width],
                weights[index * embedding_width : (index + 1) * embedding_width],
            )
        )
        for index, question_id in enumerate(question_ids)
    }


def parse_question_transcripts(transcript: str) -> dict[str, str]:
    result: dict[str, list[str]] = {}
    for line in transcript.splitlines():
        question_id, separator, text = line.partition(": ")
        if separator and question_id.startswith("Q") and question_id[1:].isdigit():
            result.setdefault(question_id, []).append(text.strip())
    return {
        question_id: " ".join(text for text in texts if text)
        for question_id, texts in result.items()
    }