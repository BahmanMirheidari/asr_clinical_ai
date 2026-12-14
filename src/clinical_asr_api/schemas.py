from datetime import datetime
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ResponseInput(StrictModel):
    question_id: str = Field(min_length=1)
    text: str
    timestamp: datetime | None = None
    audio_file: str | None = None
    audio_path: str | None = None
    duration: float | None = Field(default=None, ge=0)
    word_count: int | None = Field(default=None, ge=0)
    word_timestamps: list[dict[str, Any]] = Field(default_factory=list)


class VisitInput(StrictModel):
    participant_id: str = Field(min_length=1)
    visit_id: str = Field(min_length=1)
    recorded_at: datetime | None = None
    dir_name: str | None = None
    responses: list[ResponseInput]


class OutcomeInput(StrictModel):
    diagnosis: str | None = None
    gad7_total: float | None = Field(default=None, ge=0)
    phq9_total: float | None = Field(default=None, ge=0)
    moca_total: float | None = Field(default=None, ge=0)
    age: float | None = Field(default=None, ge=0)
    gender: str | None = None
    moca_subscores: dict[str, Annotated[float, Field(ge=0)]] = Field(
        default_factory=dict
    )


class PredictionInput(StrictModel):
    audio_file: str = Field(min_length=1)
    question_id: str | None = None
    audio_path: str | None = None
    duration: float | None = Field(default=None, ge=0)
    transcript: str
    word_count: int | None = Field(default=None, ge=0)
    word_timestamps: list[dict[str, Any]] = Field(default_factory=list)
