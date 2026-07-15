"""Request/response models for the REST API."""

from __future__ import annotations

from pydantic import BaseModel, Field

from studio.models.character import Character


class HealthResponse(BaseModel):
    status: str
    comfyui_online: bool
    version: str


class CharacterSummary(BaseModel):
    id: str
    name: str
    movie: str
    approved_images: int
    target: int
    has_lora: bool

    @classmethod
    def from_character(cls, character: Character, approved: int,
                       target: int, has_lora: bool) -> "CharacterSummary":
        return cls(
            id=character.id, name=character.name, movie=character.movie,
            approved_images=approved, target=target, has_lora=has_lora,
        )


class DatasetProgress(BaseModel):
    character_id: str
    approved: int
    pending: int
    rejected: int
    target: int

    @property
    def complete(self) -> bool:
        return self.approved >= self.target


class ImageRecord(BaseModel):
    path: str
    verdict: str
    identity_score: float | None = None
    caption: str | None = None
    seed: int | None = None


class ApproveRequest(BaseModel):
    paths: list[str] = Field(min_length=1)


class SceneRequest(BaseModel):
    environment: str
    action: str | None = None
    seed: int | None = None
    batch_size: int | None = Field(None, ge=1, le=16)


class SceneResponse(BaseModel):
    images: list[str]


class JobRecord(BaseModel):
    id: int
    kind: str
    character_id: str | None
    status: str
    detail: str
    created_at: str
    updated_at: str


class JobAccepted(BaseModel):
    job_id: int
    status: str = "queued"
