"""Value objects passed between pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path


class QCVerdict(StrEnum):
    APPROVED = "approved"       # passed QC and human review
    PENDING = "pending"         # passed QC, awaiting human review
    REJECTED_IDENTITY = "rejected_identity"
    REJECTED_NO_FACE = "rejected_no_face"
    REJECTED_MULTI_FACE = "rejected_multi_face"
    REJECTED_LOW_RES = "rejected_low_res"
    REJECTED_HUMAN = "rejected_human"


@dataclass(frozen=True, slots=True)
class GeneratedPrompt:
    """A fully rendered prompt plus the variation choices that produced it."""

    text: str
    negative: str
    pose: str
    expression: str
    camera: str
    lighting: str
    clothing: str
    environment: str
    seed: int


@dataclass(slots=True)
class IdentityResult:
    face_count: int
    identity_score: float | None      # cosine similarity vs reference centroid
    face_confidence: float | None
    face_area_ratio: float | None

    @property
    def has_single_face(self) -> bool:
        return self.face_count == 1


@dataclass(slots=True)
class GeneratedImage:
    path: Path
    prompt: GeneratedPrompt | None = None
    verdict: QCVerdict = QCVerdict.PENDING
    identity: IdentityResult | None = None


@dataclass(slots=True)
class BatchResult:
    character_id: str
    batch_index: int
    batch_dir: Path
    images: list[GeneratedImage] = field(default_factory=list)

    @property
    def pending(self) -> list[GeneratedImage]:
        return [i for i in self.images if i.verdict == QCVerdict.PENDING]

    @property
    def rejected(self) -> list[GeneratedImage]:
        return [i for i in self.images if i.verdict not in (QCVerdict.PENDING, QCVerdict.APPROVED)]
