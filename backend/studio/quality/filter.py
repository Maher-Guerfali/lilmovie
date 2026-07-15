"""Automatic quality control.

Rules (configs/config.yaml → quality):
  * exactly one face, above the detector-confidence floor
  * face large enough in frame
  * identity cosine similarity ≥ identity_threshold
  * image resolution ≥ min_resolution on the shortest side

Rejected images are MOVED to ``datasets/<character>/rejected/`` with the
reason encoded in the filename; survivors stay in place awaiting human review.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image

from studio.config import QualityConfig
from studio.logging_setup import get_logger
from studio.models.generation import GeneratedImage, QCVerdict
from studio.quality.identity import IdentityScorer

log = get_logger(__name__)


class QualityFilter:
    def __init__(self, config: QualityConfig, scorer: IdentityScorer) -> None:
        self._config = config
        self._scorer = scorer

    def prepare(self, reference_dir: Path) -> None:
        self._scorer.build_reference(reference_dir)

    def _verdict(self, image: GeneratedImage) -> QCVerdict:
        with Image.open(image.path) as im:
            if min(im.size) < self._config.min_resolution:
                return QCVerdict.REJECTED_LOW_RES

        result = self._scorer.score(image.path)
        image.identity = result

        if result.face_count == 0:
            return QCVerdict.REJECTED_NO_FACE
        if result.face_count > self._config.max_faces:
            return QCVerdict.REJECTED_MULTI_FACE
        if (
            result.face_confidence is None
            or result.face_confidence < self._config.min_face_confidence
            or result.face_area_ratio is None
            or result.face_area_ratio < self._config.min_face_area_ratio
        ):
            return QCVerdict.REJECTED_NO_FACE
        if result.identity_score is None or result.identity_score < self._config.identity_threshold:
            return QCVerdict.REJECTED_IDENTITY
        return QCVerdict.PENDING

    def filter_batch(self, images: list[GeneratedImage], rejected_dir: Path) -> list[GeneratedImage]:
        """Score every image; move rejects into *rejected_dir*. Returns survivors."""
        rejected_dir.mkdir(parents=True, exist_ok=True)
        survivors: list[GeneratedImage] = []

        for image in images:
            try:
                image.verdict = self._verdict(image)
            except Exception:
                log.exception("QC failed for %s — rejecting defensively", image.path.name)
                image.verdict = QCVerdict.REJECTED_NO_FACE

            if image.verdict == QCVerdict.PENDING:
                survivors.append(image)
                score = image.identity.identity_score if image.identity else None
                log.info("PASS %s (identity=%.3f)", image.path.name, score or -1.0)
            else:
                reason = image.verdict.value
                target = rejected_dir / f"{image.path.stem}__{reason}{image.path.suffix}"
                shutil.move(str(image.path), target)
                image.path = target
                log.info("REJECT %s (%s)", target.name, reason)

        log.info("QC: %d/%d image(s) passed", len(survivors), len(images))
        return survivors
