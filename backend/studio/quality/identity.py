"""InsightFace identity scoring.

Builds an embedding centroid from the character's reference images, then
scores generated images by cosine similarity against it. Heavy imports are
lazy so the rest of the pipeline works on machines without onnxruntime.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from studio.config import QualityConfig
from studio.logging_setup import get_logger
from studio.models.generation import IdentityResult

if TYPE_CHECKING:  # pragma: no cover
    from insightface.app import FaceAnalysis

log = get_logger(__name__)

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def _load_bgr(path: Path) -> "np.ndarray":
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"could not read image: {path}")
    return image


class IdentityScorer:
    def __init__(self, config: QualityConfig) -> None:
        self._config = config
        self._app: FaceAnalysis | None = None
        self._centroid: np.ndarray | None = None

    def _analyzer(self) -> "FaceAnalysis":
        if self._app is None:
            from insightface.app import FaceAnalysis

            log.info("loading InsightFace model '%s'…", self._config.insightface_model)
            self._app = FaceAnalysis(
                name=self._config.insightface_model,
                allowed_modules=["detection", "recognition"],
            )
            self._app.prepare(ctx_id=0, det_size=(640, 640))
        return self._app

    # ---------------------------------------------------------- reference

    def build_reference(self, reference_dir: Path) -> int:
        """Compute the identity centroid from all reference images.

        Returns the number of usable reference faces; raises if none found.
        """
        embeddings: list[np.ndarray] = []
        for path in sorted(reference_dir.iterdir()):
            if path.suffix.lower() not in _IMAGE_SUFFIXES:
                continue
            faces = self._analyzer().get(_load_bgr(path))
            if not faces:
                log.warning("no face found in reference %s — skipping", path.name)
                continue
            best = max(faces, key=lambda f: f.det_score)
            embeddings.append(best.normed_embedding)

        if not embeddings:
            raise ValueError(f"no usable reference faces in {reference_dir}")

        centroid = np.mean(np.stack(embeddings), axis=0)
        self._centroid = centroid / np.linalg.norm(centroid)
        log.info("identity centroid built from %d reference face(s)", len(embeddings))
        return len(embeddings)

    # ------------------------------------------------------------ scoring

    def score(self, image_path: Path) -> IdentityResult:
        if self._centroid is None:
            raise RuntimeError("call build_reference() before score()")

        image = _load_bgr(image_path)
        faces: list[Any] = self._analyzer().get(image)
        if not faces:
            return IdentityResult(0, None, None, None)

        height, width = image.shape[:2]
        best = max(faces, key=lambda f: f.det_score)
        x1, y1, x2, y2 = best.bbox
        area_ratio = float(max(0.0, (x2 - x1)) * max(0.0, (y2 - y1)) / (width * height))
        similarity = float(np.dot(best.normed_embedding, self._centroid))

        return IdentityResult(
            face_count=len(faces),
            identity_score=similarity,
            face_confidence=float(best.det_score),
            face_area_ratio=area_ratio,
        )
