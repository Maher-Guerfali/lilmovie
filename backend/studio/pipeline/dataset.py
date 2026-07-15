"""Dataset generation pipeline (the Character Bible loop).

    load references → generate batch of N → automatic QC → PAUSE for human
    approval → next batch → … until target_dataset_size approved images.

Folder contract per character:

    datasets/<id>/batch_001/          raw batch output awaiting review
    datasets/<id>/approved/           human-approved, caption-ready
    datasets/<id>/rejected/           QC + human rejects (reason in filename)

The pause is an injected callback (``ApprovalCallback``): the CLI reviews
interactively, the API leaves batches pending and approves via endpoint calls.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable, Protocol

from studio.comfy import ComfyUIClient
from studio.comfy.workflow import Workflow
from studio.config import AppConfig
from studio.db import Database
from studio.logging_setup import get_logger
from studio.models.character import Character
from studio.models.generation import BatchResult, GeneratedImage, QCVerdict
from studio.prompts import PromptGenerator
from studio.quality import QualityFilter

log = get_logger(__name__)

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}

#: Receives the QC survivors of a batch, returns the images the human approved.
ApprovalCallback = Callable[[BatchResult], list[GeneratedImage]]


class DatasetProgress(Protocol):  # pragma: no cover - typing only
    def __call__(self, approved: int, target: int, batch_index: int) -> None: ...


def approve_all(batch: BatchResult) -> list[GeneratedImage]:
    """Non-interactive default: trust QC, approve every survivor."""
    return batch.pending


class DatasetPipeline:
    def __init__(
        self,
        config: AppConfig,
        comfy: ComfyUIClient,
        prompts: PromptGenerator,
        quality: QualityFilter,
        db: Database,
    ) -> None:
        self._config = config
        self._comfy = comfy
        self._prompts = prompts
        self._quality = quality
        self._db = db

    # ------------------------------------------------------------ helpers

    def character_dir(self, character: Character) -> Path:
        return self._config.paths.datasets / character.id

    def approved_dir(self, character: Character) -> Path:
        return self.character_dir(character) / "approved"

    def rejected_dir(self, character: Character) -> Path:
        return self.character_dir(character) / "rejected"

    def reference_images(self, character: Character) -> list[Path]:
        ref_dir = self._config.paths.references / character.id
        images = sorted(
            p for p in ref_dir.glob("*") if p.suffix.lower() in _IMAGE_SUFFIXES
        ) if ref_dir.exists() else []
        if len(images) < 3:
            raise FileNotFoundError(
                f"need at least 3 reference images in {ref_dir} (found {len(images)}); "
                "upload 3-5 clean face/body shots of the character"
            )
        return images[:5]

    def approved_count(self, character: Character) -> int:
        directory = self.approved_dir(character)
        if not directory.exists():
            return 0
        return sum(1 for p in directory.iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES)

    # ----------------------------------------------------------- workflow

    def _build_workflow(self, character: Character, references: list[Path],
                        prompt_text: str, negative: str, seed: int,
                        batch_size: int) -> Workflow:
        gen = self._config.generation
        workflow = Workflow.load(
            self._config.paths.workflows / gen.workflow
        ).copy()

        uploaded = [self._comfy.upload_image(p, subfolder=character.id) for p in references[:4]]
        for index in range(1, 5):
            # fill every slot the graph has; reuse the first ref when the
            # character has fewer references than the graph has slots
            name = uploaded[index - 1] if index <= len(uploaded) else uploaded[0]
            workflow.set_if_present(f"REF_IMAGE_{index}", "image", name)

        workflow.set_input("PROMPT", "text", prompt_text)
        workflow.set_input("NEGATIVE", "text", negative)
        workflow.set_input("GUIDANCE", "guidance", gen.guidance)
        workflow.set_input("LATENT", "width", gen.width)
        workflow.set_input("LATENT", "height", gen.height)
        workflow.set_input("LATENT", "batch_size", batch_size)
        workflow.set_input("SAMPLER", "seed", seed)
        workflow.set_input("SAMPLER", "steps", gen.steps)
        workflow.set_input("SAMPLER", "cfg", gen.cfg)
        workflow.set_input("SAMPLER", "sampler_name", gen.sampler)
        workflow.set_input("SAMPLER", "scheduler", gen.scheduler)
        workflow.set_input("SAMPLER", "denoise", gen.denoise)
        workflow.set_if_present("PULID_APPLY", "weight", gen.pulid_weight)
        workflow.set_if_present("IPADAPTER_APPLY", "weight", gen.ipadapter_weight)
        workflow.set_input("SAVE", "filename_prefix", f"{character.id}/dataset")
        return workflow

    # -------------------------------------------------------- one batch

    def generate_batch(self, character: Character) -> BatchResult:
        """Generate one QC-filtered batch; images land in batch_NNN/ as PENDING."""
        references = self.reference_images(character)
        self._db.upsert_character(character.id, character.name, character.movie)

        batch_index = self._db.next_batch_index(character.id)
        batch_dir = self.character_dir(character) / f"batch_{batch_index:03d}"
        batch_dir.mkdir(parents=True, exist_ok=True)
        batch_id = self._db.create_batch(character.id, batch_index, batch_dir)

        batch_size = self._config.generation.batch_size
        prompts = self._prompts.generate_batch(
            character, batch_size, seed=self._config.generation.seed
            if self._config.generation.seed >= 0 else None,
        )

        log.info("batch %03d for '%s': generating %d image(s)…",
                 batch_index, character.id, batch_size)

        images: list[GeneratedImage] = []
        for item, prompt in enumerate(prompts, start=1):
            workflow = self._build_workflow(
                character, references, prompt.text, prompt.negative,
                seed=prompt.seed, batch_size=1,
            )
            paths = self._comfy.run(
                workflow, batch_dir, stem=f"{character.id}_{batch_index:03d}_{item:02d}"
            )
            images.extend(GeneratedImage(path=p, prompt=prompt) for p in paths)

        self._quality.prepare(self._config.paths.references / character.id)
        survivors = self._quality.filter_batch(images, self.rejected_dir(character))

        for image in images:
            self._db.add_image(
                batch_id, image.path, image.verdict.value,
                image.identity.identity_score if image.identity else None,
                image.prompt.text if image.prompt else None,
                image.prompt.seed if image.prompt else None,
            )

        result = BatchResult(character.id, batch_index, batch_dir, images)
        log.info("batch %03d done: %d pending review, %d auto-rejected",
                 batch_index, len(survivors), len(result.rejected))
        return result

    # -------------------------------------------------------- approval

    def apply_approval(self, character: Character, batch: BatchResult,
                       approved: list[GeneratedImage]) -> int:
        """Move approved images to approved/, remaining pending to rejected/."""
        approved_dir = self.approved_dir(character)
        approved_dir.mkdir(parents=True, exist_ok=True)
        approved_paths = {image.path for image in approved}

        for image in batch.pending:
            if image.path in approved_paths:
                target = approved_dir / image.path.name
                shutil.move(str(image.path), target)
                self._db.set_verdict(image.path, QCVerdict.APPROVED.value, target)
                image.path, image.verdict = target, QCVerdict.APPROVED
            else:
                target = self.rejected_dir(character) / f"{image.path.stem}__human{image.path.suffix}"
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(image.path), target)
                self._db.set_verdict(image.path, QCVerdict.REJECTED_HUMAN.value, target)
                image.path, image.verdict = target, QCVerdict.REJECTED_HUMAN

        return len(approved_paths)

    # ------------------------------------------------------------- loop

    def run(
        self,
        character: Character,
        target: int | None = None,
        approval: ApprovalCallback = approve_all,
        max_batches: int = 100,
    ) -> int:
        """Full loop: batch → QC → approval → repeat until *target* approved."""
        target = target or self._config.generation.target_dataset_size

        for _ in range(max_batches):
            approved_count = self.approved_count(character)
            if approved_count >= target:
                log.info("target reached: %d/%d approved images for '%s'",
                         approved_count, target, character.id)
                return approved_count

            log.info("progress: %d/%d approved — generating next batch",
                     approved_count, target)
            batch = self.generate_batch(character)
            chosen = approval(batch)          # ← the human pause
            self.apply_approval(character, batch, chosen)

        return self.approved_count(character)
