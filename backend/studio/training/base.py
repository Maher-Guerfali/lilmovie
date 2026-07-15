"""LoRA trainer abstraction — one implementation per training backend."""

from __future__ import annotations

import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from studio.config import TrainingConfig
from studio.logging_setup import get_logger
from studio.models.character import Character

log = get_logger(__name__)


class TrainingError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class TrainingJob:
    character: Character
    dataset_dir: Path        # captioned, approved images
    output_dir: Path         # loras/
    dataset_size: int

    @property
    def lora_name(self) -> str:
        return self.character.id


class LoRATrainer(ABC):
    """Renders a backend config from the preset + character, runs the trainer
    subprocess, and returns the path to ``loras/<character_id>.safetensors``."""

    def __init__(self, config: TrainingConfig) -> None:
        self._config = config

    @abstractmethod
    def render_config(self, job: TrainingJob, work_dir: Path) -> Path:
        """Write the backend-native config file; return its path."""

    @abstractmethod
    def command(self, config_path: Path) -> list[str]:
        """The subprocess argv to launch training."""

    @abstractmethod
    def locate_artifact(self, job: TrainingJob, work_dir: Path) -> Path:
        """Find the final .safetensors produced by the backend."""

    def train(self, job: TrainingJob) -> Path:
        if job.dataset_size == 0:
            raise TrainingError(f"dataset for '{job.character.id}' is empty")
        captions = list(job.dataset_dir.glob("*.txt"))
        if not captions:
            raise TrainingError(
                f"no captions in {job.dataset_dir} — run caption_dataset.py first"
            )

        work_dir = job.output_dir / f".work_{job.lora_name}"
        work_dir.mkdir(parents=True, exist_ok=True)
        config_path = self.render_config(job, work_dir)
        argv = self.command(config_path)

        log.info("starting LoRA training for '%s': %s", job.character.id, " ".join(argv))
        process = subprocess.run(
            argv, cwd=self._config.trainer_path, capture_output=True, text=True
        )
        if process.returncode != 0:
            raise TrainingError(
                f"trainer exited with {process.returncode}\n"
                f"--- stdout (tail) ---\n{process.stdout[-4000:]}\n"
                f"--- stderr (tail) ---\n{process.stderr[-4000:]}"
            )

        artifact = self.locate_artifact(job, work_dir)
        final = job.output_dir / f"{job.lora_name}.safetensors"
        final.parent.mkdir(parents=True, exist_ok=True)
        artifact.replace(final)
        log.info("LoRA saved: %s", final)
        return final


def make_trainer(config: TrainingConfig) -> LoRATrainer:
    """Factory keyed on configs/config.yaml → training.backend."""
    from studio.training.ai_toolkit import AIToolkitTrainer
    from studio.training.kohya import KohyaTrainer

    backends: dict[str, type[LoRATrainer]] = {
        "ai_toolkit": AIToolkitTrainer,
        "kohya": KohyaTrainer,
    }
    try:
        return backends[config.backend](config)
    except KeyError:
        raise TrainingError(
            f"unknown training backend '{config.backend}' (choose from {sorted(backends)})"
        ) from None
