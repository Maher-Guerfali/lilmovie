"""AI-Toolkit (ostris/ai-toolkit) backend — the default FLUX LoRA trainer."""

from __future__ import annotations

import sys
from pathlib import Path

from studio.training.base import LoRATrainer, TrainingError, TrainingJob


class AIToolkitTrainer(LoRATrainer):
    def render_config(self, job: TrainingJob, work_dir: Path) -> Path:
        preset = self._config.preset.read_text()
        rendered = preset.format(
            lora_name=job.lora_name,
            trigger_token=job.character.trigger_token,
            dataset_dir=str(job.dataset_dir),
            output_dir=str(work_dir),
            base_model=self._config.base_model,
            rank=self._config.rank,
            alpha=self._config.alpha,
            steps=self._config.steps,
            batch_size=self._config.batch_size,
            learning_rate=self._config.learning_rate,
            save_every=self._config.save_every,
            sample_every=self._config.sample_every,
            sample_prompt=(
                f"{job.character.clothing_default}, full body shot, "
                f"soft diffused daylight, {job.character.style}"
            ),
        )
        config_path = work_dir / f"{job.lora_name}_ai_toolkit.yaml"
        config_path.write_text(rendered)
        return config_path

    def command(self, config_path: Path) -> list[str]:
        run_py = self._config.trainer_path / "run.py"
        if not run_py.exists():
            raise TrainingError(
                f"ai-toolkit not found at {self._config.trainer_path} "
                "(set STUDIO_TRAINER_PATH or training.trainer_path)"
            )
        return [sys.executable, str(run_py), str(config_path)]

    def locate_artifact(self, job: TrainingJob, work_dir: Path) -> Path:
        # ai-toolkit writes <training_folder>/<name>/<name>.safetensors
        candidates = sorted(
            work_dir.rglob(f"{job.lora_name}*.safetensors"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            raise TrainingError(f"no .safetensors produced under {work_dir}")
        return candidates[0]
