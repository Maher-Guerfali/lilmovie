"""Kohya sd-scripts backend (flux_train_network.py) — alternative trainer."""

from __future__ import annotations

from pathlib import Path

from studio.training.base import LoRATrainer, TrainingError, TrainingJob


class KohyaTrainer(LoRATrainer):
    #: model component paths relative to the trainer checkout; override via
    #: a models/ symlink or by editing the rendered config.
    CLIP_L = "models/clip_l.safetensors"
    T5XXL = "models/t5xxl_fp16.safetensors"
    AE = "models/ae.safetensors"

    def render_config(self, job: TrainingJob, work_dir: Path) -> Path:
        preset_path = self._config.preset
        if preset_path.suffix != ".toml":
            preset_path = preset_path.parent / "flux_lora_kohya.toml"
        rendered = preset_path.read_text().format(
            base_model=self._config.base_model,
            clip_l_path=self.CLIP_L,
            t5xxl_path=self.T5XXL,
            ae_path=self.AE,
            dataset_dir=str(job.dataset_dir),
            output_dir=str(work_dir),
            lora_name=job.lora_name,
            rank=self._config.rank,
            alpha=self._config.alpha,
            steps=self._config.steps,
            batch_size=self._config.batch_size,
            learning_rate=self._config.learning_rate,
            resolution=self._config.resolution,
            save_every=self._config.save_every,
        )
        config_path = work_dir / f"{job.lora_name}_kohya.toml"
        config_path.write_text(rendered)
        return config_path

    def command(self, config_path: Path) -> list[str]:
        script = self._config.trainer_path / "flux_train_network.py"
        if not script.exists():
            raise TrainingError(
                f"kohya sd-scripts not found at {self._config.trainer_path} "
                "(set STUDIO_TRAINER_PATH or training.trainer_path)"
            )
        return [
            "accelerate", "launch", "--mixed_precision", "bf16",
            str(script), "--config_file", str(config_path),
        ]

    def locate_artifact(self, job: TrainingJob, work_dir: Path) -> Path:
        artifact = work_dir / f"{job.lora_name}.safetensors"
        if artifact.exists():
            return artifact
        candidates = sorted(
            work_dir.glob("*.safetensors"), key=lambda p: p.stat().st_mtime, reverse=True
        )
        if not candidates:
            raise TrainingError(f"no .safetensors produced under {work_dir}")
        return candidates[0]
