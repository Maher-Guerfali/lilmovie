"""Scene generation — cinematic stills using a character's trained LoRA."""

from __future__ import annotations

from pathlib import Path

from studio.comfy import ComfyUIClient
from studio.comfy.workflow import Workflow
from studio.config import AppConfig
from studio.logging_setup import get_logger
from studio.models.character import Character
from studio.prompts import PromptGenerator

log = get_logger(__name__)


class ScenePipeline:
    def __init__(self, config: AppConfig, comfy: ComfyUIClient, prompts: PromptGenerator) -> None:
        self._config = config
        self._comfy = comfy
        self._prompts = prompts

    def lora_path(self, character: Character) -> Path:
        path = self._config.paths.loras / f"{character.id}.safetensors"
        if not path.exists():
            raise FileNotFoundError(
                f"no trained LoRA for '{character.id}' at {path} — run train_lora.py first"
            )
        return path

    def generate(
        self,
        character: Character,
        environment: str,
        action: str | None = None,
        seed: int | None = None,
        batch_size: int | None = None,
        output_subdir: str = "scenes",
        workflow_name: str = "scene_generator.json",
    ) -> list[Path]:
        scenes = self._config.scenes
        lora = self.lora_path(character)
        prompt = self._prompts.scene_prompt(character, environment, action=action, seed=seed)

        workflow = Workflow.load(self._config.paths.workflows / workflow_name).copy()
        # ComfyUI resolves lora_name relative to its models/loras directory;
        # models/README.md documents symlinking the studio loras/ folder there.
        workflow.set_input("LORA", "lora_name", lora.name)
        workflow.set_input("LORA", "strength_model", scenes.lora_strength)
        workflow.set_input("PROMPT", "text", prompt.text)
        workflow.set_input("NEGATIVE", "text", prompt.negative)
        workflow.set_input("GUIDANCE", "guidance", scenes.guidance)
        workflow.set_input("LATENT", "width", scenes.width)
        workflow.set_input("LATENT", "height", scenes.height)
        workflow.set_input("LATENT", "batch_size", batch_size or scenes.batch_size)
        workflow.set_input("SAMPLER", "seed", prompt.seed)
        workflow.set_input("SAMPLER", "steps", scenes.steps)
        workflow.set_input("SAVE", "filename_prefix", f"{character.id}/scene")

        target = self._config.paths.output / output_subdir / character.id
        slug = "".join(c if c.isalnum() else "_" for c in environment.lower())[:40]
        log.info("scene for '%s' in '%s' (%d image(s))",
                 character.id, environment, batch_size or scenes.batch_size)
        return self._comfy.run(workflow, target, stem=f"scene_{slug}")
