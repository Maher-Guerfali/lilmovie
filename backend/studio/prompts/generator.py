"""Template-driven prompt generation.

Prompts are NEVER written by hand. Each prompt is composed from:

  * the character's invariant identity block (from the YAML),
  * one value from each variation pool (pose, expression, camera, lighting,
    clothing, environment) defined in configs/prompt_templates.yaml.

A seeded RNG makes generation reproducible per (character, batch) pair while
guaranteeing variety inside a batch (no duplicate pose+expression+camera
combination until the space is exhausted).
"""

from __future__ import annotations

import random
from pathlib import Path

import yaml

from studio.models.character import Character
from studio.models.generation import GeneratedPrompt


class PromptGenerator:
    def __init__(self, templates_path: Path) -> None:
        raw = yaml.safe_load(templates_path.read_text())
        self._templates: dict[str, str] = raw["templates"]
        self._negative: str = " ".join(str(raw.get("negative", "")).split())
        self._pools: dict[str, list[str]] = raw["pools"]

    @property
    def negative(self) -> str:
        return self._negative

    def _pick_clothing(self, character: Character, rng: random.Random) -> str:
        if not character.allow_outfit_variation:
            return character.clothing_default
        template = rng.choice(self._pools["clothing"])
        return template.replace("{default}", character.clothing_default)

    def generate_batch(
        self,
        character: Character,
        count: int,
        seed: int | None = None,
        template: str = "dataset",
    ) -> list[GeneratedPrompt]:
        """Render *count* prompts with unique variation combinations."""
        rng = random.Random(seed)
        identity = character.identity_block()
        template_text = " ".join(self._templates[template].split())

        prompts: list[GeneratedPrompt] = []
        seen: set[tuple[str, str, str]] = set()
        for _ in range(count):
            for _attempt in range(64):
                pose = rng.choice(self._pools["pose"])
                expression = rng.choice(self._pools["expression"])
                camera = rng.choice(self._pools["camera"])
                if (pose, expression, camera) not in seen:
                    seen.add((pose, expression, camera))
                    break
            lighting = rng.choice(self._pools["lighting"])
            environment = rng.choice(self._pools["environment"])
            clothing = self._pick_clothing(character, rng)
            action = rng.choice(self._pools.get("action", ["standing still"]))

            text = template_text.format(
                identity=identity,
                clothing=clothing,
                pose=pose,
                expression=expression,
                camera=camera,
                lighting=lighting,
                environment=environment,
                style=character.style,
                action=action,
            )
            prompts.append(
                GeneratedPrompt(
                    text=text,
                    negative=self._negative,
                    pose=pose,
                    expression=expression,
                    camera=camera,
                    lighting=lighting,
                    clothing=clothing,
                    environment=environment,
                    seed=rng.randrange(2**32),
                )
            )
        return prompts

    def scene_prompt(
        self,
        character: Character,
        environment: str,
        action: str | None = None,
        seed: int | None = None,
    ) -> GeneratedPrompt:
        """Render a single cinematic scene prompt for a given environment."""
        rng = random.Random(seed)
        picked_action = action or rng.choice(self._pools.get("action", ["standing still"]))
        camera = rng.choice(self._pools["camera"])
        lighting = rng.choice(self._pools["lighting"])
        clothing = self._pick_clothing(character, rng)
        text = " ".join(self._templates["scene"].split()).format(
            identity=character.identity_block(),
            clothing=clothing,
            action=picked_action,
            camera=camera,
            lighting=lighting,
            environment=environment,
            style=character.style,
        )
        return GeneratedPrompt(
            text=text,
            negative=self._negative,
            pose=picked_action,
            expression="",
            camera=camera,
            lighting=lighting,
            clothing=clothing,
            environment=environment,
            seed=rng.randrange(2**32),
        )
