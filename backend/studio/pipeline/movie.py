"""Movie pipeline — renders a whole shot list from a movie script YAML.

Script format (see configs/example_movie.yaml):

    title: The Great Fruit Adventure
    shots:
      - character: watermelon_boy
        environment: sunny meadow with wildflowers
        action: running with dynamic motion
        images: 4
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from studio.config import AppConfig
from studio.logging_setup import get_logger
from studio.models.character import load_character
from studio.pipeline.scenes import ScenePipeline

log = get_logger(__name__)


class Shot(BaseModel):
    character: str
    environment: str
    action: str | None = None
    images: int = Field(4, ge=1, le=16)
    seed: int | None = None


class MovieScript(BaseModel):
    title: str
    shots: list[Shot]

    @classmethod
    def load(cls, path: Path) -> "MovieScript":
        return cls.model_validate(yaml.safe_load(path.read_text()))


@dataclass(slots=True)
class ShotResult:
    index: int
    shot: Shot
    images: list[Path]


class MoviePipeline:
    def __init__(self, config: AppConfig, scenes: ScenePipeline) -> None:
        self._config = config
        self._scenes = scenes

    def run(self, script_path: Path) -> list[ShotResult]:
        script = MovieScript.load(script_path)
        slug = "".join(c if c.isalnum() else "_" for c in script.title.lower())[:40]
        log.info("rendering movie '%s' (%d shots)", script.title, len(script.shots))

        results: list[ShotResult] = []
        for index, shot in enumerate(script.shots, start=1):
            character = load_character(self._config.paths.characters, shot.character)
            images = self._scenes.generate(
                character,
                environment=shot.environment,
                action=shot.action,
                seed=shot.seed,
                batch_size=shot.images,
                output_subdir=f"movies/{slug}/shot_{index:03d}",
                workflow_name="movie_generator.json",
            )
            results.append(ShotResult(index, shot, images))
            log.info("shot %03d/%03d done (%d images)", index, len(script.shots), len(images))
        return results
