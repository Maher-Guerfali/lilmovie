"""Composition root — wires configuration into concrete services.

Every pipeline/service receives its dependencies through the constructor;
this is the only place objects are instantiated, so backends (trainer, QC,
captioner) can be swapped in one location or replaced by fakes in tests.
"""

from __future__ import annotations

from functools import cached_property

from studio.captioning import Florence2Captioner
from studio.comfy import ComfyUIClient
from studio.config import AppConfig, load_config
from studio.db import Database
from studio.logging_setup import setup_logging
from studio.pipeline.dataset import DatasetPipeline
from studio.pipeline.movie import MoviePipeline
from studio.pipeline.scenes import ScenePipeline
from studio.prompts import PromptGenerator
from studio.quality import IdentityScorer, QualityFilter
from studio.training import LoRATrainer, make_trainer


class StudioContext:
    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or load_config()
        setup_logging(self.config.logging.level, self.config.paths.logs / "studio.log")

    @cached_property
    def db(self) -> Database:
        return Database(self.config.database_path)

    @cached_property
    def comfy(self) -> ComfyUIClient:
        return ComfyUIClient(
            self.config.comfyui.url,
            timeout_seconds=self.config.comfyui.timeout_seconds,
            poll_interval=self.config.comfyui.poll_interval_seconds,
        )

    @cached_property
    def prompts(self) -> PromptGenerator:
        return PromptGenerator(self.config.prompt_templates_path)

    @cached_property
    def quality(self) -> QualityFilter:
        return QualityFilter(self.config.quality, IdentityScorer(self.config.quality))

    @cached_property
    def captioner(self) -> Florence2Captioner:
        return Florence2Captioner(self.config.captioning)

    @cached_property
    def trainer(self) -> LoRATrainer:
        return make_trainer(self.config.training)

    @cached_property
    def dataset_pipeline(self) -> DatasetPipeline:
        return DatasetPipeline(
            config=self.config, comfy=self.comfy, prompts=self.prompts,
            quality=self.quality, db=self.db,
        )

    @cached_property
    def scene_pipeline(self) -> ScenePipeline:
        return ScenePipeline(config=self.config, comfy=self.comfy, prompts=self.prompts)

    @cached_property
    def movie_pipeline(self) -> MoviePipeline:
        return MoviePipeline(config=self.config, scenes=self.scene_pipeline)

    def close(self) -> None:
        if "db" in self.__dict__:
            self.db.close()
        if "comfy" in self.__dict__:
            self.comfy.close()
