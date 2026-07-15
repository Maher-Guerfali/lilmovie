"""Typed configuration.

Layering (later wins):
  1. configs/config.yaml            — checked-in defaults
  2. .env / process environment     — STUDIO_* variables

Every consumer takes an :class:`AppConfig` (dependency injection); nothing
reads the environment directly.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


class ComfyUIConfig(BaseModel):
    url: str = "http://127.0.0.1:8188"
    timeout_seconds: int = 600
    poll_interval_seconds: float = 2.0


class PathsConfig(BaseModel):
    data_root: Path = Path(".")
    characters: Path = Path("characters")
    workflows: Path = Path("workflows")
    references: Path = Path("assets/references")
    datasets: Path = Path("datasets")
    loras: Path = Path("loras")
    output: Path = Path("output")
    logs: Path = Path("logs")

    def resolve(self, root: Path) -> "PathsConfig":
        base = (root / self.data_root).resolve()
        return PathsConfig(
            data_root=base,
            **{
                name: base / getattr(self, name)
                for name in ("characters", "workflows", "references",
                             "datasets", "loras", "output", "logs")
            },
        )


class GenerationConfig(BaseModel):
    #: dataset workflow file; "dataset_generator_ipadapter.json" is the
    #: PuLID-free fallback for hosts where the PuLID node pack won't load
    workflow: str = "dataset_generator.json"
    batch_size: int = Field(10, ge=1, le=64)
    width: int = 1024
    height: int = 1024
    steps: int = Field(28, ge=1)
    cfg: float = 1.0
    guidance: float = 3.5
    sampler: str = "euler"
    scheduler: str = "simple"
    denoise: float = 1.0
    seed: int = -1
    pulid_weight: float = Field(0.9, ge=0.0, le=2.0)
    ipadapter_weight: float = Field(0.55, ge=0.0, le=2.0)
    target_dataset_size: int = Field(200, ge=1)


class QualityConfig(BaseModel):
    identity_threshold: float = Field(0.55, ge=0.0, le=1.0)
    min_face_confidence: float = 0.65
    min_face_area_ratio: float = 0.02
    max_faces: int = 1
    min_resolution: int = 768
    insightface_model: str = "antelopev2"


class CaptioningConfig(BaseModel):
    model: str = "microsoft/Florence-2-large"
    task: str = "<DETAILED_CAPTION>"
    max_new_tokens: int = 256
    prepend_trigger: bool = True


class TrainingConfig(BaseModel):
    backend: str = "ai_toolkit"
    trainer_path: Path = Path("/opt/ai-toolkit")
    base_model: str = "black-forest-labs/FLUX.1-dev"
    preset: Path = Path("configs/training_presets/flux_lora_ai_toolkit.yaml")
    steps: int = 3000
    rank: int = 16
    alpha: int = 16
    learning_rate: float = 4e-4
    batch_size: int = 1
    resolution: int = 1024
    save_every: int = 500
    sample_every: int = 500


class SceneConfig(BaseModel):
    width: int = 1344
    height: int = 576
    steps: int = 30
    guidance: float = 3.0
    lora_strength: float = 0.85
    batch_size: int = 4


class APIConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: list[str] = ["http://localhost:5173"]


class LoggingConfig(BaseModel):
    level: str = "INFO"
    file: Path = Path("logs/studio.log")


class EnvOverrides(BaseSettings):
    """Environment variables (and .env) that override config.yaml."""

    model_config = SettingsConfigDict(
        env_prefix="STUDIO_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    comfyui_url: str | None = None
    api_host: str | None = None
    api_port: int | None = None
    data_root: str | None = None
    database_path: str | None = None
    trainer_backend: str | None = None
    trainer_path: str | None = None
    log_level: str | None = None


class AppConfig(BaseModel):
    comfyui: ComfyUIConfig = ComfyUIConfig()
    paths: PathsConfig = PathsConfig()
    generation: GenerationConfig = GenerationConfig()
    quality: QualityConfig = QualityConfig()
    captioning: CaptioningConfig = CaptioningConfig()
    training: TrainingConfig = TrainingConfig()
    scenes: SceneConfig = SceneConfig()
    api: APIConfig = APIConfig()
    logging: LoggingConfig = LoggingConfig()
    database_path: Path = Path("studio.sqlite3")

    prompt_templates_path: Path = Path("configs/prompt_templates.yaml")

    @property
    def repo_root(self) -> Path:
        return _repo_root()


def load_config(config_file: Path | None = None) -> AppConfig:
    """Load config.yaml, apply STUDIO_* environment overrides, resolve paths."""
    root = _repo_root()
    config_file = config_file or root / "configs" / "config.yaml"

    raw: dict = {}
    if config_file.exists():
        raw = yaml.safe_load(config_file.read_text()) or {}

    config = AppConfig.model_validate(raw)
    env = EnvOverrides()

    if env.comfyui_url:
        config.comfyui.url = env.comfyui_url
    if env.api_host:
        config.api.host = env.api_host
    if env.api_port:
        config.api.port = env.api_port
    if env.data_root:
        config.paths.data_root = Path(env.data_root)
    if env.trainer_backend:
        config.training.backend = env.trainer_backend
    if env.trainer_path:
        config.training.trainer_path = Path(env.trainer_path)
    if env.log_level:
        config.logging.level = env.log_level

    config.paths = config.paths.resolve(root)
    config.database_path = Path(
        env.database_path or os.environ.get("STUDIO_DATABASE_PATH", root / "studio.sqlite3")
    ).resolve()
    config.prompt_templates_path = (root / config.prompt_templates_path).resolve()
    if not config.training.preset.is_absolute():
        config.training.preset = (root / config.training.preset).resolve()

    for path in (config.paths.datasets, config.paths.loras,
                 config.paths.output, config.paths.logs, config.paths.references):
        path.mkdir(parents=True, exist_ok=True)

    return config


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """Process-wide config singleton (FastAPI dependency friendly)."""
    return load_config()
