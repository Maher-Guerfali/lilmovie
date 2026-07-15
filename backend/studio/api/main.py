"""AI Movie Studio REST API.

Run:  uvicorn studio.api.main:app --reload
Docs: http://localhost:8000/docs   (full reference in docs/API.md)

Long-running stages (batch generation, captioning, training) run as
background jobs; poll GET /jobs for status. The dataset loop stays
API-paced: each POST …/dataset/batch produces one batch, the client
reviews it, approves via …/images/approve, then requests the next batch.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

import studio
from studio.api.schemas import (
    ApproveRequest,
    CharacterSummary,
    DatasetProgress,
    HealthResponse,
    ImageRecord,
    JobAccepted,
    JobRecord,
    SceneRequest,
    SceneResponse,
)
from studio.container import StudioContext
from studio.models.character import Character, list_characters, load_character
from studio.models.generation import QCVerdict
from studio.training.base import TrainingJob

ctx = StudioContext()

app = FastAPI(
    title="AI Movie Studio API",
    version=studio.__version__,
    description="Identity-consistent character pipeline: FLUX + PuLID + IPAdapter + LoRA.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ctx.config.api.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _character(character_id: str) -> Character:
    try:
        return load_character(ctx.config.paths.characters, character_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc


def _run_job(job_id: int, fn, *args) -> None:
    ctx.db.update_job(job_id, "running")
    try:
        detail = fn(*args)
        ctx.db.update_job(job_id, "done", str(detail))
    except Exception as exc:  # noqa: BLE001 — job boundary
        ctx.db.update_job(job_id, "failed", f"{type(exc).__name__}: {exc}")


# ------------------------------------------------------------------ health

@app.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    return HealthResponse(
        status="ok", comfyui_online=ctx.comfy.is_alive(), version=studio.__version__
    )


# -------------------------------------------------------------- characters

@app.get("/characters", response_model=list[CharacterSummary], tags=["characters"])
def get_characters() -> list[CharacterSummary]:
    target = ctx.config.generation.target_dataset_size
    return [
        CharacterSummary.from_character(
            c,
            approved=ctx.dataset_pipeline.approved_count(c),
            target=target,
            has_lora=(ctx.config.paths.loras / f"{c.id}.safetensors").exists(),
        )
        for c in list_characters(ctx.config.paths.characters)
    ]


@app.get("/characters/{character_id}", response_model=Character, tags=["characters"])
def get_character(character_id: str) -> Character:
    return _character(character_id)


@app.post("/characters", response_model=Character, status_code=201, tags=["characters"])
def create_character(character: Character) -> Character:
    path = ctx.config.paths.characters / f"{character.id}.yaml"
    if path.exists():
        raise HTTPException(409, f"character '{character.id}' already exists")
    character.save(ctx.config.paths.characters)
    ctx.db.upsert_character(character.id, character.name, character.movie)
    return character


# ------------------------------------------------------------------ dataset

@app.get("/characters/{character_id}/dataset", response_model=DatasetProgress, tags=["dataset"])
def dataset_progress(character_id: str) -> DatasetProgress:
    character = _character(character_id)
    return DatasetProgress(
        character_id=character.id,
        approved=ctx.dataset_pipeline.approved_count(character),
        pending=ctx.db.count_by_verdict(character.id, QCVerdict.PENDING.value),
        rejected=sum(
            ctx.db.count_by_verdict(character.id, v.value)
            for v in QCVerdict if v.value.startswith("rejected")
        ),
        target=ctx.config.generation.target_dataset_size,
    )


@app.post("/characters/{character_id}/dataset/batch", response_model=JobAccepted,
          status_code=202, tags=["dataset"])
def generate_batch(character_id: str, background: BackgroundTasks) -> JobAccepted:
    character = _character(character_id)
    job_id = ctx.db.create_job("dataset", character.id)
    background.add_task(
        _run_job, job_id,
        lambda: f"batch {ctx.dataset_pipeline.generate_batch(character).batch_index} generated",
    )
    return JobAccepted(job_id=job_id)


@app.get("/characters/{character_id}/images", response_model=list[ImageRecord], tags=["dataset"])
def list_images(character_id: str, verdict: str | None = None) -> list[ImageRecord]:
    character = _character(character_id)
    return [
        ImageRecord(
            path=row["path"], verdict=row["verdict"],
            identity_score=row["identity_score"], caption=row["caption"], seed=row["seed"],
        )
        for row in ctx.db.images_for_character(character.id, verdict)
    ]


@app.get("/characters/{character_id}/images/file", tags=["dataset"])
def image_file(character_id: str, path: str) -> FileResponse:
    character = _character(character_id)
    resolved = Path(path).resolve()
    allowed = (ctx.dataset_pipeline.character_dir(character).resolve(),
               (ctx.config.paths.output).resolve())
    if not any(resolved.is_relative_to(base) for base in allowed):
        raise HTTPException(403, "path outside character dataset")
    if not resolved.exists():
        raise HTTPException(404, "image not found")
    return FileResponse(resolved)


@app.post("/characters/{character_id}/images/approve", response_model=DatasetProgress,
          tags=["dataset"])
def approve_images(character_id: str, request: ApproveRequest) -> DatasetProgress:
    """Approve pending images by path; every other pending image in the same
    batch stays pending (explicit rejection happens by omitting it from a
    later call or letting the CLI handle it)."""
    character = _character(character_id)
    approved_dir = ctx.dataset_pipeline.approved_dir(character)
    approved_dir.mkdir(parents=True, exist_ok=True)

    import shutil

    for raw in request.paths:
        source = Path(raw)
        if not source.exists():
            raise HTTPException(404, f"image not found: {raw}")
        if not source.resolve().is_relative_to(
            ctx.dataset_pipeline.character_dir(character).resolve()
        ):
            raise HTTPException(403, f"path outside character dataset: {raw}")
        target = approved_dir / source.name
        shutil.move(str(source), target)
        ctx.db.set_verdict(source, QCVerdict.APPROVED.value, target)

    return dataset_progress(character_id)


# ---------------------------------------------------------------- captions

@app.post("/characters/{character_id}/caption", response_model=JobAccepted,
          status_code=202, tags=["training"])
def caption_dataset(character_id: str, background: BackgroundTasks) -> JobAccepted:
    character = _character(character_id)
    directory = ctx.dataset_pipeline.approved_dir(character)
    job_id = ctx.db.create_job("caption", character.id)
    background.add_task(
        _run_job, job_id,
        lambda: f"{len(ctx.captioner.caption_directory(directory, character.trigger_token))} captions",
    )
    return JobAccepted(job_id=job_id)


# ---------------------------------------------------------------- training

@app.post("/characters/{character_id}/train", response_model=JobAccepted,
          status_code=202, tags=["training"])
def train_lora(character_id: str, background: BackgroundTasks) -> JobAccepted:
    character = _character(character_id)
    dataset_dir = ctx.dataset_pipeline.approved_dir(character)
    size = ctx.dataset_pipeline.approved_count(character)
    job_id = ctx.db.create_job("train", character.id)

    def _train() -> str:
        job = TrainingJob(character, dataset_dir, ctx.config.paths.loras, size)
        path = ctx.trainer.train(job)
        ctx.db.add_lora(character.id, path, ctx.config.training.steps, size)
        return str(path)

    background.add_task(_run_job, job_id, _train)
    return JobAccepted(job_id=job_id)


@app.get("/characters/{character_id}/loras", tags=["training"])
def list_loras(character_id: str) -> list[dict]:
    return ctx.db.loras_for_character(_character(character_id).id)


# ------------------------------------------------------------------- scenes

@app.post("/characters/{character_id}/scenes", response_model=SceneResponse, tags=["scenes"])
def generate_scene(character_id: str, request: SceneRequest) -> SceneResponse:
    character = _character(character_id)
    try:
        images = ctx.scene_pipeline.generate(
            character, environment=request.environment, action=request.action,
            seed=request.seed, batch_size=request.batch_size,
        )
    except FileNotFoundError as exc:
        raise HTTPException(409, str(exc)) from exc
    return SceneResponse(images=[str(p) for p in images])


# --------------------------------------------------------------------- jobs

@app.get("/jobs", response_model=list[JobRecord], tags=["system"])
def list_jobs(limit: int = 50) -> list[JobRecord]:
    return [JobRecord(**row) for row in ctx.db.list_jobs(limit)]
