"""Character Manager — the interactive studio console.

    python -m studio.cli

Menu: Create Character · Generate Dataset · Review Images · Train LoRA ·
Generate Scene · Generate Movie. Each entry drives the same pipelines the
API uses; the CLI supplies the human-approval pause interactively.
"""

from __future__ import annotations

import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, IntPrompt, Prompt
from rich.table import Table

from studio.container import StudioContext
from studio.models.character import Character, list_characters, load_character
from studio.models.generation import BatchResult, GeneratedImage
from studio.training.base import TrainingJob

console = Console()


def _pick_character(ctx: StudioContext) -> Character | None:
    characters = list_characters(ctx.config.paths.characters)
    if not characters:
        console.print("[yellow]No characters yet — create one first.[/]")
        return None
    table = Table(title="Characters")
    table.add_column("#", justify="right")
    table.add_column("id")
    table.add_column("name")
    table.add_column("movie")
    table.add_column("approved", justify="right")
    table.add_column("LoRA")
    for index, character in enumerate(characters, start=1):
        has_lora = (ctx.config.paths.loras / f"{character.id}.safetensors").exists()
        table.add_row(
            str(index), character.id, character.name, character.movie,
            str(ctx.dataset_pipeline.approved_count(character)),
            "✓" if has_lora else "–",
        )
    console.print(table)
    choice = IntPrompt.ask("Pick a character", default=1)
    if not 1 <= choice <= len(characters):
        console.print("[red]invalid choice[/]")
        return None
    return characters[choice - 1]


def create_character(ctx: StudioContext) -> None:
    console.print(Panel("New character — answers land in characters/<id>.yaml"))
    data = {
        "id": Prompt.ask("id (lowercase_slug)"),
        "name": Prompt.ask("name"),
        "age": Prompt.ask("age"),
        "gender": Prompt.ask("gender"),
        "height": Prompt.ask("height", default=""),
        "body_type": Prompt.ask("body type", default=""),
        "skin_color": Prompt.ask("skin color", default=""),
        "eye_color": Prompt.ask("eye color", default=""),
        "hair": Prompt.ask("hair (color, cut, texture)"),
        "clothing_default": Prompt.ask("default clothing"),
        "style": Prompt.ask("style", default="3D Pixar-style animation, vibrant saturated colors"),
        "movie": Prompt.ask("movie", default=""),
        "identity_extra": Prompt.ask("extra identity details", default=""),
    }
    character = Character.model_validate(data)
    path = character.save(ctx.config.paths.characters)
    ctx.db.upsert_character(character.id, character.name, character.movie)
    ref_dir = ctx.config.paths.references / character.id
    ref_dir.mkdir(parents=True, exist_ok=True)
    console.print(f"[green]saved {path}[/]")
    console.print(f"Now drop 3-5 reference images into [bold]{ref_dir}[/] and run 'Generate Dataset'.")


def _review_batch(batch: BatchResult) -> list[GeneratedImage]:
    """The interactive pause: approve/reject each QC survivor."""
    console.print(
        Panel(
            f"Batch {batch.batch_index:03d}: {len(batch.pending)} image(s) passed QC, "
            f"{len(batch.rejected)} auto-rejected.\nReview in: [bold]{batch.batch_dir}[/]"
        )
    )
    if not batch.pending:
        return []
    if Confirm.ask("Approve ALL surviving images?", default=True):
        return batch.pending
    approved: list[GeneratedImage] = []
    for image in batch.pending:
        score = image.identity.identity_score if image.identity else None
        if Confirm.ask(f"  approve {image.path.name} (identity={score or 0:.3f})?", default=True):
            approved.append(image)
    return approved


def generate_dataset(ctx: StudioContext) -> None:
    character = _pick_character(ctx)
    if character is None:
        return
    target = IntPrompt.ask(
        "Target approved images", default=ctx.config.generation.target_dataset_size
    )
    if not ctx.comfy.is_alive():
        console.print(f"[red]ComfyUI is not reachable at {ctx.config.comfyui.url}[/]")
        return
    total = ctx.dataset_pipeline.run(character, target=target, approval=_review_batch)
    console.print(f"[green]dataset for '{character.id}': {total} approved image(s)[/]")


def review_images(ctx: StudioContext) -> None:
    character = _pick_character(ctx)
    if character is None:
        return
    pending = ctx.db.images_for_character(character.id, "pending")
    if not pending:
        console.print("[yellow]nothing pending review[/]")
        return
    approved_dir = ctx.dataset_pipeline.approved_dir(character)
    approved_dir.mkdir(parents=True, exist_ok=True)
    import shutil

    from studio.models.generation import QCVerdict

    for row in pending:
        source = Path(row["path"])
        if not source.exists():
            continue
        score = row["identity_score"]
        if Confirm.ask(f"approve {source.name} (identity={score or 0:.3f})?", default=True):
            target = approved_dir / source.name
            shutil.move(str(source), target)
            ctx.db.set_verdict(source, QCVerdict.APPROVED.value, target)
        else:
            target = ctx.dataset_pipeline.rejected_dir(character) / f"{source.stem}__human{source.suffix}"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), target)
            ctx.db.set_verdict(source, QCVerdict.REJECTED_HUMAN.value, target)
    console.print(f"[green]{ctx.dataset_pipeline.approved_count(character)} images approved total[/]")


def train_lora(ctx: StudioContext) -> None:
    character = _pick_character(ctx)
    if character is None:
        return
    dataset_dir = ctx.dataset_pipeline.approved_dir(character)
    size = ctx.dataset_pipeline.approved_count(character)
    console.print(f"dataset: {size} approved image(s) in {dataset_dir}")
    if size < 20 and not Confirm.ask("[yellow]fewer than 20 images — train anyway?[/]", default=False):
        return
    if not list(dataset_dir.glob("*.txt")):
        if Confirm.ask("No captions found. Caption now with Florence-2?", default=True):
            ctx.captioner.caption_directory(dataset_dir, character.trigger_token)
        else:
            return
    job = TrainingJob(character, dataset_dir, ctx.config.paths.loras, size)
    path = ctx.trainer.train(job)
    ctx.db.add_lora(character.id, path, ctx.config.training.steps, size)
    console.print(f"[green]LoRA ready: {path}[/]")


def generate_scene(ctx: StudioContext) -> None:
    character = _pick_character(ctx)
    if character is None:
        return
    environment = Prompt.ask("environment", default="rooftop overlooking the city")
    action = Prompt.ask("action (empty = random)", default="") or None
    try:
        images = ctx.scene_pipeline.generate(character, environment, action=action)
    except FileNotFoundError as exc:
        console.print(f"[red]{exc}[/]")
        return
    console.print(f"[green]{len(images)} scene image(s):[/]")
    for path in images:
        console.print(f"  {path}")


def generate_movie(ctx: StudioContext) -> None:
    default_script = ctx.config.repo_root / "configs" / "example_movie.yaml"
    script = Path(Prompt.ask("movie script YAML", default=str(default_script)))
    if not script.exists():
        console.print(f"[red]script not found: {script}[/]")
        return
    results = ctx.movie_pipeline.run(script)
    console.print(f"[green]movie rendered: {sum(len(r.images) for r in results)} images "
                  f"across {len(results)} shots (see output/movies/)[/]")


MENU = [
    ("Create Character", create_character),
    ("Generate Dataset", generate_dataset),
    ("Review Images", review_images),
    ("Train LoRA", train_lora),
    ("Generate Scene", generate_scene),
    ("Generate Movie", generate_movie),
]


def main() -> None:
    ctx = StudioContext()
    console.print(Panel.fit("[bold]AI Movie Studio[/] — character manager", border_style="green"))
    try:
        while True:
            for index, (label, _) in enumerate(MENU, start=1):
                console.print(f"  [bold]{index}[/]. {label}")
            console.print("  [bold]0[/]. Quit")
            choice = IntPrompt.ask("»", default=0)
            if choice == 0:
                break
            if 1 <= choice <= len(MENU):
                try:
                    MENU[choice - 1][1](ctx)
                except KeyboardInterrupt:
                    console.print("\n[yellow]interrupted[/]")
                except Exception as exc:  # noqa: BLE001 — menu boundary
                    console.print(f"[red]{type(exc).__name__}: {exc}[/]")
            console.print()
    finally:
        ctx.close()


if __name__ == "__main__":
    sys.exit(main())
