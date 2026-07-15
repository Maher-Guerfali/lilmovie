#!/usr/bin/env python3
"""Train one character LoRA from the approved, captioned dataset.

    python scripts/train_lora.py --character watermelon_boy
    STUDIO_TRAINER_BACKEND=kohya python scripts/train_lora.py --character soldier

Output: loras/<character_id>.safetensors
"""

import _bootstrap  # noqa: F401

import argparse

from studio.container import StudioContext
from studio.models.character import load_character
from studio.training.base import TrainingJob


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--character", required=True)
    parser.add_argument("--min-images", type=int, default=20,
                        help="refuse to train below this dataset size (default 20)")
    args = parser.parse_args()

    ctx = StudioContext()
    try:
        character = load_character(ctx.config.paths.characters, args.character)
        dataset_dir = ctx.dataset_pipeline.approved_dir(character)
        size = ctx.dataset_pipeline.approved_count(character)
        if size < args.min_images:
            parser.error(
                f"only {size} approved image(s) for '{character.id}' "
                f"(need {args.min_images}; generate more or pass --min-images)"
            )
        job = TrainingJob(character, dataset_dir, ctx.config.paths.loras, size)
        path = ctx.trainer.train(job)
        ctx.db.add_lora(character.id, path, ctx.config.training.steps, size)
        print(f"LoRA ready: {path}")
        return 0
    finally:
        ctx.close()


if __name__ == "__main__":
    raise SystemExit(main())
