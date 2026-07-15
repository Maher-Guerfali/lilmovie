#!/usr/bin/env python3
"""Generate cinematic scene stills with a character's trained LoRA.

    python scripts/scene_generator.py --character watermelon_boy \
        --environment "rooftop overlooking the city" --images 4
"""

import _bootstrap  # noqa: F401

import argparse

from studio.container import StudioContext
from studio.models.character import load_character


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--character", required=True)
    parser.add_argument("--environment", required=True)
    parser.add_argument("--action", default=None)
    parser.add_argument("--images", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    ctx = StudioContext()
    try:
        character = load_character(ctx.config.paths.characters, args.character)
        if not ctx.comfy.is_alive():
            parser.error(f"ComfyUI is not reachable at {ctx.config.comfyui.url}")
        images = ctx.scene_pipeline.generate(
            character, environment=args.environment, action=args.action,
            seed=args.seed, batch_size=args.images,
        )
        for path in images:
            print(path)
        return 0
    finally:
        ctx.close()


if __name__ == "__main__":
    raise SystemExit(main())
