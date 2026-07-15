#!/usr/bin/env python3
"""Render a full movie shot list from a script YAML.

    python scripts/movie_pipeline.py --script configs/example_movie.yaml

Each shot uses the character's trained LoRA; output lands in
output/movies/<title>/shot_NNN/.
"""

import _bootstrap  # noqa: F401

import argparse
from pathlib import Path

from studio.container import StudioContext


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--script", type=Path, required=True, help="movie script YAML")
    args = parser.parse_args()

    ctx = StudioContext()
    try:
        if not args.script.exists():
            parser.error(f"script not found: {args.script}")
        if not ctx.comfy.is_alive():
            parser.error(f"ComfyUI is not reachable at {ctx.config.comfyui.url}")
        results = ctx.movie_pipeline.run(args.script)
        total = sum(len(r.images) for r in results)
        print(f"rendered {total} image(s) across {len(results)} shot(s)")
        return 0
    finally:
        ctx.close()


if __name__ == "__main__":
    raise SystemExit(main())
