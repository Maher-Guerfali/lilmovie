#!/usr/bin/env python3
"""Re-run automatic QC over a directory of images for one character.

    python scripts/quality_filter.py --character watermelon_boy
    python scripts/quality_filter.py --character soldier --dir datasets/soldier/batch_004

Scores every image against the character's reference identity (InsightFace)
and moves failures to datasets/<id>/rejected/.
"""

import _bootstrap  # noqa: F401

import argparse
from pathlib import Path

from studio.container import StudioContext
from studio.models.character import load_character
from studio.models.generation import GeneratedImage

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--character", required=True)
    parser.add_argument("--dir", type=Path, default=None,
                        help="directory to filter (default: every batch_* dir of the character)")
    args = parser.parse_args()

    ctx = StudioContext()
    try:
        character = load_character(ctx.config.paths.characters, args.character)
        ctx.quality.prepare(ctx.config.paths.references / character.id)

        directories = (
            [args.dir] if args.dir
            else sorted(ctx.dataset_pipeline.character_dir(character).glob("batch_*"))
        )
        total = kept = 0
        for directory in directories:
            images = [
                GeneratedImage(path=p) for p in sorted(directory.iterdir())
                if p.suffix.lower() in _IMAGE_SUFFIXES
            ]
            survivors = ctx.quality.filter_batch(
                images, ctx.dataset_pipeline.rejected_dir(character)
            )
            total += len(images)
            kept += len(survivors)
        print(f"QC done: {kept}/{total} image(s) kept")
        return 0
    finally:
        ctx.close()


if __name__ == "__main__":
    raise SystemExit(main())
