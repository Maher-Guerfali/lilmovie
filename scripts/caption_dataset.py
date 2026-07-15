#!/usr/bin/env python3
"""Caption every approved image of a character with Florence-2.

    python scripts/caption_dataset.py --character watermelon_boy
    python scripts/caption_dataset.py --character soldier --overwrite

Writes <image>.txt beside each image, prefixed with the trigger token.
"""

import _bootstrap  # noqa: F401

import argparse
from pathlib import Path

from studio.container import StudioContext
from studio.models.character import load_character


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--character", required=True)
    parser.add_argument("--dir", type=Path, default=None,
                        help="directory to caption (default: datasets/<id>/approved)")
    parser.add_argument("--overwrite", action="store_true", help="re-caption existing .txt files")
    args = parser.parse_args()

    ctx = StudioContext()
    try:
        character = load_character(ctx.config.paths.characters, args.character)
        directory = args.dir or ctx.dataset_pipeline.approved_dir(character)
        if not directory.exists():
            parser.error(f"no such directory: {directory}")
        captions = ctx.captioner.caption_directory(
            directory, character.trigger_token, overwrite=args.overwrite
        )
        print(f"captioned {len(captions)} image(s) in {directory}")
        return 0
    finally:
        ctx.close()


if __name__ == "__main__":
    raise SystemExit(main())
