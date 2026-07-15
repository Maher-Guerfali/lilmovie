#!/usr/bin/env python3
"""Generate an identity-consistent dataset for one character.

    python scripts/generate_dataset.py --character watermelon_boy --target 200
    python scripts/generate_dataset.py --character soldier --batches 1 --yes

Loops: generate batch of N → automatic QC → pause for approval → repeat.
--yes skips the interactive pause and trusts QC (approve-all).
"""

import _bootstrap  # noqa: F401

import argparse

from studio.container import StudioContext
from studio.models.character import load_character
from studio.pipeline.dataset import approve_all


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--character", required=True, help="character id (characters/<id>.yaml)")
    parser.add_argument("--target", type=int, default=None,
                        help="approved images to reach (default: config target_dataset_size)")
    parser.add_argument("--batches", type=int, default=None,
                        help="generate exactly N batches instead of looping to target")
    parser.add_argument("--yes", action="store_true",
                        help="non-interactive: approve every QC survivor")
    args = parser.parse_args()

    ctx = StudioContext()
    try:
        character = load_character(ctx.config.paths.characters, args.character)
        if not ctx.comfy.is_alive():
            parser.error(f"ComfyUI is not reachable at {ctx.config.comfyui.url}")

        if args.batches:
            for _ in range(args.batches):
                batch = ctx.dataset_pipeline.generate_batch(character)
                ctx.dataset_pipeline.apply_approval(character, batch, approve_all(batch))
        else:
            if args.yes:
                ctx.dataset_pipeline.run(character, target=args.target, approval=approve_all)
            else:
                from studio.cli import _review_batch
                ctx.dataset_pipeline.run(character, target=args.target, approval=_review_batch)

        print(f"approved images: {ctx.dataset_pipeline.approved_count(character)}")
        return 0
    finally:
        ctx.close()


if __name__ == "__main__":
    raise SystemExit(main())
