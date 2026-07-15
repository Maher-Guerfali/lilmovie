"""Florence-2 auto-captioning.

Writes a ``.txt`` caption beside every approved image (Kohya/AI-Toolkit
convention). The character's trigger token is prepended so the caption is
LoRA-training ready. Model loading is lazy and cached.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from studio.config import CaptioningConfig
from studio.logging_setup import get_logger

log = get_logger(__name__)

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


class Florence2Captioner:
    def __init__(self, config: CaptioningConfig) -> None:
        self._config = config
        self._model: Any = None
        self._processor: Any = None
        self._device: str = "cpu"

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self._device == "cuda" else torch.float32
        log.info("loading %s on %s…", self._config.model, self._device)
        self._model = AutoModelForCausalLM.from_pretrained(
            self._config.model, torch_dtype=dtype, trust_remote_code=True
        ).to(self._device)
        self._processor = AutoProcessor.from_pretrained(
            self._config.model, trust_remote_code=True
        )

    def caption_image(self, path: Path, trigger_token: str = "") -> str:
        self._load()
        import torch
        from PIL import Image

        task = self._config.task
        with Image.open(path) as im:
            image = im.convert("RGB")
            inputs = self._processor(text=task, images=image, return_tensors="pt")
            inputs = {
                k: v.to(self._device, dtype=self._model.dtype) if v.dtype.is_floating_point else v.to(self._device)
                for k, v in inputs.items()
            }
            with torch.inference_mode():
                generated = self._model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=self._config.max_new_tokens,
                    num_beams=3,
                )
            text = self._processor.batch_decode(generated, skip_special_tokens=False)[0]
            parsed = self._processor.post_process_generation(
                text, task=task, image_size=image.size
            )

        caption = str(parsed.get(task, "")).strip()
        if self._config.prepend_trigger and trigger_token:
            caption = f"{trigger_token}, {caption}"
        return caption

    def caption_directory(self, directory: Path, trigger_token: str = "",
                          overwrite: bool = False) -> dict[Path, str]:
        """Caption every image in *directory*; write ``<stem>.txt`` beside each."""
        captions: dict[Path, str] = {}
        images = sorted(
            p for p in directory.iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES
        )
        for index, path in enumerate(images, start=1):
            txt = path.with_suffix(".txt")
            if txt.exists() and not overwrite:
                captions[path] = txt.read_text().strip()
                continue
            caption = self.caption_image(path, trigger_token)
            txt.write_text(caption + "\n")
            captions[path] = caption
            log.info("[%d/%d] captioned %s", index, len(images), path.name)
        return captions
