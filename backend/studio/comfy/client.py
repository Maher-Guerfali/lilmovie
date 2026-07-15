"""HTTP client for the ComfyUI server API.

Flow: upload reference images → POST /prompt → poll /history/<id> →
download resulting images via /view. Retries transient network errors.
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from studio.comfy.workflow import Workflow
from studio.logging_setup import get_logger

log = get_logger(__name__)


class ComfyUIError(RuntimeError):
    pass


class ComfyUIClient:
    def __init__(self, base_url: str, timeout_seconds: int = 600, poll_interval: float = 2.0) -> None:
        self._base = base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._poll = poll_interval
        self._client_id = uuid.uuid4().hex
        self._http = httpx.Client(base_url=self._base, timeout=60.0)

    # ------------------------------------------------------------- health

    def is_alive(self) -> bool:
        try:
            return self._http.get("/system_stats").status_code == 200
        except httpx.HTTPError:
            return False

    # ------------------------------------------------------------- upload

    @retry(
        retry=retry_if_exception_type(httpx.TransportError),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=2),
        reraise=True,
    )
    def upload_image(self, path: Path, subfolder: str = "") -> str:
        """Upload an image into ComfyUI's input directory; returns the name
        to use in a LoadImage node."""
        with path.open("rb") as fh:
            response = self._http.post(
                "/upload/image",
                files={"image": (path.name, fh, "image/png")},
                data={"subfolder": subfolder, "overwrite": "true"},
            )
        response.raise_for_status()
        payload = response.json()
        name = payload["name"]
        return f"{payload['subfolder']}/{name}" if payload.get("subfolder") else name

    # -------------------------------------------------------------- queue

    @retry(
        retry=retry_if_exception_type(httpx.TransportError),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=2),
        reraise=True,
    )
    def queue(self, workflow: Workflow) -> str:
        response = self._http.post(
            "/prompt", json={"prompt": workflow.graph, "client_id": self._client_id}
        )
        if response.status_code != 200:
            raise ComfyUIError(
                f"queueing '{workflow.name}' failed ({response.status_code}): {response.text[:2000]}"
            )
        prompt_id = response.json()["prompt_id"]
        log.info("queued workflow '%s' as prompt %s", workflow.name, prompt_id)
        return str(prompt_id)

    def wait(self, prompt_id: str) -> dict[str, Any]:
        """Block until the prompt finishes; return its history entry."""
        deadline = time.monotonic() + self._timeout
        while time.monotonic() < deadline:
            entry = self._history(prompt_id)
            if entry is not None:
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    messages = status.get("messages", [])
                    raise ComfyUIError(f"prompt {prompt_id} failed: {messages}")
                if entry.get("outputs"):
                    return entry
            time.sleep(self._poll)
        raise ComfyUIError(f"prompt {prompt_id} timed out after {self._timeout}s")

    def _history(self, prompt_id: str) -> dict[str, Any] | None:
        response = self._http.get(f"/history/{prompt_id}")
        response.raise_for_status()
        data = response.json()
        return data.get(prompt_id)

    # ------------------------------------------------------------ results

    def download_outputs(self, history_entry: dict[str, Any], target_dir: Path,
                         stem: str = "img") -> list[Path]:
        """Download every SaveImage output of a finished prompt into *target_dir*."""
        target_dir.mkdir(parents=True, exist_ok=True)
        saved: list[Path] = []
        index = 0
        for node_output in history_entry.get("outputs", {}).values():
            for image in node_output.get("images", []):
                if image.get("type") != "output":
                    continue
                response = self._http.get(
                    "/view",
                    params={
                        "filename": image["filename"],
                        "subfolder": image.get("subfolder", ""),
                        "type": "output",
                    },
                )
                response.raise_for_status()
                index += 1
                out = target_dir / f"{stem}_{index:03d}.png"
                out.write_bytes(response.content)
                saved.append(out)
        log.info("downloaded %d image(s) to %s", len(saved), target_dir)
        return saved

    def run(self, workflow: Workflow, target_dir: Path, stem: str = "img") -> list[Path]:
        """queue + wait + download in one call."""
        prompt_id = self.queue(workflow)
        entry = self.wait(prompt_id)
        return self.download_outputs(entry, target_dir, stem=stem)

    def close(self) -> None:
        self._http.close()
