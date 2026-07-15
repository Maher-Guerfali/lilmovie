"""ComfyUI API-format workflow loading and patching.

Workflows in ``workflows/`` are API-format graphs (node id → class_type +
inputs). Nodes that the pipeline needs to touch carry a stable marker in
``_meta.title`` (e.g. ``PROMPT``, ``SEED``, ``REF_IMAGE_1``); patching by
title keeps the Python code independent of node ids and graph layout.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any


class WorkflowError(RuntimeError):
    pass


class Workflow:
    def __init__(self, graph: dict[str, Any], name: str = "workflow") -> None:
        self._graph = graph
        self.name = name

    @classmethod
    def load(cls, path: Path) -> "Workflow":
        if not path.exists():
            raise WorkflowError(f"workflow not found: {path}")
        return cls(json.loads(path.read_text()), name=path.stem)

    def copy(self) -> "Workflow":
        return Workflow(copy.deepcopy(self._graph), name=self.name)

    @property
    def graph(self) -> dict[str, Any]:
        return self._graph

    # ----------------------------------------------------------- patching

    def find(self, title: str) -> str:
        """Return the node id whose ``_meta.title`` equals *title*."""
        for node_id, node in self._graph.items():
            if node.get("_meta", {}).get("title") == title:
                return node_id
        raise WorkflowError(f"no node titled '{title}' in workflow '{self.name}'")

    def has(self, title: str) -> bool:
        return any(n.get("_meta", {}).get("title") == title for n in self._graph.values())

    def set_input(self, title: str, key: str, value: Any) -> "Workflow":
        node = self._graph[self.find(title)]
        if key not in node["inputs"]:
            raise WorkflowError(
                f"node '{title}' ({node['class_type']}) has no input '{key}' "
                f"(has: {sorted(node['inputs'])})"
            )
        node["inputs"][key] = value
        return self

    def set_if_present(self, title: str, key: str, value: Any) -> "Workflow":
        if self.has(title):
            self.set_input(title, key, value)
        return self
