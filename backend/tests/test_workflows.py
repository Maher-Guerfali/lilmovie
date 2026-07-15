import json
from pathlib import Path

import pytest

from studio.comfy.workflow import Workflow, WorkflowError

WORKFLOWS = Path(__file__).resolve().parents[2] / "workflows"

GENERATION_WORKFLOWS = [
    "flux_base.json", "character_bible.json", "dataset_generator.json",
    "dataset_generator_ipadapter.json", "scene_generator.json", "movie_generator.json",
]


@pytest.mark.parametrize("name", GENERATION_WORKFLOWS + ["lora_training.json"])
def test_workflows_are_valid_json(name: str) -> None:
    graph = json.loads((WORKFLOWS / name).read_text())
    assert isinstance(graph, dict) and graph


@pytest.mark.parametrize("name", GENERATION_WORKFLOWS)
def test_generation_workflows_have_patch_points(name: str) -> None:
    workflow = Workflow.load(WORKFLOWS / name)
    for title in ("PROMPT", "NEGATIVE", "SAMPLER", "LATENT", "SAVE", "GUIDANCE"):
        assert workflow.has(title), f"{name} missing node titled {title}"


def test_character_bible_has_reference_and_identity_nodes() -> None:
    workflow = Workflow.load(WORKFLOWS / "character_bible.json")
    for title in ("REF_IMAGE_1", "REF_IMAGE_2", "REF_IMAGE_3", "REF_IMAGE_4",
                  "PULID_APPLY", "IPADAPTER_APPLY"):
        assert workflow.has(title)


def test_ipadapter_fallback_has_no_pulid_nodes() -> None:
    workflow = Workflow.load(WORKFLOWS / "dataset_generator_ipadapter.json")
    assert workflow.has("IPADAPTER_APPLY") and workflow.has("REF_IMAGE_1")
    for title in ("PULID_APPLY", "PULID_MODEL", "PULID_INSIGHTFACE", "PULID_EVACLIP"):
        assert not workflow.has(title)
    # the sampler must be driven by the IPAdapter-patched model
    sampler = workflow.graph[workflow.find("SAMPLER")]
    assert sampler["inputs"]["model"] == [workflow.find("IPADAPTER_APPLY"), 0]


def test_scene_workflows_have_lora_slot() -> None:
    for name in ("scene_generator.json", "movie_generator.json"):
        assert Workflow.load(WORKFLOWS / name).has("LORA")


def test_set_input_patches_copy_only() -> None:
    original = Workflow.load(WORKFLOWS / "flux_base.json")
    patched = original.copy().set_input("PROMPT", "text", "hello")
    assert patched.graph[patched.find("PROMPT")]["inputs"]["text"] == "hello"
    assert original.graph[original.find("PROMPT")]["inputs"]["text"] != "hello"


def test_set_input_unknown_key_raises() -> None:
    workflow = Workflow.load(WORKFLOWS / "flux_base.json").copy()
    with pytest.raises(WorkflowError):
        workflow.set_input("PROMPT", "nonexistent", 1)
