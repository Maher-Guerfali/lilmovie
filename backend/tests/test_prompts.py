from pathlib import Path

from studio.models.character import Character
from studio.prompts import PromptGenerator

ROOT = Path(__file__).resolve().parents[2]


def _generator() -> PromptGenerator:
    return PromptGenerator(ROOT / "configs" / "prompt_templates.yaml")


def _character(**overrides) -> Character:
    data = dict(
        id="test_char", name="Test", age=10, gender="boy",
        hair="black spiky hair", clothing_default="blue shirt and red shorts",
        style="anime style",
    )
    data.update(overrides)
    return Character.model_validate(data)


def test_identity_block_identical_across_batch() -> None:
    character = _character()
    prompts = _generator().generate_batch(character, 10, seed=42)
    identity = character.identity_block()
    assert len(prompts) == 10
    for prompt in prompts:
        assert identity in prompt.text            # identity never varies
        assert prompt.negative                    # negative always present


def test_batch_variation_combinations_unique() -> None:
    prompts = _generator().generate_batch(_character(), 10, seed=1)
    combos = {(p.pose, p.expression, p.camera) for p in prompts}
    assert len(combos) == 10


def test_seeded_generation_reproducible() -> None:
    generator = _generator()
    a = generator.generate_batch(_character(), 5, seed=7)
    b = generator.generate_batch(_character(), 5, seed=7)
    assert [p.text for p in a] == [p.text for p in b]
    assert [p.seed for p in a] == [p.seed for p in b]


def test_clothing_locked_unless_variation_allowed() -> None:
    generator = _generator()
    locked = _character(allow_outfit_variation=False)
    for prompt in generator.generate_batch(locked, 10, seed=3):
        assert prompt.clothing == locked.clothing_default

    varied = _character(allow_outfit_variation=True)
    clothings = {p.clothing for p in generator.generate_batch(varied, 20, seed=3)}
    assert all(varied.clothing_default in c for c in clothings)


def test_scene_prompt_uses_environment() -> None:
    prompt = _generator().scene_prompt(_character(), "rainy alley at night", seed=5)
    assert "rainy alley at night" in prompt.text
    assert "cinematic" in prompt.text
