from pathlib import Path

import pytest

from studio.models.character import Character, list_characters

CHARACTERS_DIR = Path(__file__).resolve().parents[2] / "characters"


def test_example_characters_validate() -> None:
    characters = list_characters(CHARACTERS_DIR)
    assert {c.id for c in characters} >= {"watermelon_boy", "soldier", "mother"}


def test_identity_block_is_deterministic() -> None:
    character = Character.load(CHARACTERS_DIR / "watermelon_boy.yaml")
    assert character.identity_block() == character.identity_block()
    assert character.trigger_token in character.identity_block()
    assert character.hair in character.identity_block()


def test_default_trigger_token_derived_from_id() -> None:
    character = Character(
        id="test_char", name="Test", age=10, gender="boy",
        hair="black hair", clothing_default="blue shirt", style="anime",
    )
    assert character.trigger_token == "testchar"


def test_id_must_match_filename(tmp_path: Path) -> None:
    source = (CHARACTERS_DIR / "watermelon_boy.yaml").read_text()
    bad = tmp_path / "wrong_name.yaml"
    bad.write_text(source)
    with pytest.raises(ValueError, match="does not match filename"):
        Character.load(bad)
