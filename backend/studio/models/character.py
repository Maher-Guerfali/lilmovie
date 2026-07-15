"""Character schema — the single source of truth for every pipeline stage.

One YAML per character in ``characters/<id>.yaml``. See characters/_schema.md.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class Voice(BaseModel):
    description: str = ""
    reference_audio: str | None = None


class Character(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    name: str
    trigger_token: str = ""
    age: int | str
    gender: str
    height: str = ""
    body_type: str = ""
    skin_color: str = ""
    eye_color: str = ""
    hair: str
    clothing_default: str
    allow_outfit_variation: bool = False
    style: str
    movie: str = ""
    relationships: dict[str, str] = Field(default_factory=dict)
    props: list[str] = Field(default_factory=list)
    voice: Voice = Field(default_factory=Voice)
    identity_extra: str = ""

    @field_validator("name", "hair", "clothing_default", "style")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be blank")
        return v.strip()

    @model_validator(mode="after")
    def _default_trigger(self) -> "Character":
        if not self.trigger_token:
            self.trigger_token = re.sub(r"[^a-z0-9]", "", self.id)
        return self

    def identity_block(self) -> str:
        """The invariant identity description injected into every prompt.

        This string must be byte-identical across an entire dataset — only
        pose / expression / camera / lighting / clothing / environment vary.
        """
        parts = [f"{self.trigger_token}, {self.name}", f"a {self.age} year old {self.gender}"]
        if self.body_type:
            parts.append(f"{self.body_type} build")
        if self.skin_color:
            parts.append(f"{self.skin_color} skin")
        if self.eye_color:
            parts.append(f"{self.eye_color} eyes")
        parts.append(self.hair)
        if self.identity_extra:
            parts.append(self.identity_extra.strip())
        return ", ".join(parts)

    # ------------------------------------------------------------------ IO

    @classmethod
    def load(cls, path: Path) -> "Character":
        data = yaml.safe_load(path.read_text())
        character = cls.model_validate(data)
        if character.id != path.stem:
            raise ValueError(
                f"character id '{character.id}' does not match filename '{path.stem}'"
            )
        return character

    def save(self, characters_dir: Path) -> Path:
        characters_dir.mkdir(parents=True, exist_ok=True)
        path = characters_dir / f"{self.id}.yaml"
        path.write_text(yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False))
        return path


def load_character(characters_dir: Path, character_id: str) -> Character:
    path = characters_dir / f"{character_id}.yaml"
    if not path.exists():
        available = sorted(p.stem for p in characters_dir.glob("*.yaml") if not p.stem.startswith("_"))
        raise FileNotFoundError(
            f"no character '{character_id}' in {characters_dir} (available: {available})"
        )
    return Character.load(path)


def list_characters(characters_dir: Path) -> list[Character]:
    return [
        Character.load(p)
        for p in sorted(characters_dir.glob("*.yaml"))
        if not p.stem.startswith("_")
    ]
