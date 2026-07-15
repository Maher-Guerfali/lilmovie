# Character YAML schema

One YAML file per character in `characters/<id>.yaml`. This file is the single
source of truth: prompt generation, quality control, captioning, LoRA training
and scene generation all read it. Validated by `studio.models.character.Character`.

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `id` | str | ✔ | Slug, must match the filename. Used for folders, DB keys, LoRA name. |
| `name` | str | ✔ | Display name. |
| `trigger_token` | str | – | LoRA trigger word. Defaults to `id` with underscores stripped. |
| `age` | int \| str | ✔ | e.g. `9` or `"early thirties"`. |
| `gender` | str | ✔ | Free text (`boy`, `woman`, …). |
| `height` | str | – | e.g. `"130 cm"` or `"tall"`. |
| `body_type` | str | – | e.g. `"round"`, `"athletic"`. |
| `skin_color` | str | – | |
| `eye_color` | str | – | |
| `hair` | str | ✔ | Full description: color, cut, texture. |
| `clothing_default` | str | ✔ | Canonical outfit; identity anchor for QC. |
| `allow_outfit_variation` | bool | – | If false (default), clothing is never varied. |
| `style` | str | ✔ | Art direction, e.g. `"3D Pixar-style animation"`. |
| `movie` | str | – | Production this character belongs to. |
| `relationships` | map[str,str] | – | `other_character_id: relation`. |
| `props` | list[str] | – | Signature props to include in prompts. |
| `voice` | map | – | `description`, `reference_audio` (for future TTS stage). |
| `identity_extra` | str | – | Extra identity phrases appended to the identity block. |

The **identity block** rendered into every prompt is:

```
{name}, a {age} year old {gender}, {body_type} build, {skin_color} skin,
{eye_color} eyes, {hair}, {identity_extra}
```

Only *pose, expression, camera, lighting, clothing (if allowed), environment*
are varied around it — never the identity block itself.
