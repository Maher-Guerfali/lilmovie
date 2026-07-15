# Architecture

## System overview

```mermaid
flowchart LR
    subgraph clients [Clients]
        CLI["studio.cli\n(Character Manager)"]
        UI["React dashboard"]
        SCRIPTS["scripts/*.py"]
    end

    subgraph core [studio package]
        API["FastAPI\nstudio.api"]
        CTX["StudioContext\n(composition root)"]
        DSP["DatasetPipeline"]
        SCP["ScenePipeline"]
        MVP["MoviePipeline"]
        PG["PromptGenerator"]
        QC["QualityFilter\n(InsightFace)"]
        CAP["Florence2Captioner"]
        TRN["LoRATrainer\n(AI-Toolkit | Kohya)"]
        DB[("SQLite")]
    end

    subgraph external [External processes]
        COMFY["ComfyUI server\nFLUX + PuLID + IPAdapter"]
        TOOLKIT["ai-toolkit /\nkohya subprocess"]
    end

    UI --> API
    CLI --> CTX
    SCRIPTS --> CTX
    API --> CTX
    CTX --> DSP & SCP & MVP & PG & QC & CAP & TRN & DB
    DSP --> PG & QC & COMFY & DB
    SCP --> PG & COMFY
    MVP --> SCP
    TRN --> TOOLKIT
```

Design rules:

* **Composition root** (`studio/container.py`): the only place concrete
  objects are constructed; everything else receives dependencies via
  constructor injection, so backends are swappable and testable.
* **Configuration over code**: `configs/config.yaml` + `STUDIO_*` env vars,
  validated by Pydantic into `AppConfig`. No magic numbers in pipelines.
* **Character YAML is the contract**: every stage renders from
  `characters/<id>.yaml`; the identity block is byte-identical across a
  dataset — only pose/expression/camera/lighting/clothing/environment vary.
* **Workflows are data**: ComfyUI graphs live in `workflows/*.json` and are
  patched by `_meta.title` markers (`PROMPT`, `SEED`, `REF_IMAGE_1`, `LORA`, …),
  never by node id — artists can re-arrange graphs without breaking Python.

## Dataset generation loop

```mermaid
sequenceDiagram
    actor Human
    participant P as DatasetPipeline
    participant C as ComfyUI
    participant Q as QualityFilter

    loop until ~200 approved
        P->>C: upload 3-5 reference images
        loop 10 prompts (template-generated)
            P->>C: queue dataset_generator.json (PuLID + IPAdapter + FLUX)
            C-->>P: image → datasets/id/batch_NNN/
        end
        P->>Q: score vs reference identity centroid
        Q-->>P: pass → pending · fail → rejected/ (reason in filename)
        P->>Human: PAUSE — review batch
        Human-->>P: approve subset → approved/
    end
```

## Image state machine

```mermaid
stateDiagram-v2
    [*] --> generated: sampler output
    generated --> pending: QC pass (identity ≥ threshold, 1 face, res ok)
    generated --> rejected_identity: similarity below threshold
    generated --> rejected_no_face: no/low-confidence face
    generated --> rejected_multi_face: >1 face
    generated --> rejected_low_res: short side < min
    pending --> approved: human approves
    pending --> rejected_human: human rejects
    approved --> captioned: Florence-2 writes .txt
    captioned --> [*]: consumed by LoRA training
```

## Data layout

```
assets/references/<id>/    3-5 uploaded reference images (input)
datasets/<id>/batch_NNN/   raw batch output awaiting review
datasets/<id>/approved/    training set (image + .txt caption pairs)
datasets/<id>/rejected/    QC + human rejects, reason suffixed
loras/<id>.safetensors     one trained LoRA per character
output/scenes/<id>/        cinematic stills
output/movies/<title>/     shot_NNN/ folders from movie scripts
studio.sqlite3             characters, batches, images, loras, jobs
```

## Module map

| Module | Responsibility |
| --- | --- |
| `studio.config` | YAML + env → validated `AppConfig` |
| `studio.models.character` | character schema, identity block |
| `studio.models.generation` | value objects (`GeneratedPrompt`, verdicts, batches) |
| `studio.prompts.generator` | template-driven prompt composition (never manual) |
| `studio.comfy.workflow` | graph loading + title-based patching |
| `studio.comfy.client` | queue / wait / download against the ComfyUI API |
| `studio.quality` | InsightFace centroid + rule-based reject/keep |
| `studio.captioning` | Florence-2 captions beside each approved image |
| `studio.training` | trainer abstraction; AI-Toolkit & Kohya backends |
| `studio.pipeline.*` | dataset loop, scene renders, movie shot lists |
| `studio.db` | SQLite repositories (characters/batches/images/loras/jobs) |
| `studio.api` | REST facade over the same pipelines |
| `studio.cli` | interactive Character Manager |

## Scaling to dozens of characters

Nothing is character-specific in code: adding a character is one YAML file
plus a reference-image folder. Batches, datasets, LoRAs and scene outputs are
namespaced by character id. Long stages run as queued jobs (`jobs` table), so
several characters can proceed through different stages concurrently — the
single ComfyUI queue serializes GPU work; scale out by pointing additional
workers at more ComfyUI instances via `STUDIO_COMFYUI_URL`.
