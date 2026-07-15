# AI Movie Studio

A production pipeline for generating **identity-consistent movie characters** with
FLUX.1-dev, PuLID, IPAdapter, ComfyUI, InsightFace, Florence-2 and per-character
LoRA training — built to scale from one character to a full cast.

```
Reference images ──► PuLID ──► FLUX IPAdapter ──► FLUX Dev ──► QC (InsightFace)
                                                                  │
                                              approved ◄──────────┤──► rejected/
                                                  │
                                        Florence-2 captions
                                                  │
                                          LoRA training (AI-Toolkit / Kohya)
                                                  │
                                          Scene & movie generation
```

## What it does

1. **Create a character** from a single YAML file (`characters/<id>.yaml`).
2. **Upload 3–5 reference images** into `assets/references/<id>/`.
3. **Generate batches of 10** identity-consistent images via the Character Bible
   workflow (PuLID + IPAdapter + FLUX).
4. **Review**: automatic QC rejects off-identity images (InsightFace cosine
   similarity), then you approve/reject the survivors.
5. **Repeat until ~200 approved images** exist — the dataset generator loops
   batch → pause → approve → next batch.
6. **Auto-caption** every approved image with Florence-2 (caption `.txt` beside
   each image, trigger token prepended).
7. **Auto-train a LoRA** per character (AI-Toolkit or Kohya backend) →
   `loras/<id>.safetensors`.
8. **Generate movie scenes** with the trained LoRA + environment presets.

Everything is driven by configuration — no prompt is ever written by hand. The
prompt generator varies only *pose, expression, camera, lighting, clothing,
environment*; the identity block always comes verbatim from the character YAML.

## Repository layout

```
AI-Movie-Studio/
├── README.md
├── requirements.txt
├── docker-compose.yml
├── .env.example
├── configs/               # config.yaml, prompt templates, training presets
├── characters/            # one YAML per character (the character database)
├── workflows/             # ComfyUI API-format workflow graphs
├── scripts/               # thin CLI entrypoints for each pipeline stage
├── backend/
│   ├── studio/            # the Python package (config, services, pipelines, API)
│   └── tests/
├── frontend/              # React dashboard (optional)
├── models/                # ComfyUI model weights (not in git) — see models/README.md
├── assets/references/     # 3–5 reference images per character
├── datasets/              # generated batches, approved/, rejected/, captions
├── loras/                 # trained LoRAs, one per character
├── output/                # scene & movie renders
├── logs/
└── docs/                  # INSTALL.md, ARCHITECTURE.md, API.md
```

## Quick start

```bash
# 1. Install
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# 2. Start ComfyUI (local install or docker compose up comfyui)
#    and place model weights as described in models/README.md

# 3. Launch the character manager (interactive menu)
python -m studio.cli

# …or drive each stage directly:
python scripts/generate_dataset.py --character watermelon_boy --target 200
python scripts/quality_filter.py   --character watermelon_boy
python scripts/caption_dataset.py  --character watermelon_boy
python scripts/train_lora.py       --character watermelon_boy
python scripts/scene_generator.py  --character watermelon_boy --environment rooftop_night
python scripts/movie_pipeline.py   --script configs/example_movie.yaml

# 4. (optional) API + dashboard
uvicorn studio.api.main:app --reload          # http://localhost:8000/docs
cd frontend && npm install && npm run dev     # http://localhost:5173
```

Full instructions: [docs/INSTALL.md](docs/INSTALL.md) (local **and RunPod**).

## The character database

Each character is one YAML file — the single source of truth used by prompt
generation, QC, captioning, training and scene generation:

```yaml
id: watermelon_boy
name: Watermelon Boy
age: 9
gender: boy
# … appearance, clothing_default, style, movie, relationships, props, voice
```

See [`characters/watermelon_boy.yaml`](characters/watermelon_boy.yaml) for the
full schema and [`characters/_schema.md`](characters/_schema.md) for field docs.

## Documentation

| Doc | Contents |
| --- | --- |
| [docs/INSTALL.md](docs/INSTALL.md) | Installation — local GPU box and RunPod |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Architecture & data-flow diagrams |
| [docs/API.md](docs/API.md) | REST API reference |
| [models/README.md](models/README.md) | Required model weights & where they go |

## Requirements

- Python 3.11, NVIDIA GPU with ≥ 24 GB VRAM (FLUX.1-dev + PuLID), CUDA 12.x
- ComfyUI with custom nodes: `ComfyUI-PuLID-Flux-Enhanced`, `ComfyUI-IPAdapter-Flux`
- AI-Toolkit (default) or Kohya sd-scripts for LoRA training

## License

Internal studio tooling. Model weights (FLUX.1-dev etc.) are governed by their
own licenses — review them before commercial use.
