# REST API reference

Base URL: `http://localhost:8000` — interactive docs at `/docs` (OpenAPI).
Long stages return **202 + job id**; poll `GET /jobs`.

## System

### `GET /health`
```json
{ "status": "ok", "comfyui_online": true, "version": "0.1.0" }
```

### `GET /jobs?limit=50`
Recent background jobs, newest first: `id, kind (dataset|caption|train), character_id, status (queued|running|done|failed), detail`.

## Characters

### `GET /characters`
Summaries with dataset progress:
```json
[{ "id": "watermelon_boy", "name": "Watermelon Boy", "movie": "The Great Fruit Adventure",
   "approved_images": 143, "target": 200, "has_lora": false }]
```

### `GET /characters/{id}`
Full character YAML as JSON (schema: `characters/_schema.md`).

### `POST /characters` → 201
Body: full character object (same schema). Writes `characters/<id>.yaml`.
409 if the id already exists.

## Dataset

### `GET /characters/{id}/dataset`
```json
{ "character_id": "watermelon_boy", "approved": 143, "pending": 7, "rejected": 31, "target": 200 }
```

### `POST /characters/{id}/dataset/batch` → 202
Generates ONE batch (10 images by default): prompts are template-generated,
PuLID + IPAdapter enforce identity, QC auto-rejects. Survivors wait as
`pending`. Response: `{ "job_id": 12, "status": "queued" }`.

### `GET /characters/{id}/images?verdict=pending`
Image records: `path, verdict, identity_score, caption, seed`.

### `GET /characters/{id}/images/file?path=…`
Streams the image file (path must be inside the character's dataset).

### `POST /characters/{id}/images/approve`
Body: `{ "paths": ["datasets/watermelon_boy/batch_004/….png"] }`.
Moves the images to `approved/`; returns updated dataset progress.

## Captioning & training

### `POST /characters/{id}/caption` → 202
Florence-2 captions every image in `approved/` (`.txt` beside each image,
trigger token prepended).

### `POST /characters/{id}/train` → 202
Trains the character LoRA from `approved/` with the configured backend
(AI-Toolkit default). Artifact: `loras/<id>.safetensors`.

### `GET /characters/{id}/loras`
Training history (path, steps, dataset size, timestamp).

## Scenes

### `POST /characters/{id}/scenes`
```json
{ "environment": "rooftop overlooking the city",
  "action": "gazing into the distance", "seed": 42, "batch_size": 4 }
```
Synchronous; returns `{ "images": ["output/scenes/watermelon_boy/….png"] }`.
409 if the character has no trained LoRA yet.

## Typical client flow

```
POST /characters                       create
… upload refs to assets/references/<id>/ …
loop:
  POST /characters/{id}/dataset/batch  → poll GET /jobs
  GET  /characters/{id}/images?verdict=pending
  POST /characters/{id}/images/approve
  GET  /characters/{id}/dataset        until approved ≥ 200
POST /characters/{id}/caption          → poll
POST /characters/{id}/train            → poll
POST /characters/{id}/scenes
```
