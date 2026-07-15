# Installation guide

Two supported targets: a **local GPU workstation** and **RunPod**. Either way
you need an NVIDIA GPU with ≥ 24 GB VRAM for FLUX.1-dev + PuLID (16 GB works
with the fp8 UNet and reduced batch sizes).

---

## 1. Local installation

### 1.1 Python environment

```bash
git clone <this-repo> AI-Movie-Studio && cd AI-Movie-Studio
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e backend          # makes `python -m studio.cli` work anywhere
cp .env.example .env
```

### 1.2 ComfyUI

```bash
git clone https://github.com/comfyanonymous/ComfyUI /opt/ComfyUI
cd /opt/ComfyUI && pip install -r requirements.txt

# custom nodes
cd custom_nodes
git clone https://github.com/sipie800/ComfyUI-PuLID-Flux-Enhanced
git clone https://github.com/Shakker-Labs/ComfyUI-IPAdapter-Flux
pip install -r ComfyUI-PuLID-Flux-Enhanced/requirements.txt
pip install -r ComfyUI-IPAdapter-Flux/requirements.txt
```

Download model weights as listed in [models/README.md](../models/README.md),
then either symlink the studio `models/` tree into ComfyUI or add the studio
paths to ComfyUI's `extra_model_paths.yaml`.

Start the server:

```bash
python /opt/ComfyUI/main.py --listen 0.0.0.0 --port 8188
```

### 1.3 LoRA trainer

Default backend — **AI-Toolkit**:

```bash
git clone https://github.com/ostris/ai-toolkit /opt/ai-toolkit
cd /opt/ai-toolkit && git submodule update --init --recursive
pip install -r requirements.txt
huggingface-cli login    # FLUX.1-dev requires an accepted license
```

Alternative — **Kohya sd-scripts** (`flux` branch), then set
`STUDIO_TRAINER_BACKEND=kohya` and `STUDIO_TRAINER_PATH=/opt/sd-scripts`.

### 1.4 Sanity check

```bash
pytest backend/tests -q                  # config, prompts, workflows
python -m studio.cli                     # menu appears, ComfyUI reachable
uvicorn studio.api.main:app --reload     # http://localhost:8000/docs
cd frontend && npm install && npm run dev
```

### 1.5 Docker (alternative to 1.2–1.4)

```bash
docker compose up comfyui api            # + `frontend` for the dashboard
```

GPU containers require the NVIDIA Container Toolkit.

---

## 2. RunPod

Recommended pod: **RTX 4090 / A40 / L40S**, ≥ 60 GB volume, template
"RunPod PyTorch 2.x" or the official ComfyUI template.

```bash
# on the pod
cd /workspace
git clone <this-repo> AI-Movie-Studio && cd AI-Movie-Studio
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e backend
cp .env.example .env
```

ComfyUI: if the pod template ships one, point the studio at it —
`STUDIO_COMFYUI_URL=http://127.0.0.1:8188` — and install the two custom nodes
into its `custom_nodes/`. Otherwise follow §1.2 inside `/workspace`.

Put model weights on the **network volume** (`/workspace`) so they survive pod
restarts; symlink them into place:

```bash
ln -s /workspace/models /workspace/AI-Movie-Studio/models
```

Expose ports **8188** (ComfyUI), **8000** (API), **5173** (dashboard) via
RunPod's HTTP port mapping. Then run exactly as locally:

```bash
python scripts/generate_dataset.py --character watermelon_boy --target 200
python scripts/train_lora.py --character watermelon_boy
```

Tip: keep `datasets/`, `loras/` and `output/` on the network volume too — the
`.env` variable `STUDIO_DATA_ROOT=/workspace/studio-data` relocates the whole
data tree without touching the code.

---

## 3. First character walkthrough

```bash
# 1. create the character (or copy characters/watermelon_boy.yaml)
python -m studio.cli                      # → "Create Character"

# 2. add 3-5 reference images
cp ~/refs/*.png assets/references/watermelon_boy/

# 3. dataset loop: 10 per batch → QC → approve → repeat to 200
python scripts/generate_dataset.py --character watermelon_boy

# 4. caption + train
python scripts/caption_dataset.py --character watermelon_boy
python scripts/train_lora.py --character watermelon_boy

# 5. scenes
python scripts/scene_generator.py --character watermelon_boy \
    --environment "rooftop overlooking the city"
python scripts/movie_pipeline.py --script configs/example_movie.yaml
```
