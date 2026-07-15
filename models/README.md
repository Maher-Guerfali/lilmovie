# Model weights

Weights are **not** stored in git. Place them here so ComfyUI (mounted via
docker-compose, or symlink this folder into your ComfyUI install) finds them.

```
models/
├── unet/          flux1-dev.safetensors            (or fp8 variant)
├── clip/          clip_l.safetensors
│                  t5xxl_fp8_e4m3fn.safetensors     (or t5xxl_fp16)
├── vae/           ae.safetensors
├── pulid/         pulid_flux_v0.9.1.safetensors
├── ipadapter-flux/ ip-adapter-flux.bin
├── clip_vision/   sigclip_vision_patch14_384.safetensors
├── insightface/   models/antelopev2/               (auto-downloaded on first QC run)
└── loras/         → symlink to ../loras (so scene workflows see trained LoRAs)
```

## Downloads

| Model | Source |
| --- | --- |
| FLUX.1-dev (UNet, VAE `ae.safetensors`) | `black-forest-labs/FLUX.1-dev` on Hugging Face (accept license, needs `HF_TOKEN`) |
| clip_l / t5xxl | `comfyanonymous/flux_text_encoders` |
| PuLID FLUX | `guozinan/PuLID` (`pulid_flux_v0.9.1.safetensors`) |
| FLUX IPAdapter | `XLabs-AI/flux-ip-adapter` (or InstantX variant) |
| SigCLIP vision | `Comfy-Org/sigclip_vision_384` |
| antelopev2 (InsightFace) | auto-downloaded by `insightface` on first use |

## Required ComfyUI custom nodes

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/sipie800/ComfyUI-PuLID-Flux-Enhanced
git clone https://github.com/Shakker-Labs/ComfyUI-IPAdapter-Flux
# optional, only for workflows/lora_training.json:
git clone https://github.com/LarryJane491/Lora-Training-in-Comfy
```

Symlink the trained LoRAs so scene workflows can load them by name:

```bash
ln -s "$(pwd)/../loras" loras   # from inside models/, or point ComfyUI's
                                # extra_model_paths.yaml at the repo's loras/
```
