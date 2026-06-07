#!/usr/bin/env bash
set -euo pipefail

cd /workspace/early_gan_lora
source .venv/bin/activate

export PROJECT_DATA_DIR=/workspace/early_gan_lora/data
export PROJECT_OUTPUT_DIR=/workspace/early_gan_lora/outputs
export SD_SCRIPTS_DIR=/workspace/sd-scripts
export GAN_FINGERPRINTS_DIR=/workspace/GANFingerprints
export FLUX_MODEL_ID=/workspace/hf_models/FLUX.1-dev
export FLUX_CLIP_L=/workspace/hf_models/flux_text_encoders/clip_l.safetensors
export FLUX_T5XXL=/workspace/hf_models/flux_text_encoders/t5xxl_fp16.safetensors
export FLUX_AE=/workspace/hf_models/FLUX.1-dev/ae.safetensors

mkdir -p logs configs
log_path="logs/train_biggan_after_progan.log"
echo "waiting for ProGAN LoRA at $(date)" | tee "$log_path"

while [ ! -f outputs/lora/progan/flux_progan_lora.safetensors ]; do
  sleep 60
done

python3 - <<'PY'
from pathlib import Path

import yaml

cfg = yaml.safe_load(Path("configs/default.yaml").read_text())
cfg["lora"]["sample_prompts"] = "configs/sample_prompts_biggan.txt"
Path("configs/train_biggan.yaml").write_text(
    yaml.safe_dump(cfg, sort_keys=False),
    encoding="utf-8",
)
PY

echo "starting BigGAN LoRA at $(date)" | tee -a "$log_path"
python -m early_gan_lora.cli train-lora \
  --config configs/train_biggan.yaml \
  --target biggan \
  --execute 2>&1 | tee logs/train_biggan.log
