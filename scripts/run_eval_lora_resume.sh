#!/usr/bin/env bash
set -euo pipefail

cd /workspace/early_gan_lora
source .venv/bin/activate

export PROJECT_DATA_DIR=/workspace/early_gan_lora/data
export PROJECT_OUTPUT_DIR=/workspace/early_gan_lora/outputs
export SD_SCRIPTS_DIR=/workspace/sd-scripts
export GAN_FINGERPRINTS_DIR=/workspace/GANFingerprints
export FLUX_MODEL_ID=/workspace/hf_models/FLUX.1-dev

mkdir -p logs
log_path="logs/eval_generation_lora_resume.log"
echo "resuming LoRA evaluation generation at $(date)" | tee "$log_path"

for condition in flux_progan_lora flux_biggan_lora; do
  echo "generating $condition at $(date)" | tee -a "$log_path"
  python -m early_gan_lora.cli generate \
    --config configs/eval_generation.yaml \
    --condition "$condition" \
    --execute 2>&1 | tee -a "$log_path"
done

echo "finished LoRA evaluation generation at $(date)" | tee -a "$log_path"
