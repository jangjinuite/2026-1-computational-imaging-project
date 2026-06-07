#!/usr/bin/env bash
set -euo pipefail

cd /workspace/early_gan_lora
source .venv/bin/activate

export PROJECT_DATA_DIR=/workspace/early_gan_lora/data
export PROJECT_OUTPUT_DIR=/workspace/early_gan_lora/outputs
export SD_SCRIPTS_DIR=/workspace/sd-scripts
export GAN_FINGERPRINTS_DIR=/workspace/GANFingerprints
export FLUX_MODEL_ID=/workspace/hf_models/FLUX.1-dev

mkdir -p logs configs
log_path="logs/eval_generation.log"
echo "starting evaluation generation at $(date)" | tee "$log_path"

wait_for_file() {
  local label="$1"
  local path="$2"
  while [ ! -f "$path" ]; do
    echo "waiting for ${label} at $(date)" | tee -a "$log_path"
    sleep 60
  done
}

wait_for_tmux_session_to_finish() {
  local session="$1"
  while tmux has-session -t "$session" 2>/dev/null; do
    echo "waiting for tmux session ${session} to finish at $(date)" | tee -a "$log_path"
    sleep 60
  done
}

wait_for_file "ProGAN LoRA" "outputs/lora/progan/flux_progan_lora.safetensors"
wait_for_file "BigGAN LoRA" "outputs/lora/biggan/flux_biggan_lora.safetensors"
wait_for_tmux_session_to_finish "train_progan"
wait_for_tmux_session_to_finish "train_biggan_after_progan"

python - <<'PY'
from pathlib import Path

import yaml

cfg_path = Path("configs/default.yaml")
cfg = yaml.safe_load(cfg_path.read_text())
cfg["generation"]["num_prompts"] = 256
cfg["generation"]["repeat_prompts"] = True
cfg["generation"]["image_format"] = "jpg"
cfg["generation"]["jpeg_quality"] = 90
cfg["generation"]["num_inference_steps"] = 20
Path("configs/eval_generation.yaml").write_text(
    yaml.safe_dump(cfg, sort_keys=False),
    encoding="utf-8",
)
PY

for condition in flux_base flux_progan_lora flux_biggan_lora; do
  echo "generating $condition at $(date)" | tee -a "$log_path"
  python -m early_gan_lora.cli generate \
    --config configs/eval_generation.yaml \
    --condition "$condition" \
    --execute 2>&1 | tee -a "$log_path"
done

echo "finished evaluation generation at $(date)" | tee -a "$log_path"
