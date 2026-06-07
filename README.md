# Early GAN Aesthetic LoRA Pipeline

This repository contains the cleaned code used for the project **Can LoRA Revive Early GAN Aesthetics in Modern Diffusion Models?** It includes the LoRA training, generation, and automatic evaluation pipeline only.

It does **not** include datasets, FLUX.1-dev weights, trained LoRA checkpoints, generated images, survey frontend/backend code, or cloud deployment files.

## Overview

The project trains two FLUX.1-dev LoRA adapters using generated images from the ForenSynths benchmark:

- **ProGAN LoRA**: trained on ProGAN images with the caption prefix `early GAN ProGAN style`
- **BigGAN LoRA**: trained on BigGAN images with the caption prefix `early GAN BigGAN style`

The generated outputs are then compared against real ProGAN/BigGAN references using pretrained synthetic-image detectors and controlled generation prompts.

## Repository Layout

```text
configs/              Experiment configs and prompt files
requirements/         Python package requirements
scripts/              Helper scripts for evaluation and staging
src/early_gan_lora/   Main Python package
```

Ignored local paths include `data/`, `artifacts/`, `cache/`, `outputs/`, `externals/`, and downloaded model/checkpoint files.

## External Requirements

You need to provide the following assets locally:

- ForenSynths ProGAN and BigGAN images
- Hugging Face access to `black-forest-labs/FLUX.1-dev`
- `kohya-ss/sd-scripts` for FLUX LoRA training
- Optional detector dependencies for SIDBench or GANFingerprints evaluation

Expected data layout:

```text
data/raw/progan/
data/raw/biggan/
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements/base.txt
pip install -e . --no-deps

# Required after accepting the FLUX.1-dev license on Hugging Face.
huggingface-cli login
```

Set paths as needed:

```bash
export PROJECT_DATA_DIR=/path/to/data
export PROJECT_OUTPUT_DIR=/path/to/artifacts/outputs
export SD_SCRIPTS_DIR=/path/to/sd-scripts
export FLUX_MODEL_ID=black-forest-labs/FLUX.1-dev
```

## Dry Run

These commands validate the config and render the training/generation commands without launching expensive jobs.

```bash
python -m early_gan_lora.cli validate --config configs/default.yaml
python -m early_gan_lora.cli render-train-command --config configs/default.yaml --target progan
python -m early_gan_lora.cli render-generate-command --config configs/eval_generation_200.yaml --condition flux_base
```

## LoRA Training Workflow

Prepare the dataset manifest and captions:

```bash
python -m early_gan_lora.cli prepare-data --config configs/default.yaml
python -m early_gan_lora.cli make-captions --config configs/default.yaml
```

Train each adapter with `kohya-ss/sd-scripts`:

```bash
python -m early_gan_lora.cli train-lora --config configs/default.yaml --target progan --execute
python -m early_gan_lora.cli train-lora --config configs/train_biggan.yaml --target biggan --execute
```

The training command uses FLUX LoRA settings from the config, including 1024 resolution, rank 16, alpha 16, 2000 steps, bf16 precision, latent caching, text encoder output caching, and UNet-only training.

## Generation Workflow

Generate FLUX base and LoRA-adapted outputs using the same neutral prompt set:

```bash
python -m early_gan_lora.cli generate --config configs/eval_generation_200.yaml --condition flux_base --execute
python -m early_gan_lora.cli generate --config configs/eval_generation_200.yaml --condition flux_progan_lora --execute
python -m early_gan_lora.cli generate --config configs/eval_generation_200.yaml --condition flux_biggan_lora --execute
```

Each generated condition writes images and a `generation_manifest.csv` under the configured output directory.

## Automatic Evaluation

SIDBench-based detector scoring scripts are provided in `scripts/`:

```bash
python scripts/run_sidbench_forensynth_sanity.py
python scripts/run_sidbench_flux_scores.py
```

The ProGAN-only GANFingerprints probe can be staged with:

```bash
python scripts/run_progan_fingerprint_probe.py --count 200
python scripts/run_progan_fingerprint_probe.py --count 200 --execute
```

GANFingerprints uses an older TensorFlow stack, so it is best run in a separate environment.

## Notes

- This repository is code-only by design.
- Raw data, generated images, LoRA weights, model checkpoints, detector weights, caches, and logs should remain outside git.
- FLUX.1-dev is gated and covered by the FLUX.1 dev non-commercial license.
