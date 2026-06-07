from __future__ import annotations

import csv
import itertools
from pathlib import Path


def load_prompts(config: dict) -> list[str]:
    prompts_file = Path(config["generation"]["prompts_file"])
    prompts = [line.strip() for line in prompts_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    requested = int(config["generation"]["num_prompts"])
    if config["generation"].get("repeat_prompts", False) and prompts:
        return list(itertools.islice(itertools.cycle(prompts), requested))
    if len(prompts) < requested:
        raise ValueError(f"Need {requested} prompts, found {len(prompts)} in {prompts_file}")
    return prompts[:requested]


def render_generate_command(config_path: str, condition: str) -> list[str]:
    return [
        "python",
        "-m",
        "early_gan_lora.cli",
        "generate",
        "--config",
        config_path,
        "--condition",
        condition,
        "--execute",
    ]


def generate_images(config: dict, condition: str) -> Path:
    import torch
    from diffusers import FluxPipeline

    generation = config["generation"]
    condition_config = generation["conditions"][condition]
    prompt_prefix = condition_config.get("prompt_prefix", "").strip()
    prompts = [
        f"{prompt_prefix}, {prompt}" if prompt_prefix else prompt
        for prompt in load_prompts(config)
    ]
    output_dir = Path(config["project"]["output_dir"]) / "generated" / condition
    output_dir.mkdir(parents=True, exist_ok=True)
    image_format = generation.get("image_format", "png").lower()
    if image_format in {"jpg", "jpeg"}:
        image_suffix = "jpg"
        pil_format = "JPEG"
    elif image_format == "png":
        image_suffix = "png"
        pil_format = "PNG"
    else:
        raise ValueError(f"Unsupported generation.image_format: {image_format}")
    jpeg_quality = int(generation.get("jpeg_quality", 90))

    pipe = FluxPipeline.from_pretrained(config["models"]["flux_model_id"], torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()

    lora_target = condition_config.get("lora_target")
    if lora_target:
        from .kohya import target_lora_path

        adapter_name = "early_gan_lora"
        pipe.load_lora_weights(str(target_lora_path(config, lora_target)), adapter_name=adapter_name)
        pipe.set_adapters([adapter_name], adapter_weights=[float(generation["lora_scale"])])

    rows = []
    base_seed = int(generation["seed"])
    for prompt_id, prompt in enumerate(prompts):
        generator = torch.Generator(device="cpu").manual_seed(base_seed + prompt_id)
        image = pipe(
            prompt,
            height=int(generation["height"]),
            width=int(generation["width"]),
            guidance_scale=float(generation["guidance_scale"]),
            num_inference_steps=int(generation["num_inference_steps"]),
            generator=generator,
            max_sequence_length=512,
        ).images[0]
        image_path = output_dir / f"{condition}_{prompt_id:04d}.{image_suffix}"
        if pil_format == "JPEG":
            image = image.convert("RGB")
            image.save(image_path, pil_format, quality=jpeg_quality, optimize=True)
        else:
            image.save(image_path, pil_format)
        rows.append(
            {
                "condition": condition,
                "prompt_id": prompt_id,
                "seed": base_seed + prompt_id,
                "prompt": prompt,
                "image_path": str(image_path.resolve()),
            }
        )

    manifest_path = output_dir / "generation_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["condition", "prompt_id", "seed", "prompt", "image_path"])
        writer.writeheader()
        writer.writerows(rows)
    return manifest_path
