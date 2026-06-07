from __future__ import annotations

import shlex
from pathlib import Path


def target_output_dir(config: dict, target: str) -> Path:
    return Path(config["project"]["output_dir"]) / "lora" / target


def target_dataset_config_path(config: dict, target: str) -> Path:
    return Path(config["project"]["output_dir"]) / "configs" / f"{target}_dataset.toml"


def target_lora_path(config: dict, target: str) -> Path:
    return target_output_dir(config, target) / f"flux_{target}_lora.safetensors"


def write_kohya_dataset_config(config: dict, target: str, manifest_path: Path) -> Path:
    rows = []
    with manifest_path.open("r", encoding="utf-8") as f:
        import csv

        rows = [row for row in csv.DictReader(f) if row["source"] == target and row["split"] == "train"]
    if not rows:
        raise ValueError(f"No training rows found for target {target} in {manifest_path}")

    train_image_dir = Path(config["project"]["data_dir"]) / "kohya" / target / "train"
    train_image_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        image = Path(row["image_path"])
        caption = Path(row["caption_path"])
        image_link = train_image_dir / f"{row['image_id']}{image.suffix.lower()}"
        caption_link = train_image_dir / f"{row['image_id']}.txt"
        _link_or_skip(image, image_link)
        _link_or_skip(caption, caption_link)

    lora = config["lora"]
    dataset_config = target_dataset_config_path(config, target)
    dataset_config.parent.mkdir(parents=True, exist_ok=True)
    dataset_config.write_text(
        "\n".join(
            [
                "[general]",
                "enable_bucket = true",
                "caption_extension = '.txt'",
                "keep_tokens = 1",
                "",
                "[[datasets]]",
                f"resolution = {int(lora['resolution'])}",
                "min_bucket_reso = 512",
                "max_bucket_reso = 1536",
                "bucket_reso_steps = 64",
                f"batch_size = {int(lora['batch_size'])}",
                "",
                "[[datasets.subsets]]",
                f"image_dir = '{train_image_dir.as_posix()}'",
                "num_repeats = 1",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return dataset_config


def _link_or_skip(source: Path, destination: Path) -> None:
    if destination.exists():
        return
    try:
        destination.symlink_to(source.resolve())
    except OSError:
        import shutil

        shutil.copy2(source, destination)


def render_train_command(config: dict, target: str, dataset_config_path: Path | None = None) -> list[str]:
    lora = config["lora"]
    sd_scripts_dir = Path(config["external"]["sd_scripts_dir"])
    dataset_config = dataset_config_path or target_dataset_config_path(config, target)
    output_dir = target_output_dir(config, target)
    command = [
        "accelerate",
        "launch",
        str(sd_scripts_dir / "flux_train_network.py"),
        "--pretrained_model_name_or_path",
        config["models"]["flux_model_id"],
        "--dataset_config",
        str(dataset_config),
        "--output_dir",
        str(output_dir),
        "--output_name",
        f"flux_{target}_lora",
        "--save_model_as",
        "safetensors",
        "--mixed_precision",
        str(lora["mixed_precision"]),
        "--save_precision",
        str(lora["save_precision"]),
        "--network_module",
        "networks.lora_flux",
        "--network_dim",
        str(lora["rank"]),
        "--network_alpha",
        str(lora["alpha"]),
        "--learning_rate",
        str(lora["learning_rate"]),
        "--optimizer_type",
        str(lora["optimizer_type"]),
        "--max_train_steps",
        str(lora["max_train_steps"]),
        "--save_every_n_steps",
        str(lora["save_every_n_steps"]),
        "--sample_every_n_steps",
        str(lora["sample_every_n_steps"]),
        "--sample_prompts",
        str(lora["sample_prompts"]),
        "--max_data_loader_n_workers",
        str(lora["max_data_loader_n_workers"]),
        "--cache_latents_to_disk",
        "--cache_text_encoder_outputs",
        "--cache_text_encoder_outputs_to_disk",
        "--gradient_checkpointing",
        "--sdpa",
        "--persistent_data_loader_workers",
        "--timestep_sampling",
        "shift",
        "--model_prediction_type",
        "raw",
        "--guidance_scale",
        "1.0",
    ]
    for config_key, arg_name in [
        ("flux_clip_l", "--clip_l"),
        ("flux_t5xxl", "--t5xxl"),
        ("flux_ae", "--ae"),
    ]:
        value = config["models"].get(config_key)
        if value:
            command.extend([arg_name, str(value)])
    if not lora.get("train_text_encoder", False):
        command.append("--network_train_unet_only")
    return command


def shell_join(command: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)
