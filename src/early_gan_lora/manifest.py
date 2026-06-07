from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class ManifestRow:
    image_id: str
    source: str
    split: str
    image_path: str
    caption_path: str
    trigger_token: str


def scan_images(raw_dir: Path, extensions: Iterable[str]) -> list[Path]:
    exts = {ext.lower() for ext in extensions}
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw image directory does not exist: {raw_dir}")
    return sorted(path for path in raw_dir.rglob("*") if path.is_file() and path.suffix.lower() in exts)


def build_manifest(config: dict, output_path: Path) -> list[ManifestRow]:
    dataset = config["dataset"]
    counts = {
        "train": int(dataset["train_count"]),
        "val": int(dataset["val_count"]),
        "eval": int(dataset["eval_count"]),
    }
    required = sum(counts.values())
    rng = random.Random(int(dataset.get("seed", 42)))
    rows: list[ManifestRow] = []

    captions_root = Path(config["project"]["data_dir"]) / "captions"
    for source_name, source_config in dataset["sources"].items():
        raw_dir = Path(source_config["raw_dir"]).expanduser()
        images = scan_images(raw_dir, dataset["image_extensions"])
        if len(images) < required:
            raise ValueError(f"{source_name} needs at least {required} images, found {len(images)} in {raw_dir}")

        selected = images[:]
        rng.shuffle(selected)
        selected = selected[:required]

        offset = 0
        for split, count in counts.items():
            split_images = selected[offset : offset + count]
            offset += count
            for index, image_path in enumerate(split_images):
                image_id = f"{source_name}_{split}_{index:05d}"
                caption_path = captions_root / source_name / split / f"{image_id}.txt"
                rows.append(
                    ManifestRow(
                        image_id=image_id,
                        source=source_name,
                        split=split,
                        image_path=str(image_path.resolve()),
                        caption_path=str(caption_path.resolve()),
                        trigger_token=source_config["trigger_token"],
                    )
                )

    write_manifest(rows, output_path)
    return rows


def write_manifest(rows: list[ManifestRow], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ManifestRow.__dataclass_fields__.keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def read_manifest(path: Path) -> list[ManifestRow]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return [ManifestRow(**row) for row in csv.DictReader(f)]


def write_captions(config: dict, manifest_path: Path) -> int:
    rows = read_manifest(manifest_path)
    source_configs = config["dataset"]["sources"]
    mode = config["dataset"].get("caption_mode", "static")
    content_captions = _generate_content_captions(config, rows) if mode == "auto_blip" else {}
    written = 0
    for row in rows:
        caption = source_configs[row.source]["caption"]
        content_caption = content_captions.get(row.image_path)
        if content_caption:
            caption = f"{caption}, {content_caption}"
        caption_path = Path(row.caption_path)
        caption_path.parent.mkdir(parents=True, exist_ok=True)
        caption_path.write_text(caption + "\n", encoding="utf-8")
        written += 1
    return written


def _generate_content_captions(config: dict, rows: list[ManifestRow]) -> dict[str, str]:
    import torch
    from PIL import Image
    from transformers import BlipForConditionalGeneration, BlipProcessor

    model_id = config["dataset"].get("caption_model_id", "Salesforce/blip-image-captioning-base")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = BlipProcessor.from_pretrained(model_id)
    model = BlipForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype).to(device)
    model.eval()

    captions: dict[str, str] = {}
    with torch.inference_mode():
        for row in rows:
            image_path = row.image_path
            image = Image.open(image_path).convert("RGB")
            inputs = processor(images=image, return_tensors="pt").to(device, dtype=dtype)
            output = model.generate(**inputs, max_new_tokens=24)
            captions[image_path] = processor.decode(output[0], skip_special_tokens=True).strip()
    return captions
