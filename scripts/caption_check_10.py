from __future__ import annotations

import csv
import shutil
from pathlib import Path

import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor


def main() -> None:
    manifest = Path("artifacts/outputs/manifests/dataset_manifest.csv")
    output_dir = Path("artifacts/outputs/caption_check")
    output_dir.mkdir(parents=True, exist_ok=True)

    with manifest.open(newline="", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))

    rows = []
    for source in ["progan", "biggan"]:
        rows.extend([row for row in all_rows if row["source"] == source and row["split"] == "train"][:5])

    source_captions = {
        "progan": "proganstyle early GAN generated image, waxy texture, blurred object boundaries, uncanny synthetic artifacts",
        "biggan": "bigganstyle early GAN generated image, ImageNet object synthesis, saturated texture artifacts, uncanny synthetic details",
    }

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base",
        torch_dtype=dtype,
    ).to(device)
    model.eval()

    lines = []
    with torch.inference_mode():
        for index, row in enumerate(rows):
            source = row["source"]
            source_path = Path(row["image_path"])
            image = Image.open(source_path).convert("RGB")
            inputs = processor(images=image, return_tensors="pt").to(device, dtype=dtype)
            output = model.generate(**inputs, max_new_tokens=24)
            content_caption = processor.decode(output[0], skip_special_tokens=True).strip()
            caption = f"{source_captions[source]}, {content_caption}"

            image_name = f"{index:02d}_{source}{source_path.suffix.lower()}"
            caption_name = f"{index:02d}_{source}.txt"
            shutil.copy2(source_path, output_dir / image_name)
            (output_dir / caption_name).write_text(caption + "\n", encoding="utf-8")
            lines.append(f"{image_name}\t{caption}")

    (output_dir / "caption_examples.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
