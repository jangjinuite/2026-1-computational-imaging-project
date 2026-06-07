from __future__ import annotations

import csv
import shutil
from pathlib import Path

from .manifest import read_manifest


def export_reference_images(config: dict, manifest_path: Path, target: str) -> Path:
    rows = [row for row in read_manifest(manifest_path) if row.source == target and row.split == "eval"]
    if not rows:
        raise ValueError(f"No eval rows found for target {target} in {manifest_path}")

    condition = f"gan_reference_{target}"
    output_dir = Path(config["project"]["output_dir"]) / "generated" / condition
    output_dir.mkdir(parents=True, exist_ok=True)

    output_rows = []
    for prompt_id, row in enumerate(rows):
        source = Path(row.image_path)
        destination = output_dir / f"{condition}_{prompt_id:04d}{source.suffix.lower()}"
        shutil.copy2(source, destination)
        output_rows.append(
            {
                "condition": condition,
                "prompt_id": prompt_id,
                "seed": "",
                "prompt": "original GAN reference image",
                "image_path": str(destination.resolve()),
            }
        )

    manifest_out = output_dir / "generation_manifest.csv"
    with manifest_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["condition", "prompt_id", "seed", "prompt", "image_path"])
        writer.writeheader()
        writer.writerows(output_rows)
    return manifest_out
