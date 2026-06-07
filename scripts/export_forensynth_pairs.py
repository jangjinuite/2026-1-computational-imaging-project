import csv
import shutil
from pathlib import Path


ROOT = Path("artifacts/exports/forensynth_650_blip_pairs")
MANIFEST = Path("artifacts/outputs/manifests/dataset_manifest.csv")


def main() -> None:
    if ROOT.exists():
        shutil.rmtree(ROOT)

    counts = {"progan": 0, "biggan": 0}
    with MANIFEST.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            source = row["source"]
            if source not in counts:
                continue

            image = Path(row["image_path"])
            caption = Path(row["caption_path"])
            out_dir = ROOT / source / row["split"]
            image_dir = out_dir / "images"
            caption_dir = out_dir / "captions"
            image_dir.mkdir(parents=True, exist_ok=True)
            caption_dir.mkdir(parents=True, exist_ok=True)

            ext = image.suffix.lower() or ".png"
            shutil.copy2(image, image_dir / f"{row['image_id']}{ext}")
            shutil.copy2(caption, caption_dir / f"{row['image_id']}.txt")
            counts[source] += 1

    shutil.copy2(MANIFEST, ROOT / "dataset_manifest.csv")
    (ROOT / "README.txt").write_text(
        "ForenSynths ProGAN/BigGAN fake image subset used for this experiment.\n"
        "Captions are BLIP captions with early GAN ProGAN/BigGAN prefixes.\n"
        "File ids match dataset_manifest.csv.\n",
        encoding="utf-8",
    )
    print(counts)


if __name__ == "__main__":
    main()
