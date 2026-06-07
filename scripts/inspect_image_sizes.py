from __future__ import annotations

from collections import Counter
from pathlib import Path

from PIL import Image


def inspect(root: Path) -> None:
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    counts: Counter[tuple[int, int]] = Counter()
    total = 0
    if root.exists():
        for path in root.rglob("*"):
            if path.suffix.lower() not in exts:
                continue
            with Image.open(path) as image:
                counts[image.size] += 1
            total += 1

    print(f"{root}: {total}")
    for (width, height), count in counts.most_common(20):
        print(f"  {width}x{height}: {count}")


def main() -> None:
    for root in [
        Path("data/raw/progan"),
        Path("data/raw/biggan"),
        Path("data/kohya/progan/train"),
        Path("data/kohya/biggan/train"),
    ]:
        inspect(root)


if __name__ == "__main__":
    main()
