from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
PROBE_ROOT = ROOT / "artifacts" / "outputs" / "fingerprints" / "progan_probe"
ANALYSIS_ROOT = ROOT / "artifacts" / "analysis" / "fingerprint"
LABELS = ["real", "ProGAN", "SNGAN", "CramerGAN", "MMDGAN", "Other"]


@dataclass(frozen=True)
class Condition:
    name: str
    label: str
    source_kind: str


CONDITIONS = [
    Condition("progan_reference", "ForenSynths ProGAN reference", "progan_reference"),
    Condition("flux_base", "FLUX base", "generated"),
    Condition("flux_progan_lora", "FLUX + ProGAN LoRA", "generated"),
]


def read_env_file(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if not path.exists():
        return env
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def merged_env() -> dict[str, str]:
    env = {}
    env.update(read_env_file(ROOT / ".env"))
    env.update(os.environ)
    return env


def expand_path(value: str | None, env: dict[str, str]) -> Path | None:
    if not value:
        return None

    def replace_default(match: re.Match[str]) -> str:
        key, default = match.group(1), match.group(2)
        return env.get(key, default)

    expanded = re.sub(r"\$\{([^}:]+):-([^}]+)\}", replace_default, value)
    expanded = os.path.expandvars(os.path.expanduser(expanded))
    path = Path(expanded)
    return path if path.is_absolute() else ROOT / path


def safe_clear_dir(path: Path, expected_parent: Path) -> None:
    resolved = path.resolve()
    parent = expected_parent.resolve()
    if parent not in resolved.parents and resolved != parent:
        raise RuntimeError(f"Refusing to clear unexpected path: {path}")
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def image_files(path: Path) -> list[Path]:
    if not path.exists():
        return []
    extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in extensions)


def find_generated_images(condition: str, count: int) -> list[Path]:
    candidates = image_files(ROOT / "artifacts" / "outputs" / "generated" / condition)
    if len(candidates) < count:
        raise FileNotFoundError(
            f"Need {count} images for {condition}, found {len(candidates)} under artifacts/outputs/generated/{condition}"
        )
    return candidates[:count]


def find_progan_reference_images(count: int) -> list[Path]:
    fallback_dirs = [
        ROOT / "artifacts" / "outputs" / "generated" / "gan_reference_progan",
        ROOT / "artifacts" / "exports" / "forensynth_650_blip_pairs" / "progan" / "eval" / "images",
        ROOT / "data" / "forensynth" / "progan" / "eval" / "images",
        ROOT / "data" / "raw" / "progan" / "eval" / "images",
    ]
    for directory in fallback_dirs:
        paths = image_files(directory)
        if paths:
            if len(paths) < count:
                print(f"Warning: requested {count} ProGAN references, using {len(paths)} images found in {directory}.")
            return paths[:count]

    raise FileNotFoundError(
        "Could not find enough ProGAN reference images. Expected artifacts/outputs/generated/gan_reference_progan "
        "or a ForenSynths ProGAN eval directory."
    )


def normalize_image(src: Path, dst: Path, size: int) -> None:
    with Image.open(src) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image = ImageOps.fit(image, (size, size), method=Image.Resampling.LANCZOS)
        image.save(dst, format="PNG", optimize=True)


def stage_condition(condition: Condition, count: int, size: int) -> int:
    staged_dir = PROBE_ROOT / "staged" / condition.name
    safe_clear_dir(staged_dir, PROBE_ROOT / "staged")

    if condition.source_kind == "progan_reference":
        sources = find_progan_reference_images(count)
    else:
        sources = find_generated_images(condition.name, count)

    manifest_dir = PROBE_ROOT / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / f"{condition.name}.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["condition", "index", "staged_path", "source_path"])
        writer.writeheader()
        for idx, src in enumerate(sources):
            dst = staged_dir / f"{idx:04d}.png"
            normalize_image(src, dst, size)
            writer.writerow(
                {
                    "condition": condition.name,
                    "index": idx,
                    "staged_path": str(dst.relative_to(ROOT)),
                    "source_path": str(src.relative_to(ROOT)) if src.is_relative_to(ROOT) else str(src),
                }
            )
    return len(sources)


def resolve_default_paths(args: argparse.Namespace) -> tuple[Path, Path, str]:
    env = merged_env()
    gan_dir = expand_path(args.gan_fingerprints_dir, env) or expand_path(
        env.get("GAN_FINGERPRINTS_DIR"), env
    ) or (ROOT / "externals" / "GANFingerprints")
    model_path = expand_path(args.model_path, env) or expand_path(
        env.get("GAN_FINGERPRINT_MODEL_PATH"), env
    ) or (gan_dir / "classifier" / "models" / "CelebA_ProGAN_SNGAN_CramerGAN_MMDGAN_128.pkl")
    python_exe = args.python_exe or env.get("GAN_FINGERPRINTS_PYTHON") or "python3"
    return gan_dir, model_path, python_exe


def classifier_command(python_exe: str, gan_dir: Path, model_path: Path, staged_dir: Path) -> list[str]:
    return [
        python_exe,
        "run.py",
        "--app",
        "test",
        "--model_path",
        str(model_path),
        "--testing_data_path",
        str(staged_dir),
    ]


def run_classifier(condition: Condition, gan_dir: Path, model_path: Path, python_exe: str) -> int:
    classifier_dir = gan_dir / "classifier"
    run_py = classifier_dir / "run.py"
    if not run_py.exists():
        raise FileNotFoundError(f"Missing GANFingerprints classifier: {run_py}")
    if not model_path.exists():
        raise FileNotFoundError(f"Missing GANFingerprints pretrained model: {model_path}")

    log_dir = PROBE_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{condition.name}.log"
    command = classifier_command(python_exe, gan_dir, model_path, PROBE_ROOT / "staged" / condition.name)
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(
            command,
            cwd=classifier_dir,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    return result.returncode


def parse_log_counts(log_path: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    if not log_path.exists():
        return counts
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "predicted as being sampled from" not in line:
            continue
        label = canonical_label(line.rsplit("predicted as being sampled from", 1)[1].strip())
        counts[label] += 1
    return counts


def canonical_label(label: str) -> str:
    lowered = label.lower()
    if "real" in lowered:
        return "real"
    if "progan" in lowered:
        return "ProGAN"
    if "sngan" in lowered:
        return "SNGAN"
    if "cramergan" in lowered:
        return "CramerGAN"
    if "mmdgan" in lowered:
        return "MMDGAN"
    return "Other"


def write_outputs(counts_by_condition: dict[str, Counter[str]], staged_counts: dict[str, int], status: str) -> None:
    ANALYSIS_ROOT.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    for condition in CONDITIONS:
        counts = counts_by_condition.get(condition.name, Counter())
        parsed_total = sum(counts.values())
        denominator = parsed_total or staged_counts.get(condition.name, 0)
        progan_count = counts.get("ProGAN", 0)
        summary_rows.append(
            {
                "condition": condition.name,
                "label": condition.label,
                "staged_images": staged_counts.get(condition.name, 0),
                "parsed_predictions": parsed_total,
                "progan_predictions": progan_count,
                "progan_rate_pct": 0.0 if denominator == 0 else round(100.0 * progan_count / denominator, 2),
                **{f"{label}_predictions": counts.get(label, 0) for label in LABELS},
            }
        )

    csv_path = ANALYSIS_ROOT / "progan_probe_summary.csv"
    fields = [
        "condition",
        "label",
        "staged_images",
        "parsed_predictions",
        "progan_predictions",
        "progan_rate_pct",
        *[f"{label}_predictions" for label in LABELS],
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    md_lines = [
        "# ProGAN Fingerprint Probe",
        "",
        f"- Status: `{status}`",
        "- Classifier: official GANFingerprints pretrained model, ProGAN affinity only",
        "- Conditions: ForenSynths ProGAN reference, FLUX base, FLUX + ProGAN LoRA",
        "",
        "| Condition | Staged | Parsed predictions | ProGAN predictions | ProGAN rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        md_lines.append(
            f"| {row['label']} | {row['staged_images']} | {row['parsed_predictions']} | "
            f"{row['progan_predictions']} | {row['progan_rate_pct']:.2f}% |"
        )
    md_lines.extend(
        [
            "",
            "If `parsed_predictions` is zero after execution, inspect the raw logs under "
            "`artifacts/outputs/fingerprints/progan_probe/logs/`; the upstream classifier may not print per-image labels.",
        ]
    )
    (ANALYSIS_ROOT / "progan_probe_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    write_svg(ANALYSIS_ROOT / "progan_probe_attribution.svg", summary_rows)


def write_svg(path: Path, rows: list[dict[str, object]]) -> None:
    width = 980
    height = 280
    left = 270
    chart_w = 560
    top = 68
    row_h = 56
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fbfbf8"/>',
        '<text x="32" y="42" font-family="Arial, sans-serif" font-size="24" font-weight="700" fill="#1d1d1f">ProGAN Attribution Rate</text>',
    ]
    colors = ["#A23E48", "#476C9B", "#2F8F6F"]
    for idx, row in enumerate(rows):
        y = top + idx * row_h
        value = float(row["progan_rate_pct"])
        bar_w = chart_w * value / 100.0
        label = str(row["label"])
        parts.extend(
            [
                f'<text x="32" y="{y + 28}" font-family="Arial, sans-serif" font-size="16" fill="#1d1d1f">{escape_xml(label)}</text>',
                f'<rect x="{left}" y="{y + 8}" width="{chart_w}" height="28" rx="4" fill="#e6e3d8"/>',
                f'<rect x="{left}" y="{y + 8}" width="{bar_w:.2f}" height="28" rx="4" fill="{colors[idx % len(colors)]}"/>',
                f'<text x="{left + chart_w + 16}" y="{y + 28}" font-family="Arial, sans-serif" font-size="15" font-weight="700" fill="#1d1d1f">{value:.2f}%</text>',
            ]
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def escape_xml(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def print_setup_help(gan_dir: Path, model_path: Path) -> None:
    print("GANFingerprints execution is not ready.")
    print(f"Expected repo: {gan_dir}")
    print(f"Expected classifier: {gan_dir / 'classifier' / 'run.py'}")
    print(f"Expected pretrained model: {model_path}")
    print("Set GAN_FINGERPRINTS_DIR and GAN_FINGERPRINT_MODEL_PATH, or pass --gan-fingerprints-dir/--model-path.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run official GANFingerprints ProGAN affinity probe.")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--gan-fingerprints-dir")
    parser.add_argument("--model-path")
    parser.add_argument("--python-exe")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    staged_counts = {}
    for condition in CONDITIONS:
        staged_counts[condition.name] = stage_condition(
            condition,
            args.count,
            args.size,
        )
    print(f"Staged images under {PROBE_ROOT / 'staged'}: {staged_counts}")

    gan_dir, model_path, python_exe = resolve_default_paths(args)
    if not args.execute:
        for condition in CONDITIONS:
            print(" ".join(classifier_command(python_exe, gan_dir, model_path, PROBE_ROOT / "staged" / condition.name)))
        write_outputs({}, staged_counts, "staged; dry run only")
        return 0

    counts_by_condition: dict[str, Counter[str]] = {}
    try:
        for condition in CONDITIONS:
            returncode = run_classifier(condition, gan_dir, model_path, python_exe)
            if returncode != 0:
                raise RuntimeError(f"GANFingerprints failed for {condition.name} with exit code {returncode}")
            counts_by_condition[condition.name] = parse_log_counts(PROBE_ROOT / "logs" / f"{condition.name}.log")
    except Exception as exc:
        print_setup_help(gan_dir, model_path)
        write_outputs(counts_by_condition, staged_counts, f"execution failed: {exc}")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    write_outputs(counts_by_condition, staged_counts, "completed")
    print(f"Wrote summary to {ANALYSIS_ROOT / 'progan_probe_summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
