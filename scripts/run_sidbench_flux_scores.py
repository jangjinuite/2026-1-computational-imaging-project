from __future__ import annotations

import argparse
import csv
import shutil
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_sidbench_forensynth_sanity import DETECTORS, ROOT, ensure_ready, image_files, run_detector


STAGING_ROOT = ROOT / "artifacts" / "outputs" / "sidbench_flux_scores"
ANALYSIS_ROOT = ROOT / "artifacts" / "analysis" / "sidbench_flux_scores"
SANITY_RAW_ROOT = ROOT / "artifacts" / "analysis" / "sidbench_sanity" / "raw_predictions"
FIGURE_ROOT = ROOT / "report" / "figures"


@dataclass(frozen=True)
class Condition:
    key: str
    label: str
    image_dir: Path


CONDITIONS = [
    Condition("flux_base", "FLUX base", ROOT / "artifacts" / "outputs" / "generated" / "flux_base"),
    Condition("flux_progan_lora", "FLUX + ProGAN LoRA", ROOT / "artifacts" / "outputs" / "generated" / "flux_progan_lora"),
    Condition("flux_biggan_lora", "FLUX + BigGAN LoRA", ROOT / "artifacts" / "outputs" / "generated" / "flux_biggan_lora"),
]

REFERENCE_CONDITIONS = [
    ("progan", "Real ProGAN"),
    ("biggan", "Real BigGAN"),
]


def prepare_dir(path: Path, clean: bool) -> None:
    if clean and path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def stage_condition(condition: Condition, count: int, clean: bool) -> Path:
    files = image_files(condition.image_dir)
    if len(files) < count:
        raise FileNotFoundError(f"Need {count} images, found {len(files)} under {condition.image_dir}")

    out_root = STAGING_ROOT / f"{condition.key}_{count}"
    fake_out = out_root / "1_fake"
    prepare_dir(fake_out, clean)
    for idx, src in enumerate(files[:count]):
        shutil.copy2(src, fake_out / f"{condition.key}_{idx:04d}{src.suffix.lower()}")
    return out_root


def load_scores(path: Path) -> list[float]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [float(row["Prediction"]) for row in csv.DictReader(handle)]


def load_reference_scores(dataset_key: str, detector_key: str, count: int) -> list[float]:
    path = SANITY_RAW_ROOT / f"{dataset_key}_{detector_key}_{count}.csv"
    scores: list[float] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            image_path = row.get("Image Path", row.get("Image", ""))
            if "/1_fake/" in image_path or "\\1_fake\\" in image_path:
                scores.append(float(row["Prediction"]))
    return scores


def mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def stdev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    avg = mean(values)
    return (sum((value - avg) ** 2 for value in values) / (len(values) - 1)) ** 0.5


def write_outputs(rows: list[dict[str, object]]) -> None:
    ANALYSIS_ROOT.mkdir(parents=True, exist_ok=True)
    fieldnames = ["detector", "condition", "n", "score_mean", "score_std", "gan_like_rate_at_0_5"]
    with (ANALYSIS_ROOT / "flux_score_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with (ANALYSIS_ROOT / "flux_score_summary.md").open("w", encoding="utf-8") as handle:
        handle.write("# SIDBench FLUX Score Summary\n\n")
        handle.write("| Detector | Condition | N | Mean GAN-like score | Std. | Rate > 0.5 |\n")
        handle.write("|---|---|---:|---:|---:|---:|\n")
        for row in rows:
            handle.write(
                f"| {row['detector']} | {row['condition']} | {row['n']} | "
                f"{row['score_mean']:.4f} | {row['score_std']:.4f} | {row['gan_like_rate_at_0_5']:.4f} |\n"
            )

    plot_rows(rows)


def plot_rows(rows: list[dict[str, object]]) -> None:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    detectors = list(dict.fromkeys(str(row["detector"]) for row in rows))
    colors = ["#9b3a34", "#c1792f", "#4f7cac", "#6d8f48", "#7764a8"]

    fig, axes_grid = plt.subplots(3, 2, figsize=(9.4, 10.2), sharey=True)
    axes = list(axes_grid.ravel())

    for ax, detector in zip(axes, detectors):
        detector_rows = [row for row in rows if row["detector"] == detector]
        means = [float(row["score_mean"]) for row in detector_rows]
        labels = [
            str(row["condition"])
            .replace("Real ", "Real\n")
            .replace("FLUX + ", "+\n")
            .replace("FLUX ", "FLUX\n")
            for row in detector_rows
        ]
        ax.bar(range(len(means)), means, color=colors[: len(means)])
        ax.axhline(0.5, color="#444444", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.set_title(detector)
        ax.set_xticks(range(len(means)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(0, 1)
        if ax in axes[::2]:
            ax.set_ylabel("GAN-like score")

    for ax in axes[len(detectors) :]:
        ax.axis("off")

    fig.suptitle("SIDBench GAN-like scores")
    fig.tight_layout()
    fig.savefig(FIGURE_ROOT / "sidbench_flux_scores.png", dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score generated FLUX conditions with selected SIDBench detectors.")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--detectors", nargs="+", default=["univfd", "cnndetect", "freqdetect"])
    parser.add_argument("--conditions", nargs="+", default=[condition.key for condition in CONDITIONS])
    parser.add_argument("--gpus", default="-1")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-threads", type=int, default=0)
    parser.add_argument("--skip-run", action="store_true")
    parser.add_argument("--keep-staging", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    detector_by_key = {detector.key: detector for detector in DETECTORS}
    condition_by_key = {condition.key: condition for condition in CONDITIONS}
    detectors = [detector_by_key[key] for key in args.detectors]
    conditions = [condition_by_key[key] for key in args.conditions]

    if not args.skip_run:
        ensure_ready(detectors)

    raw_root = ANALYSIS_ROOT / "raw_predictions"
    rows: list[dict[str, object]] = []
    for dataset_key, dataset_label in REFERENCE_CONDITIONS:
        for detector in detectors:
            scores = load_reference_scores(dataset_key, detector.key, 100)
            rows.append(
                {
                    "detector": detector.label,
                    "condition": dataset_label,
                    "n": len(scores),
                    "score_mean": mean(scores),
                    "score_std": stdev(scores),
                    "gan_like_rate_at_0_5": sum(score > 0.5 for score in scores) / max(1, len(scores)),
                }
            )

    for condition in conditions:
        staged = stage_condition(condition, args.count, clean=not args.keep_staging)
        for detector in detectors:
            pred_path = raw_root / f"{condition.key}_{detector.key}_{args.count}.csv"
            if not args.skip_run:
                run_detector(
                    detector=detector,
                    data_path=staged,
                    predictions_file=pred_path,
                    gpus=args.gpus,
                    batch_size=args.batch_size,
                    num_threads=args.num_threads,
                )
            scores = load_scores(pred_path)
            rows.append(
                {
                    "detector": detector.label,
                    "condition": condition.label,
                    "n": len(scores),
                    "score_mean": mean(scores),
                    "score_std": stdev(scores),
                    "gan_like_rate_at_0_5": sum(score > 0.5 for score in scores) / max(1, len(scores)),
                }
            )

    write_outputs(rows)
    print(f"Wrote {ANALYSIS_ROOT / 'flux_score_summary.md'}")
    print(f"Wrote {FIGURE_ROOT / 'sidbench_flux_scores.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
