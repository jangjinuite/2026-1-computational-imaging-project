from __future__ import annotations

import argparse
import csv
import math
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SIDBENCH_ROOT = ROOT / "externals" / "sidbench"
STAGING_ROOT = ROOT / "artifacts" / "outputs" / "sidbench_sanity"
ANALYSIS_ROOT = ROOT / "artifacts" / "analysis" / "sidbench_sanity"
FIGURE_ROOT = ROOT / "report" / "figures"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class Detector:
    key: str
    model_name: str
    label: str
    ckpt: Path
    load_size: int = 256
    crop_size: int = 224
    extra_args: tuple[str, ...] = ()


DETECTORS = [
    Detector(
        key="univfd",
        model_name="UnivFD",
        label="UnivFD",
        ckpt=SIDBENCH_ROOT / "weights" / "univfd" / "fc_weights.pth",
        load_size=224,
        crop_size=224,
    ),
    Detector(
        key="cnndetect",
        model_name="CNNDetect",
        label="CNNDetect",
        ckpt=SIDBENCH_ROOT / "weights" / "cnndetect" / "blur_jpg_prob0.5.pth",
    ),
    Detector(
        key="freqdetect",
        model_name="FreqDetect",
        label="FreqDetect",
        ckpt=SIDBENCH_ROOT / "weights" / "freqdetect" / "DCTAnalysis.pth",
        extra_args=(
            "--dctMean",
            str(SIDBENCH_ROOT / "weights" / "freqdetect" / "dct_mean"),
            "--dctVar",
            str(SIDBENCH_ROOT / "weights" / "freqdetect" / "dct_var"),
        ),
    ),
    Detector(
        key="npr",
        model_name="NPR",
        label="NPR",
        ckpt=SIDBENCH_ROOT / "weights" / "npr" / "NPR.pth",
    ),
    Detector(
        key="fusing",
        model_name="Fusing",
        label="Fusing",
        ckpt=SIDBENCH_ROOT / "weights" / "fusing" / "PSM.pth",
    ),
    Detector(
        key="gramnet",
        model_name="GramNet",
        label="GramNet",
        ckpt=SIDBENCH_ROOT / "weights" / "gramnet" / "Gram.pth",
    ),
    Detector(
        key="rine4",
        model_name="Rine",
        label="Rine-4class",
        ckpt=SIDBENCH_ROOT / "weights" / "rine" / "model_4class_trainable.pth",
        load_size=224,
        crop_size=224,
    ),
]


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    label: str
    fake_dir: Path
    real_dir: Path


DATASETS = [
    DatasetSpec(
        key="progan",
        label="ForenSynths ProGAN",
        fake_dir=ROOT / "artifacts" / "outputs" / "generated" / "gan_reference_progan",
        real_dir=ROOT / "data" / "forensynth_controls" / "progan_val" / "0_real",
    ),
    DatasetSpec(
        key="biggan",
        label="ForenSynths BigGAN",
        fake_dir=ROOT / "artifacts" / "outputs" / "generated" / "gan_reference_biggan",
        real_dir=ROOT / "data" / "forensynth_controls" / "progan_val" / "0_real",
    ),
]


def image_files(path: Path) -> list[Path]:
    if not path.exists():
        return []
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def prepare_dir(path: Path, clean: bool) -> None:
    if clean and path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def stage_dataset(spec: DatasetSpec, count: int, clean: bool) -> Path:
    real_images = image_files(spec.real_dir)
    fake_images = image_files(spec.fake_dir)
    if len(real_images) < count:
        raise FileNotFoundError(f"Need {count} real images, found {len(real_images)} under {spec.real_dir}")
    if len(fake_images) < count:
        raise FileNotFoundError(f"Need {count} fake images, found {len(fake_images)} under {spec.fake_dir}")

    out_root = STAGING_ROOT / f"{spec.key}_{count}"
    real_out = out_root / "0_real"
    fake_out = out_root / "1_fake"
    prepare_dir(real_out, clean)
    prepare_dir(fake_out, clean)

    for idx, src in enumerate(real_images[:count]):
        shutil.copy2(src, real_out / f"real_{idx:04d}{src.suffix.lower()}")
    for idx, src in enumerate(fake_images[:count]):
        shutil.copy2(src, fake_out / f"{spec.key}_fake_{idx:04d}{src.suffix.lower()}")

    return out_root


def ensure_ready(detectors: list[Detector]) -> None:
    if not SIDBENCH_ROOT.exists():
        raise FileNotFoundError(
            f"Missing {SIDBENCH_ROOT}. Clone https://github.com/mever-team/sidbench.git into externals/sidbench."
        )
    patch_sidbench_lazy_imports()
    missing = []
    for detector in detectors:
        if not detector.ckpt.exists():
            missing.append(detector.ckpt)
        for index, value in enumerate(detector.extra_args):
            if index % 2 == 1 and not Path(value).exists():
                missing.append(Path(value))
    if missing:
        lines = "\n".join(f"- {path}" for path in missing)
        raise FileNotFoundError(
            "Missing SIDBench weights. Download the SIDBench weights folder from its README "
            "and place it under externals/sidbench/weights.\n"
            f"{lines}"
        )


def patch_sidbench_lazy_imports() -> None:
    """Avoid importing unused SIDBench models that pin old dependency APIs."""
    init_path = SIDBENCH_ROOT / "models" / "__init__.py"
    text = init_path.read_text(encoding="utf-8")
    if "EARLY_GAN_LAZY_IMPORT_PATCH_V2" in text:
        return
    init_path.write_text(
        """# EARLY_GAN_LAZY_IMPORT_PATCH_V2
from models.CNNDetect import CNNDetect
from models.FreqDetect import FreqDetect
from models.GramNet import GramNet
from models.NPR import NPR
from models.PSM import PSM
from models.Rine import RineModel

import torch

from utils.util import setup_device


VALID_MODELS = ['CNNDetect', 'FreqDetect', 'Fusing', 'GramNet', 'UnivFD', 'NPR', 'Rine']


def get_model(opt):
    model_name = opt.modelName
    assert model_name in VALID_MODELS

    device = setup_device(opt.gpus)
    print('Model: ', opt.modelName)
    print('Device: ', device)

    if model_name == 'CNNDetect':
        model = CNNDetect()
    elif model_name == 'FreqDetect':
        opt.dctMean = torch.load(opt.dctMean).permute(1, 2, 0).numpy()
        opt.dctVar = torch.load(opt.dctVar).permute(1, 2, 0).numpy()
        model = FreqDetect()
    elif model_name == 'NPR':
        model = NPR()
    elif model_name == 'Fusing':
        model = PSM()
    elif model_name == 'GramNet':
        model = GramNet()
    elif model_name == 'Rine':
        model = RineModel(('ViT-L/14', 1024), nproj=2, proj_dim=1024)
    elif model_name == 'UnivFD':
        from models.UnivFD import UnivFD
        model = UnivFD()

    model.load_weights(ckpt=opt.ckpt)
    model.eval()
    model = model.to(device)
    return model
""",
        encoding="utf-8",
    )


def run_detector(
    detector: Detector,
    data_path: Path,
    predictions_file: Path,
    gpus: str,
    batch_size: int,
    num_threads: int,
) -> None:
    predictions_file.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "test.py",
        "--dataPath",
        str(data_path),
        "--modelName",
        detector.model_name,
        "--ckpt",
        str(detector.ckpt),
        "--predictionsFile",
        str(predictions_file),
        "--loadSize",
        str(detector.load_size),
        "--cropSize",
        str(detector.crop_size),
        "--gpus",
        gpus,
        "--batchSize",
        str(batch_size),
        "--numThreads",
        str(num_threads),
        *detector.extra_args,
    ]
    completed = subprocess.run(command, cwd=SIDBENCH_ROOT, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"{detector.model_name} failed with exit code {completed.returncode}")


def load_predictions(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def infer_truth(image_path: str) -> int:
    normalized = image_path.replace("\\", "/")
    if "/1_fake/" in normalized:
        return 1
    if "/0_real/" in normalized:
        return 0
    raise ValueError(f"Cannot infer truth label from path: {image_path}")


def summarize_scores(rows: list[dict[str, str]]) -> dict[str, float]:
    scores_by_truth = {0: [], 1: []}
    correct = 0
    for row in rows:
        score = float(row["Prediction"])
        truth = infer_truth(row["Image Path"])
        predicted = 1 if score > 0.5 else 0
        scores_by_truth[truth].append(score)
        correct += int(predicted == truth)

    real_scores = scores_by_truth[0]
    fake_scores = scores_by_truth[1]
    return {
        "n_real": len(real_scores),
        "n_fake": len(fake_scores),
        "real_mean": mean(real_scores),
        "real_std": stdev(real_scores),
        "fake_mean": mean(fake_scores),
        "fake_std": stdev(fake_scores),
        "fake_minus_real": mean(fake_scores) - mean(real_scores),
        "accuracy": correct / max(1, len(rows)),
        "auroc": auroc(real_scores, fake_scores),
        "passes": float(mean(fake_scores) > mean(real_scores)),
    }


def mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def stdev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    avg = mean(values)
    return math.sqrt(sum((value - avg) ** 2 for value in values) / (len(values) - 1))


def auroc(real_scores: list[float], fake_scores: list[float]) -> float:
    if not real_scores or not fake_scores:
        return 0.0
    wins = 0.0
    total = len(real_scores) * len(fake_scores)
    for fake in fake_scores:
        for real in real_scores:
            if fake > real:
                wins += 1.0
            elif fake == real:
                wins += 0.5
    return wins / total


def write_summary(rows: list[dict[str, object]]) -> None:
    ANALYSIS_ROOT.mkdir(parents=True, exist_ok=True)
    csv_path = ANALYSIS_ROOT / "sanity_summary.csv"
    fieldnames = [
        "detector",
        "dataset",
        "n_real",
        "n_fake",
        "real_mean",
        "real_std",
        "fake_mean",
        "fake_std",
        "fake_minus_real",
        "accuracy",
        "auroc",
        "passes",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    md_path = ANALYSIS_ROOT / "sanity_summary.md"
    with md_path.open("w", encoding="utf-8") as handle:
        handle.write("# SIDBench ForenSynth Sanity Summary\n\n")
        handle.write("| Detector | Dataset | Real mean | Fake mean | Fake-real | Acc. | AUROC | Pass |\n")
        handle.write("|---|---|---:|---:|---:|---:|---:|---|\n")
        for row in rows:
            handle.write(
                f"| {row['detector']} | {row['dataset']} | "
                f"{row['real_mean']:.4f} | {row['fake_mean']:.4f} | "
                f"{row['fake_minus_real']:.4f} | {row['accuracy']:.4f} | "
                f"{row['auroc']:.4f} | {'yes' if row['passes'] else 'no'} |\n"
            )


def plot_summary(rows: list[dict[str, object]]) -> None:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    labels = [f"{row['detector']}\n{row['dataset'].replace('ForenSynths ', '')}" for row in rows]
    real = [float(row["real_mean"]) for row in rows]
    fake = [float(row["fake_mean"]) for row in rows]

    fig, ax = plt.subplots(figsize=(10, 4.8))
    x_positions = list(range(len(rows)))
    width = 0.36
    ax.bar([x - width / 2 for x in x_positions], real, width=width, label="Natural control", color="#4f7cac")
    ax.bar([x + width / 2 for x in x_positions], fake, width=width, label="ForenSynth fake", color="#b65c45")
    ax.axhline(0.5, color="#444444", linewidth=0.8, linestyle="--", alpha=0.6)
    ax.set_ylabel("SIDBench fake score")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    ax.set_title("SIDBench sanity check on ForenSynths references")
    fig.tight_layout()
    fig.savefig(FIGURE_ROOT / "sidbench_sanity_scores.png", dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SIDBench sanity checks on local ForenSynth real/fake sets.")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--detectors", nargs="+", default=[detector.key for detector in DETECTORS])
    parser.add_argument("--datasets", nargs="+", default=[dataset.key for dataset in DATASETS])
    parser.add_argument("--gpus", default="-1", help="Use -1 for CPU, or a CUDA device id if available.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-threads", type=int, default=0)
    parser.add_argument("--skip-run", action="store_true", help="Only summarize existing prediction CSV files.")
    parser.add_argument("--keep-staging", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    detectors = [detector for detector in DETECTORS if detector.key in set(args.detectors)]
    datasets = [dataset for dataset in DATASETS if dataset.key in set(args.datasets)]
    if not detectors:
        raise ValueError(f"No detectors selected from {args.detectors}")
    if not datasets:
        raise ValueError(f"No datasets selected from {args.datasets}")

    if not args.skip_run:
        ensure_ready(detectors)

    raw_root = ANALYSIS_ROOT / "raw_predictions"
    summary_rows: list[dict[str, object]] = []
    for dataset in datasets:
        staged = stage_dataset(dataset, args.count, clean=not args.keep_staging)
        for detector in detectors:
            pred_path = raw_root / f"{dataset.key}_{detector.key}_{args.count}.csv"
            if not args.skip_run:
                run_detector(
                    detector=detector,
                    data_path=staged,
                    predictions_file=pred_path,
                    gpus=args.gpus,
                    batch_size=args.batch_size,
                    num_threads=args.num_threads,
                )
            stats = summarize_scores(load_predictions(pred_path))
            summary_rows.append(
                {
                    "detector": detector.label,
                    "dataset": dataset.label,
                    **stats,
                }
            )

    write_summary(summary_rows)
    plot_summary(summary_rows)
    print(f"Wrote {ANALYSIS_ROOT / 'sanity_summary.md'}")
    print(f"Wrote {FIGURE_ROOT / 'sidbench_sanity_scores.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
