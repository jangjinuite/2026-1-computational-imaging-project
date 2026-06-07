from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from .config import load_config, validate_config
from .fingerprint import render_fingerprint_command, shell_join as fingerprint_shell_join
from .generate import generate_images, render_generate_command
from .kohya import render_train_command, shell_join, write_kohya_dataset_config
from .manifest import build_manifest, write_captions
from .references import export_reference_images


def default_manifest_path(config: dict) -> Path:
    return Path(config["project"]["output_dir"]) / "manifests" / "dataset_manifest.csv"


def cmd_validate(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    errors = validate_config(config)
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    print("Config OK")
    return 0


def cmd_prepare_data(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    manifest_path = Path(args.manifest) if args.manifest else default_manifest_path(config)
    rows = build_manifest(config, manifest_path)
    print(f"Wrote {len(rows)} manifest rows to {manifest_path}")
    return 0


def cmd_make_captions(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    manifest_path = Path(args.manifest) if args.manifest else default_manifest_path(config)
    count = write_captions(config, manifest_path)
    print(f"Wrote {count} captions")
    return 0


def cmd_render_train_command(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    command = render_train_command(config, args.target)
    print(shell_join(command))
    return 0


def cmd_train_lora(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    manifest_path = Path(args.manifest) if args.manifest else default_manifest_path(config)
    dataset_config = write_kohya_dataset_config(config, args.target, manifest_path)
    command = render_train_command(config, args.target, dataset_config)
    print(shell_join(command))
    if args.execute:
        return subprocess.call(command)
    print("Dry run only. Add --execute to start training.")
    return 0


def cmd_render_generate_command(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    _require_condition(config, args.condition)
    command = render_generate_command(args.config, args.condition)
    print(shell_join(command))
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    _require_condition(config, args.condition)
    if not args.execute:
        command = render_generate_command(args.config, args.condition)
        print(shell_join(command))
        print("Dry run only. Add --execute to generate images.")
        return 0
    manifest_path = generate_images(config, args.condition)
    print(f"Wrote generation manifest to {manifest_path}")
    return 0


def cmd_render_fingerprint_command(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    _require_generated_condition(config, args.condition)
    command = render_fingerprint_command(config, args.condition)
    print(fingerprint_shell_join(command))
    return 0


def cmd_export_references(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    manifest_path = Path(args.manifest) if args.manifest else default_manifest_path(config)
    out = export_reference_images(config, manifest_path, args.target)
    print(f"Wrote reference manifest to {out}")
    return 0


def cmd_score_fingerprint(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    _require_generated_condition(config, args.condition)
    command = render_fingerprint_command(config, args.condition)
    print(fingerprint_shell_join(command))
    if not args.execute:
        print("Dry run only. Add --execute to run GANFingerprints.")
        return 0

    log_dir = Path(config["project"]["output_dir"]) / "fingerprints"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{args.condition}.log"
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, text=True)
    print(f"Wrote GANFingerprints output to {log_path}")
    return result.returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="early_gan_lora")
    subparsers = parser.add_subparsers(required=True)

    validate = subparsers.add_parser("validate")
    validate.add_argument("--config", required=True)
    validate.set_defaults(func=cmd_validate)

    prepare_data = subparsers.add_parser("prepare-data")
    prepare_data.add_argument("--config", required=True)
    prepare_data.add_argument("--manifest")
    prepare_data.set_defaults(func=cmd_prepare_data)

    make_captions = subparsers.add_parser("make-captions")
    make_captions.add_argument("--config", required=True)
    make_captions.add_argument("--manifest")
    make_captions.set_defaults(func=cmd_make_captions)

    render_train = subparsers.add_parser("render-train-command")
    render_train.add_argument("--config", required=True)
    render_train.add_argument("--target", required=True, choices=["progan", "biggan"])
    render_train.set_defaults(func=cmd_render_train_command)

    train = subparsers.add_parser("train-lora")
    train.add_argument("--config", required=True)
    train.add_argument("--target", required=True, choices=["progan", "biggan"])
    train.add_argument("--manifest")
    train.add_argument("--execute", action="store_true")
    train.set_defaults(func=cmd_train_lora)

    render_generate = subparsers.add_parser("render-generate-command")
    render_generate.add_argument("--config", required=True)
    render_generate.add_argument("--condition", required=True)
    render_generate.set_defaults(func=cmd_render_generate_command)

    generate = subparsers.add_parser("generate")
    generate.add_argument("--config", required=True)
    generate.add_argument("--condition", required=True)
    generate.add_argument("--execute", action="store_true")
    generate.set_defaults(func=cmd_generate)

    render_fingerprint = subparsers.add_parser("render-fingerprint-command")
    render_fingerprint.add_argument("--config", required=True)
    render_fingerprint.add_argument("--condition", required=True)
    render_fingerprint.set_defaults(func=cmd_render_fingerprint_command)

    export_references = subparsers.add_parser("export-references")
    export_references.add_argument("--config", required=True)
    export_references.add_argument("--target", required=True, choices=["progan", "biggan"])
    export_references.add_argument("--manifest")
    export_references.set_defaults(func=cmd_export_references)

    score_fingerprint = subparsers.add_parser("score-fingerprint")
    score_fingerprint.add_argument("--config", required=True)
    score_fingerprint.add_argument("--condition", required=True)
    score_fingerprint.add_argument("--execute", action="store_true")
    score_fingerprint.set_defaults(func=cmd_score_fingerprint)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


def _require_condition(config: dict, condition: str) -> None:
    if condition not in config["generation"]["conditions"]:
        known = ", ".join(sorted(config["generation"]["conditions"]))
        raise SystemExit(f"Unknown generation condition '{condition}'. Known: {known}")


def _require_generated_condition(config: dict, condition: str) -> None:
    known = set(config["generation"]["conditions"])
    known.update({"gan_reference_progan", "gan_reference_biggan"})
    if condition not in known:
        raise SystemExit(f"Unknown generated condition '{condition}'. Known: {', '.join(sorted(known))}")


if __name__ == "__main__":
    raise SystemExit(main())
