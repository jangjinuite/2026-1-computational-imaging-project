from __future__ import annotations

import shlex
from pathlib import Path


def render_fingerprint_command(config: dict, condition: str) -> list[str]:
    gan_dir = Path(config["external"]["gan_fingerprints_dir"])
    image_dir = Path(config["project"]["output_dir"]) / "generated" / condition
    model_path = Path(config["evaluation"]["fingerprint_model_path"])
    return [
        "python3",
        str(gan_dir / "classifier" / "run.py"),
        "--app",
        "test",
        "--model_path",
        str(model_path),
        "--testing_data_path",
        str(image_dir),
    ]


def shell_join(command: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)
