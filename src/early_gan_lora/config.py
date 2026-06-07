from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml


_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand_env(value: str) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        default = match.group(2) or ""
        return os.environ.get(name, default)

    return _ENV_PATTERN.sub(replace, value)


def _expand_tree(value: Any) -> Any:
    if isinstance(value, str):
        return _expand_env(value)
    if isinstance(value, list):
        return [_expand_tree(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand_tree(item) for key, item in value.items()}
    return value


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a mapping: {config_path}")
    return _expand_tree(config)


def project_path(config: dict[str, Any], key: str) -> Path:
    return Path(config["project"][key]).expanduser().resolve()


def validate_config(config: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for section in ["project", "models", "external", "dataset", "lora", "generation", "evaluation"]:
        if section not in config:
            errors.append(f"Missing section: {section}")

    dataset = config.get("dataset", {})
    sources = dataset.get("sources", {})
    for source_name in ["progan", "biggan"]:
        source = sources.get(source_name)
        if not source:
            errors.append(f"Missing dataset source: {source_name}")
            continue
        for key in ["raw_dir", "trigger_token", "caption"]:
            if not source.get(key):
                errors.append(f"Missing dataset.sources.{source_name}.{key}")

    generation = config.get("generation", {})
    prompts_file = generation.get("prompts_file")
    if prompts_file and not Path(prompts_file).exists():
        errors.append(f"Prompts file does not exist: {prompts_file}")

    for numeric_path in [
        ("dataset", "train_count"),
        ("dataset", "val_count"),
        ("dataset", "eval_count"),
        ("lora", "resolution"),
        ("lora", "rank"),
        ("lora", "max_train_steps"),
        ("generation", "num_prompts"),
    ]:
        section, key = numeric_path
        value = config.get(section, {}).get(key)
        if not isinstance(value, int) or value <= 0:
            errors.append(f"{section}.{key} must be a positive integer")

    return errors
