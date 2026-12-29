"""Configuration loading and run metadata helpers."""

from __future__ import annotations

import copy
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

from src.env import Env
from src.utils.io import write_json, write_yaml


def _require_yaml() -> None:
    if yaml is None:
        raise RuntimeError(
            "PyYAML is required to load configs. Install dependencies with `uv sync`."
        )


def _git_stdout(root: Path, args: list[str]) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=root,
            check=True,
            text=True,
            capture_output=True,
        )
    except Exception:
        return None

    value = result.stdout.strip()
    return value or None


def git_metadata(root: Path) -> dict[str, Any]:
    commit = _git_stdout(root, ["rev-parse", "HEAD"])
    dirty_status = _git_stdout(root, ["status", "--porcelain"])
    return {
        "commit": commit,
        "dirty": bool(dirty_status) if dirty_status is not None else None,
    }


def deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_hardware_config(
    root: Path, hardware: str, overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    _require_yaml()

    path = root / "configs" / "hardware" / f"{hardware}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Missing hardware config: {path}")

    with path.open("r", encoding="utf-8") as handle:
        loaded = cast(Any, yaml).safe_load(handle)
        config = loaded or {}

    if overrides:
        config = deep_merge(config, overrides)

    return config


def _stage_dir(run_dir: Path, stage: str) -> Path:
    return run_dir / stage


def write_resolved_config(env: Env, config: dict[str, Any], stage: str = "run") -> Path:
    """Write the config snapshot for a stage.

    Stage-scoped snapshot lives at ``runs/<run>/<stage>/resolved_config.yaml``
    so later stages cannot overwrite the config a training stage resumes
    against. A top-level ``runs/<run>/resolved_config.yaml`` copy is also
    written for convenience/documentation compatibility.
    """
    stage_path = _stage_dir(env.run_dir, stage) / "resolved_config.yaml"
    write_yaml(stage_path, config)
    write_yaml(env.run_dir / "resolved_config.yaml", config)
    return stage_path


def write_run_metadata(
    env: Env, args: dict[str, Any], config: dict[str, Any], stage: str
) -> Path:
    git = git_metadata(env.root)
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "git": git,
        "env": {
            "hardware": env.hardware,
            "device": env.device,
            "root": str(env.root),
            "data_dir": str(env.data_dir),
            "ckpt_dir": str(env.ckpt_dir),
            "embed_dir": str(env.embed_dir),
            "run_dir": str(env.run_dir),
            "run_name": env.run_name,
            "on_colab": env.on_colab,
        },
        "args": args,
        "config": config,
    }
    stage_path = _stage_dir(env.run_dir, stage) / "run_metadata.json"
    write_json(stage_path, metadata)
    write_json(env.run_dir / "run_metadata.json", metadata)
    return stage_path


def read_yaml(path: Path) -> dict[str, Any]:
    _require_yaml()

    with path.open("r", encoding="utf-8") as handle:
        loaded = cast(Any, yaml).safe_load(handle)
        data = loaded or {}
    return data


def _get_dotted(data: dict[str, Any], key: str) -> Any:
    cur: Any = data
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def read_stage_config(run_dir: Path, stage: str) -> dict[str, Any] | None:
    """Read a stage's config snapshot (falls back to legacy top-level path)."""
    stage_path = _stage_dir(run_dir, stage) / "resolved_config.yaml"
    if stage_path.exists():
        return read_yaml(stage_path)
    legacy = run_dir / "resolved_config.yaml"
    if legacy.exists():
        return read_yaml(legacy)
    return None


def assert_resume_config_compatible(
    run_dir: Path,
    current_config: dict[str, Any],
    stage: str,
    critical_keys: tuple[str, ...],
) -> None:
    """Ensure a resumed run's architecture/data-critical config is unchanged.

    ``critical_keys`` are dotted paths (e.g. ``"mgn.message_passing_steps"``).
    Training-only knobs such as ``epochs`` or patience are intentionally not
    compared, so runs can be extended on resume.
    """
    previous = read_stage_config(run_dir, stage)
    if previous is None:
        return

    mismatches: list[str] = []
    for key in critical_keys:
        prev_val = _get_dotted(previous, key)
        cur_val = _get_dotted(current_config, key)
        if prev_val != cur_val:
            mismatches.append(f"{key} (was {prev_val!r}, now {cur_val!r})")

    if mismatches:
        joined = ", ".join(mismatches)
        raise ValueError(
            "Resume config mismatch for keys: "
            f"{joined}. Use a new --run-name for incompatible changes."
        )
