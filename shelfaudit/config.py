"""Configuration loading.

All settings live in YAML files under ``configs/``.  Nothing in the code base
hard-codes a path or a threshold (requirement C10): code always asks the
config dictionary.

Merge order (later wins)::

    configs/default.yaml  <  configs/tuned.yaml  <  configs/local.yaml  <  overrides

* ``tuned.yaml`` is written by the ``tune`` command from validation data only.
* ``local.yaml`` is optional and git-ignored (machine-specific paths).
* ``overrides`` come from the command line: ``--set detector.infer.conf=0.3``.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


def deep_update(base: dict, extra: dict) -> dict:
    """Recursively copy the keys of ``extra`` into ``base`` (dicts are merged, not replaced)."""
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def _read_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def set_by_dotted_key(cfg: dict, dotted_key: str, value) -> None:
    """``set_by_dotted_key(cfg, "a.b.c", 1)`` does ``cfg["a"]["b"]["c"] = 1``."""
    keys = dotted_key.split(".")
    node = cfg
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value


def load_config(config_path: str | os.PathLike | None = None, overrides: list[str] | None = None) -> dict:
    """Load the merged configuration dictionary.

    ``overrides`` is a list of ``"dotted.key=value"`` strings; each value is
    parsed as YAML so numbers, booleans and lists work (``a.b=[1, 2]``).
    """
    config_path = Path(config_path) if config_path else DEFAULT_CONFIG
    cfg = _read_yaml(config_path)
    for extra_name in ("tuned.yaml", "local.yaml"):
        extra_path = config_path.parent / extra_name
        if extra_path.exists():
            deep_update(cfg, _read_yaml(extra_path))
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got: {item!r}")
        key, raw = item.split("=", 1)
        set_by_dotted_key(cfg, key.strip(), yaml.safe_load(raw))
    cfg["_config_path"] = str(config_path)
    return cfg


def path_of(cfg: dict, name: str) -> Path:
    """Absolute path for an entry of the ``paths:`` section (relative paths start at the repo root)."""
    return resolve(cfg["paths"][name])


def resolve(p: str | os.PathLike) -> Path:
    """Make a config path absolute (relative paths are relative to the repository root)."""
    p = Path(os.path.expanduser(str(p)))
    return p if p.is_absolute() else (REPO_ROOT / p)


def save_tuned(cfg: dict, updates: dict, note: str) -> Path:
    """Merge ``updates`` into ``configs/tuned.yaml`` (values chosen on validation data)."""
    tuned_path = Path(cfg["_config_path"]).parent / "tuned.yaml"
    current = _read_yaml(tuned_path) if tuned_path.exists() else {}
    deep_update(current, updates)
    header = (
        "# Written by `python -m shelfaudit tune`. Every value below was selected on the\n"
        "# VALIDATION split only (requirement C4). Do not edit by hand.\n"
        f"# Last update: {note}\n"
    )
    class PlainDumper(yaml.SafeDumper):           # write repeated values out in full (no &id001 aliases)
        def ignore_aliases(self, data):
            return True

    with open(tuned_path, "w", encoding="utf-8") as f:
        f.write(header)
        yaml.dump(current, f, Dumper=PlainDumper, sort_keys=True)
    deep_update(cfg, updates)
    return tuned_path
