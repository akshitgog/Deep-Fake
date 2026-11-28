"""YAML configs with `inherit:`, `${VAR:-default}` path expansion, and overrides (`--set train.lr=1e-4`)."""
import copy
import os
import re
from typing import List

import yaml

CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "configs")
_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^{}]*))?\}")


def resolve_env_paths(obj):
    """Recursively expand `${VAR:-default}` placeholders in strings (supports nested defaults)."""
    if isinstance(obj, str):
        s = obj
        for _ in range(10):
            new = _ENV_RE.sub(lambda m: os.environ.get(m.group(1)) or (m.group(2) or ""), s)
            if new == s:
                break
            s = new
        return s
    if isinstance(obj, list):
        return [resolve_env_paths(v) for v in obj]
    if isinstance(obj, dict):
        return {k: resolve_env_paths(v) for k, v in obj.items()}
    return obj


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_config(path: str) -> dict:
    if not os.path.isfile(path):
        cand = os.path.join(CONFIG_DIR, path if path.endswith(".yaml") else f"{path}.yaml")
        if os.path.isfile(cand):
            path = cand
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        cfg = _merge(load_config(os.path.join(os.path.dirname(path), parent)), cfg)
    return resolve_env_paths(cfg)


def apply_overrides(cfg: dict, overrides: List[str]) -> dict:
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        key, _, raw = item.partition("=")
        if not _:
            raise ValueError(f"Override must look like a.b=value, got {item!r}")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return resolve_env_paths(cfg)
