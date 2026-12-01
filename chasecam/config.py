"""Tiny YAML config loader with `--set a.b=value` overrides (no extra deps beyond PyYAML)."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


class Cfg(dict):
    """dict with attribute access, recursively."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Cfg(v) if isinstance(v, dict) and not isinstance(v, Cfg) else v


def _set(d: dict, dotted: str, raw: str):
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = yaml.safe_load(raw)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Cfg:
    with open(path or DEFAULT_CONFIG) as f:
        data = yaml.safe_load(f) or {}
    data = copy.deepcopy(data)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        k, v = item.split("=", 1)
        _set(data, k.strip(), v.strip())
    return Cfg(data)


def add_config_args(p: argparse.ArgumentParser):
    p.add_argument("--config", default=str(DEFAULT_CONFIG), help="YAML config file")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values, e.g. train.max_steps=20000")
    return p
