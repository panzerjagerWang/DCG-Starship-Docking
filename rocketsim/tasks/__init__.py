# SPDX-License-Identifier: BSD-3-Clause
"""``make(name, **kw)`` builds a batched task."""
from __future__ import annotations

from .base import RocketTask, evaluate  # noqa: F401

_REGISTRY: dict = {}       # rocket_intouch adds the docking task
ALIASES: dict = {}


def get_class(name: str):
    import importlib
    key = ALIASES.get(name, name)
    if key not in _REGISTRY:
        raise ValueError(f"unknown task '{name}' (choose from {sorted(_REGISTRY)})")
    mod, cls = _REGISTRY[key]
    return getattr(importlib.import_module(f".{mod}", __name__), cls)


def make(name: str, **kw) -> RocketTask:
    return get_class(name)(**kw)


def names() -> list[str]:
    return list(_REGISTRY)
