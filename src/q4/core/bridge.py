# -*- coding: utf-8 -*-
"""Q2/Q3 模块隔离加载（按功能子目录映射）。"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_SHADOW = (
    "config", "data", "energy", "objectives", "resource", "scheduler",
    "storage_model", "optimizer", "metrics", "model", "eval", "viz", "report",
)

Q2_FILES = {
    "config": "config.py",
    "data": "data/__init__.py",
    "energy": "energy/__init__.py",
    "objectives": "model/objectives.py",
    "resource": "model/resource.py",
    "scheduler": "model/scheduler.py",
}

Q3_FILES = {
    "config": "config.py",
    "data": "data/__init__.py",
    "energy": "energy/__init__.py",
    "storage_model": "model/storage.py",
    "optimizer": "model/optimizer.py",
    "metrics": "eval/metrics.py",
}


def _load_module(unique_name: str, file_path: Path, src: Path):
    if unique_name in sys.modules:
        return sys.modules[unique_name]

    saved = {k: sys.modules[k] for k in _SHADOW if k in sys.modules}
    for k in saved:
        del sys.modules[k]

    src_s = str(src)
    sys.path.insert(0, src_s)
    try:
        spec = importlib.util.spec_from_file_location(unique_name, file_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {file_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[unique_name] = mod
        spec.loader.exec_module(mod)
    finally:
        if sys.path and sys.path[0] == src_s:
            sys.path.pop(0)
        for k, v in saved.items():
            sys.modules[k] = v
    return mod


def import_q2(name: str):
    from config import Q2_SRC
    rel = Q2_FILES[name]
    return _load_module(f"q2_{name}", Q2_SRC / rel, Q2_SRC)


def import_q3(name: str):
    from config import Q3_SRC
    rel = Q3_FILES[name]
    return _load_module(f"q3_{name}", Q3_SRC / rel, Q3_SRC)


def preload_q2(*names: str) -> None:
    order = ["config", "energy", "data", "resource", "objectives", "scheduler"]
    for n in order:
        if n in names or not names:
            import_q2(n)


def preload_q3(*names: str) -> None:
    order = ["config", "energy", "data", "storage_model", "optimizer"]
    for n in order:
        if n in names or not names:
            import_q3(n)
