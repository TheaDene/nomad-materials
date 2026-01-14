from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any, Iterable


def mkdir(p: Path) -> None:
    """Create directory including parents; no error if it exists."""
    p.mkdir(parents=True, exist_ok=True)


def import_module_from_repo_root(repo_root: Path, module_name: str) -> Any:
    """
    Import a module that lives at repo root (outside src/).
    This keeps migration easy while older scripts still live next to run.py.
    """
    import sys

    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    return importlib.import_module(module_name)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
