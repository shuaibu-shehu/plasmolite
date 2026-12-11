"""Shared helpers: file input/output and hashing, logging and session deadlines, and locating pipeline outputs."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

# ======================================================================
# Small, dependency-free I/O helpers: atomic writes, canonical hashing, JSON(L).
# ======================================================================

def _json_default(o: Any) -> Any:
    try:
        import numpy as np

        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
    except ImportError:  # pragma: no cover
        pass
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, set | frozenset):
        return sorted(o)
    raise TypeError(f"not JSON serialisable: {type(o)!r}")


def atomic_write_bytes(path: str | os.PathLike, data: bytes) -> None:
    """Write bytes so that readers never observe a partial file (tmp file + os.replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_text(path: str | os.PathLike, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def dumps(obj: Any, indent: int | None = 2) -> str:
    return json.dumps(obj, indent=indent, sort_keys=True, default=_json_default, allow_nan=True)


def atomic_write_json(path: str | os.PathLike, obj: Any) -> None:
    atomic_write_text(path, dumps(obj) + "\n")


def read_json(path: str | os.PathLike, default: Any = None) -> Any:
    p = Path(path)
    if not p.exists():
        return default
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def write_jsonl(path: str | os.PathLike, rows: Iterable[dict]) -> int:
    lines = [json.dumps(r, sort_keys=True, default=_json_default, separators=(",", ":")) for r in rows]
    atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def read_jsonl(path: str | os.PathLike) -> Iterator[dict]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_json_default)


def stable_hash(obj: Any, n: int = 16) -> str:
    """Order-independent (for dict keys) content hash used for config/split/stage keys."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()[:n]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | os.PathLike, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def atomic_torch_save(obj: Any, path: str | os.PathLike) -> None:
    """torch.save with the same never-partial guarantee as atomic_write_bytes."""
    import io

    import torch

    buf = io.BytesIO()
    torch.save(obj, buf)
    atomic_write_bytes(path, buf.getvalue())


# ======================================================================
# Logging with timestamps and a rate-limited heartbeat (Kaggle needs output at least every 60 s).
# ======================================================================

def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)
    sys.stdout.flush()


class Heartbeat:
    """Call `beat(msg_fn)` often; it prints at most once per `every_s` seconds."""

    def __init__(self, every_s: float = 50.0, prefix: str = "heartbeat") -> None:
        self.every_s = every_s
        self.prefix = prefix
        self._last = 0.0

    def beat(self, msg_fn=None, force: bool = False) -> None:
        now = time.time()
        if force or now - self._last >= self.every_s:
            self._last = now
            msg = msg_fn() if callable(msg_fn) else (msg_fn or "")
            log(f"{self.prefix}: {msg}")


class Deadline:
    """Wall-clock budget for a whole kernel session. Stages stop gracefully before it expires."""

    def __init__(self, budget_s: float | None, start: float | None = None) -> None:
        self.start = time.time() if start is None else start
        self.budget_s = budget_s

    def elapsed(self) -> float:
        return time.time() - self.start

    def remaining(self) -> float:
        if self.budget_s is None:
            return float("inf")
        return self.budget_s - self.elapsed()

    def expired(self, margin_s: float = 0.0) -> bool:
        return self.remaining() <= margin_s


# ======================================================================
# Locate pipeline outputs after they have been pulled from Kaggle into results/kaggle/<kernel>/.
#
# Any folder layout below results/kaggle works: the functions search for the `plasmolite_state` directories.
# ======================================================================

DATA_VERSION = "v2"


def kaggle_dir(root: Path) -> Path:
    return root / "results" / "kaggle"


def find_run(root: Path, run_id: str, *needs: str) -> Path:
    """Directory of run `run_id` that holds every file in `needs`. A run resumed or re-evaluated in several sessions has
    several copies: the one with the most files wins, then the newest."""
    wanted = ("run.json", *needs)
    cands = [d for d in kaggle_dir(root).glob(f"**/plasmolite_state/runs/{run_id}")
             if all((d / n).exists() for n in wanted)]
    if not cands:
        raise FileNotFoundError(f"run {run_id} with {', '.join(wanted)} not found under {kaggle_dir(root)}; "
                                "pull its kernel output first (docs/REPRODUCING.md)")
    return max(cands, key=lambda d: (sum(1 for _ in d.iterdir()), (d / "run.json").stat().st_mtime))


def find_data(root: Path, version: str = DATA_VERSION) -> Path:
    """The data build written by the data-preparation kernel: the folder that holds cache/index.jsonl and splits/."""
    cands = sorted(p.parents[1] for p in kaggle_dir(root).glob(f"**/data/{version}/cache/index.jsonl"))
    if not cands:
        raise FileNotFoundError(f"no data/{version}/cache/index.jsonl under {kaggle_dir(root)}; pull the data kernel "
                                "(docs/REPRODUCING.md)")
    return cands[0]
