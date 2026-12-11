"""The session environment (versions, GPU) and the resumable pipeline state."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path

from plasmolite.utils import atomic_write_json, log, read_json

# ======================================================================
# Environment detection, GPU assertion and env.txt (versions, hardware) for every run.
# ======================================================================

def on_kaggle() -> bool:
    return Path("/kaggle/working").exists() or "KAGGLE_KERNEL_RUN_TYPE" in os.environ


def work_dir() -> Path:
    if on_kaggle():
        return Path("/kaggle/working")
    return Path(os.environ.get("PLASMOLITE_WORK", ".work")).resolve()


def input_roots() -> list[Path]:
    roots = []
    if Path("/kaggle/input").exists():
        roots.append(Path("/kaggle/input"))
    for p in os.environ.get("PLASMOLITE_INPUTS", "").split(os.pathsep):
        if p:
            roots.append(Path(p))
    return roots


def scratch_dir() -> Path:
    for cand in ("/kaggle/tmp", "/tmp"):
        p = Path(cand)
        try:
            p.mkdir(parents=True, exist_ok=True)
            return p / "plasmolite"
        except OSError:
            continue
    return work_dir() / ".scratch"


def _cmd(args: list[str]) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def ensure_package(module: str, spec: str) -> str | None:
    """Import `module`, installing `spec` with pip when it is missing (needs internet). Returns its version, or None
    when it is unavailable. The Kaggle image ships onnx but not onnxruntime, which the export stage needs."""
    import importlib

    try:
        return getattr(importlib.import_module(module), "__version__", "?")
    except ImportError:
        pass
    res = subprocess.run([sys.executable, "-m", "pip", "install", "-q", spec], capture_output=True, text=True,
                         timeout=900)
    if res.returncode != 0:
        return None
    importlib.invalidate_caches()
    try:
        return getattr(importlib.import_module(module), "__version__", "?")
    except ImportError:
        return None


def collect_env() -> dict:
    info = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "python": sys.version.split()[0],
            "platform": platform.platform(), "cpu_count": os.cpu_count(), "on_kaggle": on_kaggle(),
            "kaggle_run_type": os.environ.get("KAGGLE_KERNEL_RUN_TYPE"),
            "kaggle_docker_image": Path("/etc/git_commit").read_text().strip() if Path("/etc/git_commit").exists()
            else None}
    for mod in ("torch", "torchvision", "numpy", "PIL", "onnx", "onnxruntime", "timm", "ultralytics", "rfdetr"):
        try:
            m = __import__(mod)
            info[f"v_{mod}"] = getattr(m, "__version__", "?")
        except Exception:  # noqa: BLE001
            info[f"v_{mod}"] = None
    try:
        import torch

        info["cuda_available"] = torch.cuda.is_available()
        info["cuda"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version() if torch.cuda.is_available() else None
        info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:  # noqa: BLE001
        pass
    if shutil.which("nvidia-smi"):
        info["nvidia_smi"] = _cmd(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used",
                                   "--format=csv,noheader"])
    try:
        with open("/proc/meminfo") as fh:
            info["mem_total_kb"] = int(fh.readline().split()[1])
    except OSError:
        pass
    du = shutil.disk_usage(str(work_dir().anchor if not on_kaggle() else "/kaggle/working"))
    info["disk_free_gb_working"] = round(du.free / 1e9, 1)
    return info


def write_env_txt(path: Path, extra: dict | None = None) -> dict:
    info = collect_env()
    info.update(extra or {})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(f"{k}: {v}" for k, v in sorted(info.items())) + "\n", encoding="utf-8")
    return info


def gpu_report(require: str | None = "T4", min_free_gb: float = 14.0) -> dict:
    """Describe GPUs; `ok` is False (with a reason) unless every visible GPU matches `require` with enough free VRAM."""
    import torch

    rep = {"ok": False, "n": 0, "gpus": []}
    if not torch.cuda.is_available():
        rep["reason"] = "no CUDA device"
        return rep
    rep["n"] = torch.cuda.device_count()
    for i in range(rep["n"]):
        free, total = torch.cuda.mem_get_info(i)
        rep["gpus"].append({"index": i, "name": torch.cuda.get_device_name(i), "free_gb": round(free / 1e9, 2),
                            "total_gb": round(total / 1e9, 2)})
    bad = [g for g in rep["gpus"] if (require and require not in g["name"]) or g["free_gb"] < min_free_gb]
    rep["ok"] = not bad
    if bad:
        rep["reason"] = f"GPU check failed: {bad}"
    return rep


# ======================================================================
# Persistent, resumable pipeline state.
#
# Everything lives under <work>/plasmolite_state/ (on Kaggle <work> = /kaggle/working, which becomes the version's
# output). A ledger per scope records each stage's status and configuration key:
#
#     plasmolite_state/<scope>/ledger.json   {"stages": {name: {status, key, attempts, t_start, t_end, info}}}
#
# Rules: a stage whose status is "done" with the same key is skipped; "partial" resumes; "failed" retries. On start,
# `restore()` copies the newest ledger-bearing copy of every scope found under the attached inputs (a previous version
# of this notebook, or any dataset holding a plasmolite_state folder) into the working directory, skipping files that
# are already present with the same size. Kaggle only lets the latest *successful* version be attached, so stages stop
# themselves before the session limit and the notebook always finishes cleanly.
# ======================================================================

STATE_DIR = "plasmolite_state"


class Ledger:
    def __init__(self, scope_dir: Path) -> None:
        self.dir = Path(scope_dir)
        self.path = self.dir / "ledger.json"
        self.data = read_json(self.path, default=None) or {"version": 1, "stages": {}, "created_at": time.time()}

    def save(self) -> None:
        self.data["updated_at"] = time.time()
        atomic_write_json(self.path, self.data)

    def get(self, stage: str) -> dict:
        return self.data["stages"].get(stage, {})

    def is_done(self, stage: str, key: str) -> bool:
        s = self.get(stage)
        return s.get("status") == "done" and s.get("key") == key

    def _set(self, stage: str, **kw) -> None:
        s = self.data["stages"].setdefault(stage, {"attempts": 0})
        s.update(kw)
        self.save()

    def start(self, stage: str, key: str) -> None:
        s = self.get(stage)
        self._set(stage, status="running", key=key, t_start=time.time(), attempts=s.get("attempts", 0) + 1)

    def finish(self, stage: str, key: str, status: str, info: dict | None = None) -> None:
        self._set(stage, status=status, key=key, t_end=time.time(), info=info or {})


def run_stage(ledger: Ledger, stage: str, key: str, fn: Callable[[], object], reraise: bool = False) -> str:
    """Run fn unless already done with this key. fn returns "done"/"partial"/None(=done) or (status, info)."""
    if ledger.is_done(stage, key):
        log(f"[{ledger.dir.name}] {stage}: already done (key {key}) - skipped")
        return "skipped"
    prev = ledger.get(stage)
    if prev.get("status") == "done" and prev.get("key") != key:
        log(f"[{ledger.dir.name}] {stage}: configuration changed ({prev.get('key')} -> {key}); re-running")
    ledger.start(stage, key)
    t0 = time.time()
    try:
        res = fn()
        status, info = (res if isinstance(res, tuple) else (res or "done", {}))
        info = {**(info or {}), "seconds": round(time.time() - t0, 1)}
        ledger.finish(stage, key, status, info)
        log(f"[{ledger.dir.name}] {stage}: {status} in {info['seconds']:.0f}s")
        return status
    except Exception as exc:  # noqa: BLE001 - recorded, and the notebook keeps going to save outputs
        tb = traceback.format_exc()
        ledger.finish(stage, key, "failed", {"error": f"{type(exc).__name__}: {exc}", "traceback": tb[-4000:],
                                             "seconds": round(time.time() - t0, 1)})
        log(f"[{ledger.dir.name}] {stage}: FAILED: {type(exc).__name__}: {exc}")
        if reraise:
            raise
        return "failed"


def _walk_state_dirs(root: Path, max_depth: int = 6):
    """Yield <...>/plasmolite_state directories under root without descending into them."""
    stack = [(Path(root), 0)]
    while stack:
        d, depth = stack.pop()
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        for e in entries:
            if not e.is_dir(follow_symlinks=False):
                continue
            p = Path(e.path)
            if e.name == STATE_DIR:
                yield p
            elif depth < max_depth and not e.name.startswith("."):
                stack.append((p, depth + 1))


def find_scopes(input_roots: list[Path]) -> dict[str, list[Path]]:
    """scope (relative path, e.g. 'data/v1' or 'runs/E10__pooled__s0') -> candidate dirs, newest first."""
    found: dict[str, list[tuple[float, Path]]] = {}
    for root in input_roots:
        if not Path(root).exists():
            continue
        for sd in _walk_state_dirs(Path(root)):
            for led in sd.rglob("ledger.json"):
                scope = led.parent.relative_to(sd).as_posix()
                while scope.startswith(STATE_DIR + "/"):  # an uploaded archive may nest plasmolite_state once more
                    scope = scope[len(STATE_DIR) + 1:]
                upd = (read_json(led, default={}) or {}).get("updated_at", 0.0)
                found.setdefault(scope, []).append((upd, led.parent))
    return {k: [p for _, p in sorted(v, key=lambda t: -t[0])] for k, v in found.items()}


def _copy_tree(src: Path, dst: Path) -> int:
    n = 0
    for p in src.rglob("*"):
        if p.is_dir():
            continue
        q = dst / p.relative_to(src)
        if q.exists() and q.stat().st_size == p.stat().st_size:
            continue
        q.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, q)
        n += 1
    return n


def restore(work_state: Path, input_roots: list[Path], scopes: list[str] | None = None,
            link_only: tuple[str, ...] = (), run_ids: set[str] | None = None) -> dict[str, str]:
    """Bring previous state into the working directory.

    Scopes listed in `link_only` (large, read-only caches) are not copied; their input path is returned instead.
    `run_ids`, when given, restores only those runs (scopes runs/<id>/...); other scopes are unaffected. Used when many
    outputs are attached for a few runs, so the 20 GB working directory is not filled with runs nobody needs.
    Returns {scope: "copied:<src>" | "linked:<src>" | "local"}.
    """
    work_state.mkdir(parents=True, exist_ok=True)
    out: dict[str, str] = {}
    for scope, cands in find_scopes(input_roots).items():
        if scopes is not None and scope not in scopes:
            continue
        parts = scope.split("/")
        if run_ids is not None and parts[0] == "runs" and (len(parts) < 2 or parts[1] not in run_ids):
            continue
        src = cands[0]
        local = work_state / scope
        local_upd = (read_json(local / "ledger.json", default={}) or {}).get("updated_at", -1.0)
        src_upd = (read_json(src / "ledger.json", default={}) or {}).get("updated_at", 0.0)
        if any(scope == s or scope.startswith(s + "/") for s in link_only):
            out[scope] = f"linked:{src}"
            continue
        if local_upd >= src_upd:
            out[scope] = "local"
            continue
        n = _copy_tree(src, local)
        out[scope] = f"copied:{src} ({n} files)"
        log(f"restore: {scope} <- {src} ({n} files)")
    return out


def locate(scope: str, work_state: Path, input_roots: list[Path]) -> Path | None:
    """Directory holding a completed scope: local working copy first, then attached inputs (read-only)."""
    local = work_state / scope
    if (local / "ledger.json").exists():
        return local
    cands = find_scopes(input_roots).get(scope, [])
    return cands[0] if cands else None
