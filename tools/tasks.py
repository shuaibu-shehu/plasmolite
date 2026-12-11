"""Task runner behind the Makefile (works on Windows without `make`): python tools/tasks.py <target> [KEY=VALUE ...]

Targets: setup check smoke notebook kaggle-run kaggle-status kaggle-pull quota reproduce tables bench
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv" / ("Scripts" if os.name == "nt" else "bin")
PY = str(VENV / ("python.exe" if os.name == "nt" else "python")) if VENV.exists() else sys.executable
KAGGLE = str(VENV / ("kaggle.exe" if os.name == "nt" else "kaggle")) if VENV.exists() else "kaggle"
KDIR = ROOT / "kaggle" / "plasmolite_pipeline"


def sh(*args: str, check: bool = True) -> int:
    print("+", " ".join(args), flush=True)
    return subprocess.run(list(args), cwd=ROOT, check=check).returncode


def user() -> str:
    return json.loads((Path.home() / ".kaggle" / "kaggle.json").read_text())["username"]


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 1
    target = argv[1]
    # `make` passes unset variables as empty strings (STEP=): drop them so that the defaults below apply
    kv = {k: v for k, v in (a.split("=", 1) for a in argv[2:] if "=" in a) if v}
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    os.environ.update(env)
    if target == "setup":
        sh(sys.executable, "-m", "venv", ".venv", check=False)
        return sh(PY, "-m", "pip", "install", "-e", ".[dev]", "kaggle==2.2.5", "six")
    if target == "check":
        sh(PY, "-m", "ruff", "check", "src", "tests", "tools")
        return sh(PY, "-m", "pytest", "-q", "-W", "ignore::DeprecationWarning", "--basetemp", ".scratch/pytest")
    if target == "smoke":
        return sh(PY, "tools/build_notebook.py", "--check", "--out", ".scratch/smoke", "--user", "local")
    if target == "notebook":
        args = ["tools/build_notebook.py", "--accelerator", kv.get("ACC", "gpu"), "--mode", kv.get("MODE", "full")]
        if kv.get("BUDGET"):
            args += ["--budget-h", kv["BUDGET"]]
        for src in filter(None, kv.get("SOURCES", "").split(",")):
            args += ["--kernel-source", src]
        return sh(PY, *args)
    if target == "kaggle-run":
        hours = float(kv.get("HOURS", "5"))
        acc = kv.get("ACC", "gpu")
        cmd = [KAGGLE, "kernels", "push", "-p", str(KDIR), "-t", str(int(hours * 3600 * 1.1))]
        if acc == "gpu":
            cmd += ["--accelerator", "NvidiaTeslaT4"]
        return sh(*cmd)
    if target == "kaggle-status":
        return sh(KAGGLE, "kernels", "status", kv.get("RUN", f"{user()}/plasmolite-pipeline"))
    if target == "kaggle-pull":
        run = kv.get("RUN", f"{user()}/plasmolite-pipeline")
        out = ROOT / "results" / "kaggle" / run.split("/")[-1]
        out.mkdir(parents=True, exist_ok=True)
        # everything `reproduce` reads: metrics and per-patient files, predictions, the data and external-set indexes
        pattern = kv.get("PATTERN", r"(metrics_|analysis|units_|pred_(val|test|sudan|pool|ucl)\.npz|cache/index\.jsonl|"
                                    r"cache/manifest\.json|verifier_train|report/|ledger|env\.txt|SUMMARY|session\.json|"
                                    r"history|export\.json|export\.log|train_summary|robustness|commissioning|"
                                    r"audit\.json|frame_qc|SPLITS_INDEX|splits/|issues|run\.json|RUN_DONE|results\.csv|"
                                    r"metrics\.csv|\.stats\.json|worker_gpu|\.log$)")
        return sh(KAGGLE, "kernels", "output", run, "-p", str(out), "--file-pattern", pattern)
    if target == "quota":
        return sh(KAGGLE, "quota")
    if target == "bench":  # phone benchmark over adb (tools/phone_bench.py); STEP=build|prepare|run|all
        args = [PY, "tools/phone_bench.py", kv.get("STEP", "all")]
        for k in ("DEVICE", "SERIAL", "RUN", "CACHE", "FIELDS", "VARIANTS", "EPS", "THREADS", "WARMUP", "RUNS", "COOL",
                  "KEEP", "NDK", "ADB"):
            if kv.get(k):
                args.append(f"{k}={kv[k]}")
        return sh(*args)
    if target == "reproduce":
        return sh(PY, "tools/reproduce.py")
    if target == "tables":  # LaTeX macros, tables and figures from every pulled state
        sys.path.insert(0, str(ROOT / "src"))
        from plasmolite.report.tables import GENERATED, build_tables

        man = build_tables(ROOT)
        print(f"tables: {len(man['runs_used'])} runs used, {len(man['runs_excluded'])} excluded, "
              f"{man['n_macros']} numbers, phones {man['bench_devices'] or 'none'} -> {GENERATED.as_posix()}/")
        return 0
    print(f"unknown target {target}\n{__doc__}")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
