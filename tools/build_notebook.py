"""Build the standalone Kaggle notebook from src/plasmolite + configs/pipeline.yaml (single source of truth).

    python tools/build_notebook.py                         # -> kaggle/plasmolite_pipeline/{notebook, metadata}
    python tools/build_notebook.py --accelerator cpu       # data-preparation run (no GPU quota)
    python tools/build_notebook.py --check                 # build, then execute the notebook locally (SYNTHETIC)

The notebook embeds every module as a %%writefile cell (readable and editable on Kaggle), then runs the pipeline
section by section. Edit the repository, not the generated notebook, and rebuild.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "plasmolite"
DEFAULT_OUT = ROOT / "kaggle" / "plasmolite_pipeline"
NB_NAME = "plasmolite_pipeline.ipynb"
SRC_DIR = "plasmolite_src"  # relative to the notebook's working directory (/kaggle/working on Kaggle)


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")}


def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              timeout=10).stdout.strip() or "nogit"
    except Exception:  # noqa: BLE001
        return "nogit"


def build(mode: str, out_dir: Path, slug: str, user: str, accelerator: str, kernel_sources: list[str],
          internet: bool, budget_h: float | None = None, stages: str = "data,sudan,train,report",
          only: list[str] | None = None, run_ids: list[str] | None = None,
          dataset_sources: list[str] | None = None) -> Path:
    st = {x.strip() for x in stages.split(",") if x.strip()}
    unknown = st - {"data", "sudan", "train", "report", "ucl", "external"}
    if unknown:
        raise ValueError(f"unknown stages {sorted(unknown)}")
    flags = tuple(k in st for k in ("data", "sudan", "train", "report"))
    ext_flags = ("ucl" in st, "external" in st)
    if ext_flags[1] and not run_ids:
        raise ValueError("the external stage evaluates listed finished runs only: give --run-ids")
    cfg_text = (ROOT / "configs" / "pipeline.yaml").read_text(encoding="utf-8")
    if '"""' in cfg_text:
        raise ValueError("pipeline.yaml must not contain triple double-quotes")
    import yaml

    cfg = yaml.safe_load(cfg_text)
    modules = sorted(p for p in SRC.rglob("*.py") if "__pycache__" not in p.parts)
    from plasmolite.utils import sha256_bytes

    src_hash = sha256_bytes(b"".join(p.read_bytes() for p in modules))[:12]
    dsets = list(cfg["data"]["kaggle_datasets"]) + [d for d in (dataset_sources or [])
                                                    if d not in cfg["data"]["kaggle_datasets"]]
    cells = [md(f"""
# PlasmoLite: offline, phone-first malaria thick-smear assistant — full research pipeline (standalone)

**Research prototype — not a medical device. No clinical claims.** Generated from the repository
(`tools/build_notebook.py`, source hash `{src_hash}`, git `{git_sha()}`); edit the repository and rebuild rather than
editing this notebook.

**What this notebook does, end to end (every stage is resumable):**
1. Finds the attached Kaggle datasets, harmonises them (EXIF frame, field-of-view crop, scale normalisation), builds a
   sharded image cache, makes leakage-checked group splits (pooled + leave-one-site-out) and an audit with label overlays.
2. Streams the external **NLM Malaria Screener Sudan** set (2 hospitals, 190 patients, expert counts; evaluation only).
3. Trains our **from-scratch** HeatNet point detectors, the scratch-vs-ImageNet init ablation, and the **pretrained
   baselines** (YOLO26n — AGPL, baseline only; RF-DETR-N — Apache-2.0), two runs in parallel on the T4 x2.
4. Evaluates with validation-fitted, frozen analysis: object AP/F1, field and patient sensitivity/specificity with
   95% CIs, density agreement, species, calibration, abstention (risk–coverage), robustness, commissioning, int8 export.
5. Writes comparison tables/figures to `plasmolite_state/report/`.

**How to run on Kaggle**
- Settings: *Accelerator* **GPU T4 x2** (or **None** for the data-only first run, which costs no GPU quota);
  *Internet* **On** (Sudan streaming, pip installs for baselines, ImageNet weights); *Persistence* not needed.
- Inputs (*Add Input*): {', '.join(f'`{d}`' for d in dsets)}.
- Use **Save Version → Save & Run All** (background run, up to 12 h). The pipeline stops itself before the limit.
- **Resume / continue:** add this notebook's latest output as an input (*Add Input → Your Work → this notebook*) and
  run again. Finished stages, epochs and runs are skipped; training continues from the last checkpoint.
"""),
             code(f"""
# ---- user settings ----------------------------------------------------------------------------------------------
MODE = "{mode}"            # "full" | "smoke" (4-min GPU runs: VRAM, speed, projected hours) | "mini" (every stage of
                           # every run on a tiny subset: end-to-end check) | "synthetic" (no data)
ONLY_EXPERIMENTS = {only!r}    # e.g. ["E1_heatnet_s", "B1_yolo26n"]; None = every enabled experiment in the config
RUN_IDS = {run_ids!r}    # exact run ids, e.g. ["E1_heatnet_s__pooled__s0"]; None = every planned run
RUN_DATA, RUN_SUDAN, RUN_TRAIN, RUN_REPORT = {flags[0]}, {flags[1]}, {flags[2]}, {flags[3]}
RUN_UCL, RUN_EXTERNAL = {ext_flags[0]}, {ext_flags[1]}    # UCL ingest (CPU) / evaluate listed finished runs on it
SESSION_BUDGET_H = {budget_h!r}    # None = config value (11.3 h); keep below the push --timeout
"""),
             code(f'CONFIG_YAML = r"""\n{cfg_text}"""'),
             md(f"## Source code\nThe `plasmolite` package ({len(modules)} modules) is written to `{SRC_DIR}/` below."),
             code("import os\n" + "\n".join(f"os.makedirs({json.dumps(d)}, exist_ok=True)" for d in sorted(
                 {f"{SRC_DIR}/" + m.parent.relative_to(SRC.parent).as_posix() for m in modules})))]
    for m in modules:
        rel = m.relative_to(SRC.parent).as_posix()
        body = m.read_text(encoding="utf-8")
        if not body.strip():  # IPython rejects an empty %%writefile body (UsageError) -> keep a marker comment
            body = "# package marker (intentionally empty module)\n"
        cells.append(code(f"%%writefile {SRC_DIR}/{rel}\n{body}"))
    cells += [
        md("## 0. Setup: environment, GPU check, restore previous state from attached inputs"),
        code(f"""
import sys, yaml
sys.path.insert(0, os.path.abspath("{SRC_DIR}"))
from plasmolite.pipeline import notebook as nb
CFG = yaml.safe_load(CONFIG_YAML)
if SESSION_BUDGET_H:
    CFG["runtime"]["session_budget_h"] = float(SESSION_BUDGET_H)
if RUN_IDS:
    CFG["runtime"]["run_ids"] = list(RUN_IDS)
if RUN_EXTERNAL and not (RUN_DATA or RUN_TRAIN):
    CFG["runtime"]["restore_listed_runs_only"] = True   # copy only the listed runs (and cascade parents)
SESSION = nb.setup(CFG, mode=MODE)
"""),
        md("## 1. Data: locate datasets, harmonise, cache, leakage-checked splits, audit"),
        code("""
DATA = nb.data() if RUN_DATA else None
try:  # show a few label overlays from the audit (visual check of label frames and scale)
    from pathlib import Path
    from IPython.display import Image as _Img, display
    _dir = Path(DATA["dir"]) if DATA and DATA.get("dir") else nb._S["state"] / f"data/{nb._S['cfg']['data']['version']}"
    for _p in sorted((_dir / "audit" / "overlays").glob("*.jpg"))[:6]:
        print(_p.name); display(_Img(filename=str(_p), width=420))
except Exception as _e:
    print("overlay preview skipped:", _e)
"""),
        md("## 2. External evaluation set: NLM Malaria Screener Sudan (streamed; evaluation only)"),
        code("SUDAN = nb.sudan() if RUN_SUDAN else None"),
        md("## 2b. External evaluation set: UCL thick films (CC BY-NC-SA 4.0; streamed; evaluation only)"),
        code("UCL = nb.ucl() if RUN_UCL else None\nprint(UCL)"),
        md("## 3. Run plan (experiment × split × seed) and status"),
        code("""
for r in nb.plan(ONLY_EXPERIMENTS):
    print(f"{r['run_id']:45s} kind={r['kind']:8s} status={r['_status']}")
"""),
        md("## 4. Train and evaluate: from scratch, init ablation, pretrained baselines (two T4s in parallel)"),
        code("TRAIN = nb.train_and_evaluate(ONLY_EXPERIMENTS) if RUN_TRAIN else None\nprint(TRAIN)"),
        md("## 4b. External-only evaluation of finished runs on the UCL set (frozen analyses; nothing is trained)"),
        code('EXTERNAL = nb.external_evaluate("ucl", ONLY_EXPERIMENTS) if RUN_EXTERNAL else None\nprint(EXTERNAL)'),
        md("## 5. Comparison report (tables and figures generated from run outputs only)"),
        code("REPORT = nb.report() if RUN_REPORT else None"),
        md("## 6. Summary and next step"),
        code("nb.summary()"),
    ]
    for i, c in enumerate(cells):  # nbformat >= 4.5 cell ids (missing ids will become a hard error)
        c["id"] = f"cell-{i:03d}"
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / NB_NAME
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": f"{user}/{slug}", "title": slug, "code_file": NB_NAME, "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": accelerator == "gpu", "enable_tpu": False, "enable_internet": internet,
            "dataset_sources": dsets, "competition_sources": [], "kernel_sources": kernel_sources, "model_sources": []}
    if accelerator == "gpu":
        meta["machine_shape"] = "NvidiaTeslaT4"
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"notebook: {path} ({len(cells)} cells, {path.stat().st_size / 1e3:.0f} kB); metadata: {meta['id']} "
          f"gpu={meta['enable_gpu']} internet={internet} kernel_sources={kernel_sources}")
    return path


def notebook_to_script(nb_path: Path) -> str:
    """Execute-able script equivalent of the notebook (handles %%writefile; drops IPython display)."""
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = []
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        src = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
        if src.startswith("%%writefile "):
            first, _, body = src.partition("\n")
            if not body.strip():
                raise ValueError(f"empty %%writefile body (IPython UsageError on Kaggle): {first}")
            path = first.split(" ", 1)[1].strip()
            src = (f"os.makedirs(os.path.dirname({path!r}), exist_ok=True)\n"
                   f"open({path!r}, 'w', encoding='utf-8').write({body!r})")
        cells.append(src)
    # cells run only under the main guard: Windows "spawn" workers re-import the main module
    return ("import os, sys\nCELLS = " + repr(cells) + "\n\nif __name__ == '__main__':\n"
            "    _g = {'__name__': '__notebook__', 'os': os, 'sys': sys}\n"
            "    for _i, _c in enumerate(CELLS):\n"
            "        exec(compile(_c, f'<cell {_i}>', 'exec'), _g)\n")


def check_ipython(nb_path: Path) -> int:
    """Execute the notebook in a real IPython kernel (as papermill does on Kaggle), switched to SYNTHETIC mode."""
    import nbclient
    import nbformat

    nb = nbformat.read(str(nb_path), as_version=4)
    for c in nb.cells:
        if c.cell_type == "code" and "# ---- user settings" in c.source:
            c.source = re.sub(r'MODE = "\w+"', 'MODE = "synthetic"', c.source)
            c.source = re.sub(r"RUN_DATA, RUN_SUDAN, RUN_TRAIN, RUN_REPORT = .*",
                              "RUN_DATA, RUN_SUDAN, RUN_TRAIN, RUN_REPORT = True, True, True, True", c.source)
    (ROOT / ".scratch").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(ROOT / ".scratch")) as td:
        os.environ["PLASMOLITE_WORK"] = str(Path(td) / "work")
        client = nbclient.NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": td}})
        try:
            client.execute()
        except nbclient.exceptions.CellExecutionError as exc:
            print(str(exc)[-4000:])
            return 1
        tail = [o.get("text", "") for c in nb.cells[-4:] if c.cell_type == "code" for o in c.get("outputs", [])]
        print("".join(tail)[-3000:])
        print(f"IPython execution OK: {sum(c.cell_type == 'code' for c in nb.cells)} code cells")
        return 0


def check(nb_path: Path) -> int:
    try:
        import ipykernel  # noqa: F401
        import nbclient  # noqa: F401
    except ImportError:
        print("nbclient/ipykernel not installed: falling back to the plain-Python check (does not validate magics)")
    else:
        return check_ipython(nb_path)
    script = notebook_to_script(nb_path)
    (ROOT / ".scratch").mkdir(exist_ok=True)
    for m in ("full", "smoke", "mini"):
        script = script.replace(f'MODE = "{m}"', 'MODE = "synthetic"')
    with tempfile.TemporaryDirectory(dir=str(ROOT / ".scratch")) as td:
        (Path(td) / "run_notebook.py").write_text(script, encoding="utf-8")
        env = {**os.environ, "PLASMOLITE_WORK": str(Path(td) / "work")}
        r = subprocess.run([sys.executable, "-W", "ignore::DeprecationWarning", "run_notebook.py"], cwd=td, env=env,
                           capture_output=True, text=True, timeout=1800)
        print(r.stdout[-6000:])
        if r.returncode:
            print(r.stderr[-6000:])
        return r.returncode


def main() -> int:
    sys.path.insert(0, str(ROOT / "src"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="full", choices=["full", "smoke", "mini", "synthetic"])
    ap.add_argument("--accelerator", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--slug", default="plasmolite-pipeline")
    ap.add_argument("--user", default=os.environ.get("KAGGLE_USERNAME", ""))
    ap.add_argument("--kernel-source", action="append", default=[], help="owner/slug of outputs to attach")
    ap.add_argument("--dataset-source", action="append", default=[], help="extra owner/slug datasets to attach")
    ap.add_argument("--no-internet", action="store_true")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--check", action="store_true", help="execute the built notebook locally on SYNTHETIC data")
    ap.add_argument("--budget-h", type=float, default=None, help="session budget written into the settings cell")
    ap.add_argument("--stages", default="data,sudan,train,report",
                    help="comma list of data,sudan,train,report,ucl,external")
    ap.add_argument("--only", default="", help="comma list of experiment ids (default: all enabled)")
    ap.add_argument("--run-ids", default="", help="comma list of exact run ids (default: every planned run)")
    a = ap.parse_args()
    user = a.user or _kaggle_user()
    only = [x for x in a.only.split(",") if x] or None
    run_ids = [x for x in a.run_ids.split(",") if x] or None
    path = build(a.mode, Path(a.out), a.slug, user, a.accelerator, a.kernel_source, not a.no_internet, a.budget_h,
                 a.stages, only, run_ids, a.dataset_source)
    return check(path) if a.check else 0


def _kaggle_user() -> str:
    p = Path.home() / ".kaggle" / "kaggle.json"
    if p.exists():
        return json.loads(p.read_text())["username"]  # username only; the key is never read here
    return "YOUR_KAGGLE_USERNAME"


if __name__ == "__main__":
    sys.exit(main())
