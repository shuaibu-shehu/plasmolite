"""Reproduce all tables, figures and numbers from the pipeline outputs in results/kaggle/ (CPU only).

    python tools/reproduce.py            # or: make reproduce

Runs every analysis in dependency order and writes results/tables/. Nothing is retrained and no test set is
re-predicted. docs/REPRODUCING.md explains how to produce the outputs this script reads.
"""

from __future__ import annotations

import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plasmolite.report.tables import collect_runs, discover_states
from plasmolite.utils import find_run

SEEDS = (0, 1, 2)

# Step 1: decision threshold re-estimated from local negative control patients at the Sudan hospitals
COMMISSIONED = (
    *(f"{exp}__{split}__s{s}" for exp in ("E1_heatnet_s", "B1_yolo26n") for split in ("pooled", "loso_GH") for s in SEEDS),
    "B1_yolo26n__loso_BD__s0", "B1_yolo26n__loso_UG__s0", "B2_rfdetr_nano__pooled__s0", "E2_heatnet_xs__pooled__s0",
    "A1_mnv4_scratch__pooled__s0", "A2_mnv4_imagenet__pooled__s0", "ABL_no_white_balance__pooled__s0",
    "ABL_no_stain_colour__pooled__s0",
)
# Step 2: paired difference in parasite AP, A minus B, on the pooled test split (every seed)
PAIRED = (("E1_heatnet_s", "B1_yolo26n"), ("E1_heatnet_s", "B2_rfdetr_nano"),
          ("C1_cascade_s", "E1_heatnet_s"), ("C1_cascade_s", "B1_yolo26n"))
# Step 3: calibration-method and quality-gate variants
ABLATED = (*(f"E1_heatnet_s__pooled__s{s}" for s in SEEDS), "B1_yolo26n__pooled__s0")
# Step 4: training with and without the Ghana source:
# label -> (experiment, seeds also reported on their own, output folder)
WITHOUT_GHANA = {
    "E1": ("E1_heatnet_s", "1,2", "heatnet_s_yolo26n"),
    "B1": ("B1_yolo26n", "1,2", "heatnet_s_yolo26n"),
    "A1": ("A1_mnv4_scratch", "0,1,2", "mnv4_rfdetr"),
    "A2": ("A2_mnv4_imagenet", "0,1,2", "mnv4_rfdetr"),
    "B2": ("B2_rfdetr_nano", "1,2", "mnv4_rfdetr"),
}
# Step 5: analyses that need no arguments beyond the pulled outputs, in this order
ANALYSES = (["tools/external_analysis.py", "sudan"], ["tools/external_analysis.py", "bangladesh"], ["tools/ucl_analysis.py"],
            ["tools/score_gap.py", "SPLIT=val"], ["tools/score_gap.py", "SPLIT=test"],
            ["tools/external_analysis.py", "size-auroc"])


def run(*args: str) -> None:
    print("\n+ python " + " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def locate(run_ids: list[str], *needs: str) -> dict[str, Path]:
    """The copy of each run that the tables use (the most complete one), provided it holds the files in `needs`."""
    rows, _ = collect_runs(discover_states(ROOT))
    used = {r["run"]["run_id"]: Path(r["dir"]) for r in rows}
    out = {}
    for rid in run_ids:
        d = used.get(rid)
        out[rid] = d if d and all((d / n).exists() for n in needs) else find_run(ROOT, rid, *needs)
    return out


def per_state(command: str, run_ids: list[str], *needs: str) -> None:
    """Run an analysis that works on one session state at a time, once for each state that holds some of the runs."""
    states: dict[Path, list[str]] = defaultdict(list)
    for rid, d in locate(run_ids, *needs).items():
        states[d.parents[1]].append(rid)
    for state, ids in sorted(states.items()):
        run("tools/run_analysis.py", command, f"STATE={state}", f"RUNS={','.join(ids)}")


def main() -> int:
    per_state("commission", list(COMMISSIONED), "pred_sudan.npz", "analysis.json")

    for seed in SEEDS:
        for a, b in PAIRED:
            ids = [f"{a}__pooled__s{seed}", f"{b}__pooled__s{seed}"]
            dirs = locate(ids, "pred_test.npz", "analysis.json")
            run("tools/run_analysis.py", "compare", f"A={dirs[ids[0]]}", f"B={dirs[ids[1]]}")

    per_state("ablate", list(ABLATED), "pred_val.npz", "pred_test.npz")

    for label, (exp, confirm, folder) in WITHOUT_GHANA.items():
        pooled = locate([f"{exp}__pooled__s{s}" for s in SEEDS], "units_sudan.json")
        nogh = locate([f"{exp}__loso_GH__s{s}" for s in SEEDS], "units_sudan.json")
        run("tools/external_analysis.py", "without-ghana", f"MODEL={label}", f"CONFIRM={confirm}",
            "POOLED=" + ",".join(map(str, pooled.values())), "NOGH=" + ",".join(map(str, nogh.values())),
            f"REPORT={ROOT / 'results' / 'without_ghana' / folder}")

    for args in ANALYSES:
        run(*args)

    run("tools/tasks.py", "tables")
    return 0


if __name__ == "__main__":
    sys.exit(main())
