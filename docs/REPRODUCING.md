# Reproducing the results

Data preparation, training and evaluation run on Kaggle. Everything after that (statistics, tables, figures) runs on
your own computer, on the CPU, with one command.

| Step | Where | Cost |
|---|---|---|
| 1. Install | your computer | |
| 2. Prepare the data | Kaggle, CPU | a few hours, no GPU quota |
| 3. Train and evaluate | Kaggle, T4 GPU | about 150 GPU-hours for the full study |
| 4. Evaluate on the UCL set | Kaggle, T4 GPU | a few hours |
| 5. Download and reproduce | your computer, CPU | about an hour |
| 6. Phone benchmark (optional) | an Android phone | |

## 1. Install

You need Python 3.10 or newer and a phone-verified Kaggle account (required for GPUs and internet access in
notebooks). Save your Kaggle API token as `~/.kaggle/kaggle.json`.

```bash
make setup        # creates .venv with all dependencies and the Kaggle CLI
make check        # lint and tests
make smoke        # optional: the whole pipeline on synthetic data, on the CPU
```

Without `make`, use `python tools/tasks.py <target>`. The commands below assume the virtual environment is active.

Each Kaggle job is one self-contained notebook, built from this repository by `tools/build_notebook.py` and pushed with
the Kaggle CLI. In the commands below, replace `<you>` with your Kaggle user name.

## 2. Prepare the data

Three CPU kernels. The [datasets](#datasets) are attached or streamed automatically.

```bash
# training sources: harmonise, cache, split, audit
python tools/build_notebook.py --accelerator cpu --stages data --budget-h 3 \
    --slug plasmolite-data --out kaggle/data
kaggle kernels push -p kaggle/data -t 10800

# external test set: the two Sudan hospitals
python tools/build_notebook.py --accelerator cpu --stages sudan --budget-h 2 \
    --slug plasmolite-sudan --out kaggle/sudan
kaggle kernels push -p kaggle/sudan -t 7200

# external test set: UCL thick films (streams about 280 GB; non-commercial licence)
python tools/build_notebook.py --accelerator cpu --stages ucl --budget-h 11 \
    --slug plasmolite-ucl --out kaggle/ucl
kaggle kernels push -p kaggle/ucl -t 43000
```

The data kernel stops by itself if labels fall outside the microscope field of view. Check that its split hashes match
those in [`data/MANIFEST.json`](../data/MANIFEST.json).

## 3. Train and evaluate

[`configs/pipeline.yaml`](../configs/pipeline.yaml) defines every experiment. A run ID reads
`<experiment>__<split>__s<seed>`, where the split is `pooled` (all three training sources) or `loso_BD`, `loso_UG`,
`loso_GH` (that source left out). To list all 68 runs:

```bash
python -c "import sys; sys.path.insert(0, 'src')
from plasmolite.pipeline.config import load_config, expand_runs
print('\n'.join(r['run_id'] for r in expand_runs(load_config('configs/pipeline.yaml'))))"
```

First check the whole pipeline on a tiny subset (about 10 minutes of GPU time):

```bash
python tools/build_notebook.py --mode mini --budget-h 1.2 --slug plasmolite-mini --out kaggle/mini \
    --kernel-source <you>/plasmolite-data --kernel-source <you>/plasmolite-sudan
kaggle kernels push -p kaggle/mini -t 4750 --accelerator NvidiaTeslaT4
```

Then train in sessions of up to 12 hours, naming the runs for each. A session has two T4s and trains one run on each.

```bash
python tools/build_notebook.py --budget-h 11 --slug plasmolite-train-1 --out kaggle/train-1 \
    --kernel-source <you>/plasmolite-data --kernel-source <you>/plasmolite-sudan \
    --run-ids E1_heatnet_s__pooled__s0,E1_heatnet_s__pooled__s1,E1_heatnet_s__pooled__s2,B1_yolo26n__pooled__s0
kaggle kernels push -p kaggle/train-1 -t 43000 --accelerator NvidiaTeslaT4
```

- **Unfinished runs resume.** Training checkpoints regularly and stops cleanly before the session limit. To continue,
  push a new kernel (new slug) with the same `--run-ids` and add `--kernel-source <you>/<previous kernel>`.
- **Second-stage runs** (`C1_...`) need the HeatNet run of the same split and seed: list it in the same session, or
  attach the kernel that trained it.
- **RF-DETR-N** (`B2_...`) is by far the slowest model and may need several sessions.

## 4. Evaluate on the UCL set

This applies the finished models, unchanged, to the UCL set. Attach the UCL data kernel and every training kernel that
holds one of these runs:

```bash
IDS=$(printf '%s,' {E1_heatnet_s,C1_cascade_s,A1_mnv4_scratch,A2_mnv4_imagenet,B1_yolo26n,B2_rfdetr_nano}__{pooled,loso_GH}__s{0,1,2} ABL_scale050__pooled__s{0,1,2})
python tools/build_notebook.py --stages external --budget-h 11 --slug plasmolite-ucl-eval --out kaggle/ucl-eval \
    --kernel-source <you>/plasmolite-ucl --kernel-source <you>/plasmolite-train-1 \
    --run-ids "${IDS%,}"
kaggle kernels push -p kaggle/ucl-eval -t 43000 --accelerator NvidiaTeslaT4
```

## 5. Download and reproduce

Download the output of every kernel into `results/kaggle/`, then run all analyses:

```bash
for k in plasmolite-data plasmolite-sudan plasmolite-ucl plasmolite-train-1 plasmolite-ucl-eval; do   # add every kernel
    make kaggle-pull RUN=<you>/$k
done
make reproduce
```

`make reproduce` re-estimates local thresholds, runs the paired comparisons, the ablations and each external analysis.
It takes about an hour on a laptop and loads large prediction files, so close other memory-hungry programs first.
It writes:

| Output | Contents |
|---|---|
| `results/tables/numbers.tex` | Every reported number, as LaTeX macros |
| `results/tables/tab_*.tex`, `fig_*.pdf` | The tables and figures |
| `results/tables/MANIFEST.json` | Which runs were used, and which were excluded and why |
| `results/diagnostics/*.md` | Each analysis as a readable table |

### How close to expect

- The data splits and all statistics are seeded, so the same model outputs give the same numbers. The one exception:
  thresholds re-estimated from two or four local control patients can differ from the published ones by less than
  0.5 percentage points.
- GPU training is not bit-for-bit deterministic, so retrained models give slightly different numbers.
- Totals of GPU time are not generated here.

## 6. Phone benchmark (optional)

Needs an Android phone with USB debugging, `adb` and the Android NDK. It uses the exported model of
`E1_heatnet_s__pooled__s0` and a few cached fields, which are not part of the default download:

```bash
python tools/tasks.py kaggle-pull RUN=<you>/plasmolite-train-1 PATTERN='export/'
python tools/tasks.py kaggle-pull RUN=<you>/plasmolite-data PATTERN='cache/shards/'      # a few GB
make bench DEVICE=pixel9
```

Results go to `results/bench/<DEVICE>/`, and `make tables` adds them to the deployment table, which expects two phones
labelled `pixel9` and `spark20`.

## Datasets

All datasets are public. None is stored in this repository: the pipeline reads them on Kaggle, either from public
mirrors or by streaming them from their publisher. [`data/MANIFEST.json`](../data/MANIFEST.json) records counts,
checksums and known issues.

| Role | Dataset | How the pipeline gets it | Licence |
|---|---|---|---|
| Training | NLM thick smears, Bangladesh (*P. falciparum*, *P. vivax* and uninfected patients) | Kaggle [`prasannajagannath/nih-thick-blood-smear-dataset`](https://www.kaggle.com/datasets/prasannajagannath/nih-thick-blood-smear-dataset) | Creative Commons Attribution (version not stated) |
| Training | Lacuna Malaria Detection Challenge, Uganda | Kaggle [`rajsahu2004/lacuna-malaria-detection-dataset`](https://www.kaggle.com/datasets/rajsahu2004/lacuna-malaria-detection-dataset) | CC BY-SA 4.0 (Zindi rules; the mirror's own licence label differs) |
| Training | Lacuna Malaria Datasets, Ghana | Kaggle [`tandem03/lacuna-malaria-datasets`](https://www.kaggle.com/datasets/tandem03/lacuna-malaria-datasets) | CC BY 4.0 |
| External test | NLM Malaria Screener, two hospitals in Sudan | Streamed from NLM | NLM Data License Agreement; cite and add "Courtesy of the U.S. National Library of Medicine" |
| External test | UCL Giemsa-stained thick blood films | Streamed from the UCL Research Data Repository | **CC BY-NC-SA 4.0, non-commercial**; used for evaluation only |

### Citations

- **NLM Bangladesh:** Yang F. et al., "Deep learning for smartphone-based malaria parasite detection in thick blood
  smears", *IEEE JBHI* 24(5):1427–1438, 2020. Kassim Y.M. et al., "Diagnosing malaria patients with *Plasmodium
  falciparum* and *vivax* using deep learning for thick smear images", *Diagnostics* 11(11):1994, 2021,
  [doi:10.3390/diagnostics11111994](https://doi.org/10.3390/diagnostics11111994).
- **Uganda:** Nakasi R. et al., *Data in Brief* 58, 2025, [doi:10.1016/j.dib.2024.111190](https://doi.org/10.1016/j.dib.2024.111190).
- **Ghana:** Makerere AI Lab, Lacuna Malaria Datasets, Harvard Dataverse, 2023,
  [doi:10.7910/DVN/VEADSE](https://doi.org/10.7910/DVN/VEADSE).
- **Sudan:** Yu H. et al., "Patient-level performance evaluation of a smartphone-based malaria diagnostic application",
  *Malaria Journal*, 2023, [doi:10.1186/s12936-023-04446-0](https://doi.org/10.1186/s12936-023-04446-0).
- **UCL:** Manescu P. et al., Giemsa Stained Thick Blood Films for Clinical Microscopy Malaria Diagnosis with Deep Neural
  Networks Dataset, UCL Research Data Repository, 2020, [doi:10.5522/04/12173568.v1](https://doi.org/10.5522/04/12173568.v1).

### Splits

Splits are made by patient, or by device and capture day where no patient identifier is published, never by image. They
are generated deterministically by the data-preparation step, and a test fails on any overlap. To check that you have
the same splits as ours, compare the hashes in your `SPLITS_INDEX.json` with `data_build.split_hashes` in
[`data/MANIFEST.json`](../data/MANIFEST.json).
