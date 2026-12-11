# PlasmoLite

**Offline detection of malaria parasites in thick blood smears photographed with a smartphone.** This repository holds
the code to reproduce our study. Research prototype, not a medical device.

![Overview of PlasmoLite](docs/figures/overview.png)

PlasmoLite finds parasites and white blood cells in microscope fields photographed through the eyepiece, estimates the
parasite density, and calls a patient positive or negative or refers them to an expert. Its detector, HeatNet-S, is a
0.36 M-parameter network trained from scratch that runs on the phone without a network connection. We compare it with
two pretrained detectors, YOLO26n and RF-DETR-N, in settings that played no part in training: two hospitals in Sudan, a
training source held out, and a dataset taken with a microscope camera.

## Quick start

```bash
make setup      # virtual environment and dependencies (Python 3.10+)
make check      # lint and tests
make smoke      # the whole pipeline on synthetic data, CPU only
```

Without `make`, use `python tools/tasks.py <target>`.

## Reproduce the results

1. Prepare the public datasets and train on Kaggle (T4 GPU).
2. Download the outputs into `results/`.
3. Run `make reproduce` to rebuild every table, figure and number.

The step-by-step guide is in **[docs/REPRODUCING.md](docs/REPRODUCING.md)**.

## Repository layout

| Path | Contents |
|---|---|
| `src/plasmolite/` | Data preparation, models, training, evaluation, export and table generation |
| `configs/pipeline.yaml` | Every experiment and setting |
| `tools/` | Notebook builder, task runner, statistical analyses, phone benchmark |
| `tests/` | Tests, including one that fails on any overlap between data splits |
| `data/MANIFEST.json` | Dataset sources, licences and checksums (no images) |
| `docs/` | [Reproduction guide](docs/REPRODUCING.md), including the [datasets](docs/REPRODUCING.md#datasets) |

## Licence

Code: [Apache-2.0](LICENSE). The [datasets](docs/REPRODUCING.md#datasets) keep their own licences. The pretrained baselines are
installed only to reproduce the comparison; Ultralytics YOLO is AGPL-3.0.

The overview figure uses cropped images, with overlays added, from NLM Bangladesh (CC BY), Lacuna Uganda (CC BY-SA 4.0),
Lacuna Ghana (CC BY 4.0) and NLM Sudan (courtesy of the U.S. National Library of Medicine); it is shared under
CC BY-SA 4.0.

