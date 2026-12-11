"""Pipeline configuration: load, validate, expand experiments into runs, and compute stage keys."""

from __future__ import annotations

import copy

from plasmolite.utils import stable_hash


def load_config(path_or_dict) -> dict:
    if isinstance(path_or_dict, dict):
        return copy.deepcopy(path_or_dict)
    import yaml

    with open(path_or_dict, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def data_scope(cfg: dict) -> str:
    return f"data/{cfg['data']['version']}"


def data_key(cfg: dict) -> str:
    """Key of the prepared data. Includes the data version and `prep_rev` (bump when harmonisation, label mapping or
    grouping code changes) so that every run key changes with the data and stale runs are never reused."""
    d = cfg["data"]
    return stable_hash({k: d.get(k) for k in ("version", "prep_rev", "sources", "target_fov_px", "jpeg_quality",
                                              "group_mode", "splits")})


def seeds_for(e: dict, split: str) -> list:
    return e.get("seeds_by_split", {}).get(split, e.get("seeds", [0]))


def _make_run(cfg: dict, e: dict, split: str, seed) -> dict:
    seeds = seeds_for(e, split)
    run = {"run_id": f"{e['id']}__{split}__s{seed}", "exp": e["id"], "kind": e.get("kind", "heatnet"), "split": split,
           "seed": seed, "model": e.get("model", {}), "train": {**e.get("train", {}), "seed": seed},
           "export": bool(e.get("export", False)) and split == "pooled" and bool(seeds) and seed == seeds[0],
           "robustness": bool(e.get("robustness", False)) and split == "pooled",
           "needs_internet": bool(e.get("needs_internet", False)),
           "weights": e.get("weights"), "variant": e.get("variant"), "package": e.get("package")}
    extra = {}
    if run["kind"] == "cascade":
        # stage 2 on a frozen stage 1: the run of the parent experiment with the same split and seed. It inherits the
        # parent's input scale and white balance, and its key changes whenever the parent's does.
        pe = parent_experiment(cfg, e)
        if pe is None:
            raise ValueError(f"{e['id']}: parent experiment {e.get('parent')!r} not found")
        prun = _make_run(cfg, pe, split, seed)
        run["parent"] = prun["run_id"]
        run["train"] = {**{k: prun["train"][k] for k in ("input_scale", "wb", "exclude_sites") if k in prun["train"]},
                        **run["train"]}
        extra = {"parent": prun["key"]}
    run["key"] = stable_hash({k: run[k] for k in ("kind", "split", "seed", "model", "train", "weights", "variant",
                                                   "package")} | {"data": data_key(cfg)} | extra)
    return run


def parent_experiment(cfg: dict, e: dict) -> dict | None:
    """The experiment a cascade builds on (named by its id, also when a mode has suffixed the ids)."""
    name = e.get("parent")
    return next((x for x in cfg.get("experiments", []) if name and name in (x["id"], x.get("_base_id"))), None)


def expand_runs(cfg: dict, only: list[str] | None = None) -> list[dict]:
    """Each experiment x split x seed becomes one run (independent state scope runs/<run_id>)."""
    runs = []
    for e in cfg.get("experiments", []):
        if e.get("enabled", True) is False:
            continue
        if only and e["id"] not in only and e.get("_base_id") not in only:
            continue
        for split in e.get("splits", ["pooled"]):
            for seed in seeds_for(e, split):
                runs.append(_make_run(cfg, e, split, seed))
    return runs


def check_config(cfg: dict) -> list[str]:
    problems = []
    for k in ("data", "experiments", "runtime"):
        if k not in cfg:
            problems.append(f"missing section {k}")
    ids = [e["id"] for e in cfg.get("experiments", [])]
    if len(ids) != len(set(ids)):
        problems.append("duplicate experiment ids")
    for e in cfg.get("experiments", []):
        if e.get("kind", "heatnet") == "heatnet" and e.get("model", {}).get("name") != "timm" \
                and e.get("model", {}).get("pretrained"):
            problems.append(f"{e['id']}: custom HeatNet cannot be pretrained (shipped model must be from scratch)")
        if e.get("kind") == "cascade":
            pe = parent_experiment(cfg, e)
            if pe is None or pe.get("kind", "heatnet") != "heatnet":
                problems.append(f"{e['id']}: cascade needs a HeatNet parent experiment (parent: {e.get('parent')!r})")
            elif e.get("enabled", True) is not False:
                for split in e.get("splits", ["pooled"]):
                    missing = [s for s in seeds_for(e, split) if split not in pe.get("splits", ["pooled"])
                               or s not in seeds_for(pe, split)]
                    if missing:
                        problems.append(f"{e['id']}: parent {pe['id']} has no run for {split} seeds {missing}")
    return problems
