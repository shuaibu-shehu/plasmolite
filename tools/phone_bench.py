"""Phone benchmark of the exported PlasmoLite models: ONNX Runtime Android, a native CLI driven over adb.

    python tools/phone_bench.py build                      # cross-compile tools/phone_bench/plasmolite_bench.cpp
    python tools/phone_bench.py prepare [RUN=<run dir>] [CACHE=<cache dir>] [FIELDS=3]
    python tools/phone_bench.py run DEVICE=<label> [SERIAL=<adb serial>] [VARIANTS=fp16,int8,fp32] [EPS=cpu,xnnpack]
                                    [THREADS=1,4] [WARMUP=10] [RUNS=100] [COOL=30] [KEEP=0] [AFFINITY=<hex cpu mask>]
    python tools/phone_bench.py all DEVICE=<label> ...     # build and prepare when missing, then run
    make bench DEVICE=pixel9

Needs only adb and the Android NDK on the PC (no Android Studio, no app install). The phone needs USB debugging.

Per model variant x execution provider x thread count, in a fresh process each: session load time, first inference,
p50/p95 latency of RUNS timed runs after WARMUP warm-up runs on one real field (model inference only: capture,
preprocessing and decoding are excluded), and the peak resident memory of the process (VmHWM, which includes one
13 MB input field). A second pass per configuration dumps the outputs for every prepared field; the phone's detections
are compared with the host's ONNX Runtime detections on the same inputs (F1, matched within 6 px).
Recorded with every run: manufacturer, model, SoC, Android version, ABI, RAM, core count and maximum core frequencies;
the airplane-mode flag; battery level, temperature and charging state and the thermal status before and after each
configuration. No serial number or other device identifier is stored.
AFFINITY=f pins the benchmark process to CPUs 0-3 with taskset (e.g. the efficiency cores): a proxy for a slower CPU,
not a measurement on a slower phone. Use a separate DEVICE label (e.g. pixel9-effcores), because the tables take
the newest run per label.
Results: results/bench/<DEVICE>/<UTC stamp>/bench.json and bench.md. Scratch (dumps, binaries): .work/phone_bench/.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from plasmolite.utils import atomic_write_json, atomic_write_text, find_data, find_run, read_json, sha256_file  # noqa: E402

ORT_VERSION = "1.31.1"  # same version as the host export and parity checks (configs/pipeline.yaml export.onnxruntime)
AAR_URL = ("https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/"
           f"{ORT_VERSION}/onnxruntime-android-{ORT_VERSION}.aar")
AAR_SHA1 = "3c0fccc45f50e684c9d79a8f016f674488377223"  # published by Maven Central next to the .aar
ABIS = {"arm64-v8a": "aarch64-linux-android24", "armeabi-v7a": "armv7a-linux-androideabi24"}  # ORT minSdk is 24
SRC = ROOT / "tools" / "phone_bench" / "plasmolite_bench.cpp"
WORK = ROOT / ".work" / "phone_bench"
DEFAULT_RUN_ID = "E1_heatnet_s__pooled__s0"  # the deployed model
REMOTE = "/data/local/tmp/plasmolite_bench"
VARIANTS = ("fp16", "int8", "fp32")  # fp16 is the deployed model
PROPS = {"manufacturer": "ro.product.manufacturer", "model": "ro.product.model", "device": "ro.product.device",
         "soc_manufacturer": "ro.soc.manufacturer", "soc_model": "ro.soc.model", "hardware": "ro.hardware",
         "android": "ro.build.version.release", "sdk": "ro.build.version.sdk", "abi": "ro.product.cpu.abi",
         "abilist": "ro.product.cpu.abilist", "build_id": "ro.build.id"}


# ---------------------------------------------------------------- parsers (pure; unit-tested)

def parse_bench_output(text: str) -> dict | None:
    for line in text.splitlines():
        if line.startswith("PLASMOLITE_BENCH_JSON "):
            return json.loads(line.split(" ", 1)[1])
    return None


def parse_meminfo_kb(text: str) -> int | None:
    m = re.search(r"^MemTotal:\s+(\d+)\s*kB", text, re.M)
    return int(m.group(1)) if m else None


def parse_cpu_count(possible: str) -> int | None:
    """'0-7' or '0-3,4-7' (sysfs cpu/possible) -> number of cores."""
    n = 0
    for part in possible.strip().split(","):
        if not part:
            continue
        a, _, b = part.partition("-")
        try:
            n += int(b or a) - int(a) + 1
        except ValueError:
            return None
    return n or None


def parse_battery(text: str) -> dict:
    def val(key: str) -> str | None:
        m = re.search(rf"^\s*{re.escape(key)}:\s*(.+?)\s*$", text, re.M)
        return m.group(1) if m else None

    temp = val("temperature")
    powered = [k for k in ("AC", "USB", "Wireless") if (val(f"{k} powered") or "").lower() == "true"]
    return {"level": int(val("level")) if (val("level") or "").isdigit() else None,
            "temperature_c": int(temp) / 10 if temp and temp.lstrip("-").isdigit() else None,
            "powered": ",".join(powered) or "none"}


def parse_thermal_status(text: str) -> int | None:
    m = re.search(r"Thermal Status:\s*(\d+)", text)
    return int(m.group(1)) if m else None


def mask_cpus(mask: str) -> list[int]:
    """Hex CPU mask as taskset takes it ('f', '0x30') -> CPU indices."""
    if not re.fullmatch(r"(0x)?[0-9a-fA-F]+", mask or ""):
        raise SystemExit(f"AFFINITY={mask!r}: expected a hex CPU mask such as f (CPUs 0-3)")
    v = int(mask, 16)
    if v == 0:
        raise SystemExit("AFFINITY=0 selects no CPU")
    return [i for i in range(v.bit_length()) if v >> i & 1]


def parse_cpu_freqs(text: str) -> dict[int, int]:
    """'<cpu> <cpuinfo_max_freq kHz>' lines -> {cpu: max MHz}."""
    out = {}
    for ln in text.splitlines():
        p = ln.split()
        if len(p) == 2 and p[0].isdigit() and p[1].isdigit():
            out[int(p[0])] = int(p[1]) // 1000
    return out


def slug(label: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", label.strip()).strip("-").lower()
    if not s:
        raise SystemExit("DEVICE=<label> is required, e.g. DEVICE=pixel9")
    return s


def grid(variants: list[str], eps: list[str], threads: list[int]) -> list[tuple[str, str, int]]:
    """The deployed fp16 model first; within a variant CPU before XNNPACK and fewer threads first."""
    order = {v: i for i, v in enumerate(VARIANTS)}
    return [(v, e, t) for v in sorted(variants, key=lambda x: order.get(x, 99)) for e in eps for t in sorted(threads)]


def parity(host: list[list[np.ndarray]], dev: list[list[np.ndarray]]) -> dict:
    """Detections decoded from the phone's outputs vs the host's on the same inputs (same decoder as the export check)."""
    from plasmolite.export import detection_agreement

    f1 = [detection_agreement(h, d) for h, d in zip(host, dev)]
    return {"n_fields": len(f1), "detection_F1_mean": float(np.mean(f1)) if f1 else None,
            "detection_F1_min": float(np.min(f1)) if f1 else None,
            "max_abs_heat_logit_diff": max(float(np.abs(h[0] - d[0]).max()) for h, d in zip(host, dev)) if f1 else None}


# ---------------------------------------------------------------- build

def _sdk_dirs() -> list[Path]:
    out = [Path(p) for p in (os.environ.get("ANDROID_HOME"), os.environ.get("ANDROID_SDK_ROOT")) if p]
    adb = shutil.which("adb")
    if adb:
        out.append(Path(adb).resolve().parents[1])  # <sdk>/platform-tools/adb
    out += [Path.home() / "AppData" / "Local" / "Android" / "Sdk", Path.home() / "Android" / "Sdk",
            Path.home() / "Library" / "Android" / "sdk"]
    return out


def find_ndk(explicit: str | None = None) -> Path:
    cands = [Path(p) for p in (explicit, os.environ.get("ANDROID_NDK_HOME"), os.environ.get("ANDROID_NDK_ROOT")) if p]
    for sdk in _sdk_dirs():
        if (sdk / "ndk").is_dir():
            cands += sorted((sdk / "ndk").iterdir(), reverse=True)
    for c in cands:
        if (c / "toolchains" / "llvm" / "prebuilt").is_dir():
            return c
    raise SystemExit("Android NDK not found: set NDK=<path> or ANDROID_NDK_HOME (SDK Manager > SDK Tools > NDK)")


def find_adb(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    for sdk in _sdk_dirs():
        for name in ("adb.exe", "adb"):
            if (sdk / "platform-tools" / name).is_file():
                return str(sdk / "platform-tools" / name)
    raise SystemExit("adb not found: install Android SDK platform-tools or pass ADB=<path>")


def fetch_ort() -> tuple[Path, dict]:
    """ONNX Runtime Android AAR from Maven Central (MIT licence), verified against the published SHA-1."""
    dest = WORK / f"ort-android-{ORT_VERSION}"
    aar = dest / f"onnxruntime-android-{ORT_VERSION}.aar"
    if not aar.exists():
        dest.mkdir(parents=True, exist_ok=True)
        print(f"downloading {AAR_URL}", flush=True)
        tmp = aar.with_suffix(".part")
        with urllib.request.urlopen(AAR_URL, timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.replace(aar)
    sha1 = hashlib.sha1(aar.read_bytes()).hexdigest()
    if sha1 != AAR_SHA1:
        aar.unlink()
        raise SystemExit(f"{aar.name}: SHA-1 {sha1} != published {AAR_SHA1}; deleted")
    with zipfile.ZipFile(aar) as z:
        for name in z.namelist():
            if name.startswith("headers/") or any(name == f"jni/{abi}/libonnxruntime.so" for abi in ABIS):
                z.extract(name, dest)
    return dest, {"ort_version": ORT_VERSION, "aar_url": AAR_URL, "aar_sha1": sha1, "aar_sha256": sha256_file(aar)}


def build(kv: dict) -> dict:
    ort, info = fetch_ort()
    ndk = find_ndk(kv.get("NDK"))
    host = next((ndk / "toolchains" / "llvm" / "prebuilt").iterdir())
    clang = host / "bin" / ("clang++.exe" if os.name == "nt" else "clang++")
    props = (ndk / "source.properties").read_text(encoding="utf-8") if (ndk / "source.properties").exists() else ""
    rel = re.search(r"Pkg\.ReleaseName\s*=\s*(\S+)", props)
    rev = re.search(r"Pkg\.Revision\s*=\s*(\S+)", props)
    info.update(ndk=(rel.group(1) if rel else "?") + " " + (rev.group(1) if rev else ""), src_sha256=sha256_file(SRC),
                binaries={})
    for abi, target in ABIS.items():
        out = WORK / "bin" / abi
        out.mkdir(parents=True, exist_ok=True)
        cmd = [str(clang), f"--target={target}", "-O2", "-std=c++17", "-Wall", "-Wextra", "-fPIE", "-pie",
               "-static-libstdc++", f"-I{ort / 'headers'}", str(SRC), f"-L{ort / 'jni' / abi}", "-lonnxruntime",
               "-llog", "-o", str(out / "plasmolite_bench")]
        print("+", " ".join(cmd[:3]), "...", abi, flush=True)
        subprocess.run(cmd, check=True)
        shutil.copy2(ort / "jni" / abi / "libonnxruntime.so", out / "libonnxruntime.so")
        info["binaries"][abi] = {"target": target, "sha256": sha256_file(out / "plasmolite_bench")}
    atomic_write_json(WORK / "bin" / "build.json", info)
    print(f"built {', '.join(ABIS)} -> {WORK / 'bin'}")
    return info


# ---------------------------------------------------------------- prepare (inputs on the host)

def _find_cache(explicit: str | None) -> Path:
    return Path(explicit) if explicit else find_data(ROOT) / "cache"


def _run_dir(kv: dict) -> Path:
    return Path(kv["RUN"]) if kv.get("RUN") else find_run(ROOT, DEFAULT_RUN_ID, "export/export.json")


def prepare(kv: dict) -> Path:
    from plasmolite.data.cache import CacheReader
    from plasmolite.export import _fit
    from plasmolite.utils import read_jsonl

    run_dir = _run_dir(kv)
    exp = read_json(run_dir / "export" / "export.json")
    run = read_json(run_dir / "run.json")
    if not exp or not run:
        raise SystemExit(f"{run_dir}: export/export.json or run.json missing")
    cache = _find_cache(kv.get("CACHE"))
    have = {p.name for p in (cache / "shards").glob("shard_*.bin")}
    wanted = list((exp.get("fields") or {}).get("parity") or [])
    if not wanted:  # Kaggle exports do not list their parity fields: use validation fields of the run's split
        wanted = list(read_json(cache.parent / "splits" / f"{run['split']}.json")["val"])
    pos = {rid: i for i, rid in enumerate(wanted)}
    recs = sorted((r for r in read_jsonl(cache / "index.jsonl") if r["id"] in pos and r["cache"]["shard"] in have),
                  key=lambda r: pos[r["id"]])
    by_site: dict[str, list[dict]] = {}
    for r in recs:
        by_site.setdefault(r["site"], []).append(r)
    n = int(kv.get("FIELDS", 3))
    chosen: list[dict] = []
    while len(chosen) < n and any(by_site.values()):  # one field per site in turn
        for site in sorted(by_site):
            if by_site[site] and len(chosen) < n:
                chosen.append(by_site[site].pop(0))
    if not chosen:
        raise SystemExit("no usable field with a local shard")
    hw = tuple(exp["input_hw"])
    out = WORK / "inputs" / run["run_id"]
    out.mkdir(parents=True, exist_ok=True)
    reader = CacheReader(cache, records=chosen)
    fields = []
    for i, r in enumerate(chosen):
        x = _fit(reader.image(r), hw, float(exp["input_scale"]), bool(exp["white_balance"]))
        p = out / f"field_{i}.bin"
        np.ascontiguousarray(x, dtype=np.float32).tofile(p)
        fields.append({"file": p.name, "id": r["id"], "site": r["site"], "sha256": sha256_file(p)})
    models = {}
    for v in VARIANTS:
        src = run_dir / "export" / f"plasmolite_{v}.onnx"
        shutil.copy2(src, out / src.name)
        sha = sha256_file(out / src.name)
        if exp.get(v, {}).get("sha256") not in (None, sha):
            raise SystemExit(f"{src.name}: sha256 differs from export.json")
        models[v] = {"file": src.name, "bytes": (out / src.name).stat().st_size, "sha256": sha}
    meta = {"run_id": run["run_id"], "run_dir": str(run_dir.relative_to(ROOT)) if run_dir.is_relative_to(ROOT)
            else str(run_dir), "input_hw": list(hw), "input_scale": exp["input_scale"],
            "white_balance": exp["white_balance"], "fields": fields, "models": models,
            "field_source": "export parity fields" if (exp.get("fields") or {}).get("parity") else "validation split"}
    atomic_write_json(out / "inputs.json", meta)
    print(f"prepared {len(fields)} field(s) ({', '.join(f['site'] for f in fields)}) + {len(models)} models -> {out}")
    return out


# ---------------------------------------------------------------- run (adb)

class Adb:
    def __init__(self, adb: str, serial: str | None) -> None:
        self.adb = adb
        devs = [ln.split()[0] for ln in self._raw("devices").stdout.splitlines()[1:]
                if ln.strip() and ln.split()[-1] == "device"]
        if serial:
            if serial not in devs:
                raise SystemExit(f"device {serial!r} not connected (connected: {len(devs)})")
            self.serial = serial
        elif len(devs) == 1:
            self.serial = devs[0]
        else:
            raise SystemExit(f"{len(devs)} authorised devices connected; connect exactly one or pass SERIAL=")

    def _raw(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([self.adb, *args], capture_output=True, text=True, encoding="utf-8", errors="replace")

    def __call__(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        p = subprocess.run([self.adb, "-s", self.serial, *args], capture_output=True, text=True, encoding="utf-8",
                           errors="replace")
        if check and p.returncode != 0:
            raise SystemExit(f"adb {' '.join(args[:2])} failed: {(p.stderr or p.stdout).strip()[-500:]}")
        return p

    def sh(self, cmd: str, check: bool = True) -> str:
        return self("shell", cmd, check=check).stdout


def device_facts(a: Adb) -> dict:
    f = {k: a.sh(f"getprop {p}").strip() or None for k, p in PROPS.items()}
    f["ram_total_mb"] = round((parse_meminfo_kb(a.sh("cat /proc/meminfo")) or 0) / 1024) or None
    f["cpu_cores"] = parse_cpu_count(a.sh("cat /sys/devices/system/cpu/possible", check=False))
    freqs = a.sh("cat /sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq", check=False).split()
    f["cpu_max_mhz"] = sorted({int(x) // 1000 for x in freqs if x.isdigit()}, reverse=True)
    f["cpu_max_mhz_by_cpu"] = parse_cpu_freqs(a.sh(
        "for c in /sys/devices/system/cpu/cpu[0-9]*; do echo ${c##*cpu} $(cat $c/cpufreq/cpuinfo_max_freq); done",
        check=False))
    f["airplane_mode"] = a.sh("settings get global airplane_mode_on", check=False).strip() == "1"
    return f


def device_state(a: Adb) -> dict:
    return {"thermal_status": parse_thermal_status(a.sh("dumpsys thermalservice", check=False)),
            **parse_battery(a.sh("dumpsys battery", check=False)), "utc": datetime.now(timezone.utc).isoformat()}


def _bench(a: Adb, args: list[str], affinity: str | None = None) -> dict:
    pin = f"taskset {affinity} " if affinity else ""
    p = a("shell", f"cd {REMOTE} && LD_LIBRARY_PATH={REMOTE} {pin}./plasmolite_bench " + " ".join(args), check=False)
    res = parse_bench_output(p.stdout)
    if p.returncode != 0 or res is None:
        return {"error": (p.stderr or p.stdout).strip()[-1500:], "returncode": p.returncode}
    return res


def _host_outputs(model: Path, inputs: list[Path], hw: tuple[int, int]) -> list[list[np.ndarray]]:
    import onnxruntime as ort

    s = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    return [s.run(None, {"image": np.fromfile(p, np.float32).reshape(1, 3, *hw)}) for p in inputs]


def _device_outputs(d: Path, n: int, names: list[str], shapes: list[tuple]) -> list[list[np.ndarray]]:
    return [[np.fromfile(d / f"out_{i}_{nm}.bin", np.float32).reshape(sh) for nm, sh in zip(names, shapes)]
            for i in range(n)]


def run(kv: dict) -> Path:
    import onnxruntime as ort

    label = slug(kv.get("DEVICE", ""))
    build_info = read_json(WORK / "bin" / "build.json")
    if not build_info:
        raise SystemExit("not built: python tools/phone_bench.py build")
    run_id = read_json(_run_dir(kv) / "run.json")["run_id"]
    inp = WORK / "inputs" / run_id
    meta = read_json(inp / "inputs.json")
    if not meta:
        raise SystemExit("inputs not prepared: python tools/phone_bench.py prepare")
    a = Adb(find_adb(kv.get("ADB")), kv.get("SERIAL"))
    facts = device_facts(a)
    abi = facts["abi"] if facts["abi"] in ABIS else next((x for x in ABIS if x in (facts["abilist"] or "")), None)
    if abi is None:
        raise SystemExit(f"unsupported ABI {facts['abi']}")
    variants = [v for v in kv.get("VARIANTS", ",".join(VARIANTS)).split(",") if v]
    eps = [e for e in kv.get("EPS", "cpu,xnnpack").split(",") if e]
    threads = [int(t) for t in kv.get("THREADS", "1,4").split(",") if t]
    warmup, runs, cool = int(kv.get("WARMUP", 10)), int(kv.get("RUNS", 100)), float(kv.get("COOL", 30))
    hw = tuple(meta["input_hw"])
    if not facts["airplane_mode"]:
        print("WARNING: airplane mode is OFF (recorded); the benchmark protocol asks for airplane mode", flush=True)
    affinity, pinned = kv.get("AFFINITY") or None, None
    if affinity:
        cpus = mask_cpus(affinity)
        check = a.sh(f"taskset {affinity} grep Cpus_allowed_list /proc/self/status", check=False).strip()
        pinned = {"mask": affinity, "cpus": cpus, "max_mhz": [facts["cpu_max_mhz_by_cpu"].get(c) for c in cpus],
                  "check": check, "note": "taskset pinning: a proxy for a slower CPU, not a measurement on a slower phone"}
        print(f"pinned to CPUs {cpus} ({check})", flush=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    print(f"device: {facts['manufacturer']} {facts['model']} ({facts['soc_model']}, Android {facts['android']}, "
          f"{abi}, {facts['ram_total_mb']} MB)", flush=True)
    a.sh(f"rm -rf {REMOTE} && mkdir -p {REMOTE}/dump")
    for p in [WORK / "bin" / abi / "plasmolite_bench", WORK / "bin" / abi / "libonnxruntime.so"] + \
             [inp / meta["models"][v]["file"] for v in variants] + [inp / f["file"] for f in meta["fields"]]:
        a("push", str(p), f"{REMOTE}/")
    a.sh(f"chmod 755 {REMOTE}/plasmolite_bench")

    fields = [f["file"] for f in meta["fields"]]
    configs = []
    for i, (v, ep, t) in enumerate(grid(variants, eps, threads)):
        model = meta["models"][v]["file"]
        before = device_state(a)
        tag = f"{v}_{ep}_t{t}"
        a.sh(f"mkdir -p {REMOTE}/dump/{tag}")
        par = _bench(a, [f"--model={model}", f"--inputs={','.join(fields)}", f"--ep={ep}", f"--threads={t}",
                         "--warmup=0", "--runs=1", f"--dump=dump/{tag}"], affinity)
        tim = _bench(a, [f"--model={model}", f"--inputs={fields[0]}", f"--ep={ep}", f"--threads={t}",
                         f"--warmup={warmup}", f"--runs={runs}"], affinity)
        after = device_state(a)
        configs.append({"order": i, "variant": v, "ep": ep, "threads": t, "timing": tim,
                        "parity_pass": {k: par.get(k) for k in ("error", "outputs", "load_ms")},
                        "state_before": before, "state_after": after})
        msg = tim.get("error") or f"p50 {tim['p50_ms']:.1f} ms, p95 {tim['p95_ms']:.1f} ms, " \
                                  f"peak {tim['peak_rss_kb'] / 1024:.0f} MB"
        print(f"[{i + 1}] {tag}: {msg} (thermal {before['thermal_status']}->{after['thermal_status']})", flush=True)
        time.sleep(cool)

    dumps = WORK / "dumps" / f"{label}_{stamp}"
    dumps.mkdir(parents=True, exist_ok=True)
    a("pull", f"{REMOTE}/dump", str(dumps))
    host = {v: _host_outputs(inp / meta["models"][v]["file"], [inp / f for f in fields], hw) for v in variants}
    sess = ort.InferenceSession(str(inp / meta["models"][variants[0]]["file"]), providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    shapes = [tuple(o.shape) for o in sess.get_outputs()]
    for c in configs:
        d = dumps / "dump" / f"{c['variant']}_{c['ep']}_t{c['threads']}"
        if c["parity_pass"].get("error") or not d.is_dir():
            c["parity"] = {"error": c["parity_pass"].get("error") or "no dump"}
            continue
        dev = _device_outputs(d, len(fields), names, shapes)
        c["parity"] = {"vs_host_same_model": parity(host[c["variant"]], dev)}
        if "fp32" in host:
            c["parity"]["vs_host_fp32"] = parity(host["fp32"], dev)
    if kv.get("KEEP", "0") != "1":
        a.sh(f"rm -rf {REMOTE}", check=False)

    out = ROOT / "results" / "bench" / label / stamp
    res = {"device_label": label, "utc": stamp, "device": facts, "abi_used": abi, "build": build_info,
           "inputs": meta, "protocol": {"warmup": warmup, "runs": runs, "cool_s": cool, "variants": variants,
                                        "eps": eps, "threads": threads, "timed_input": fields[0], "affinity": pinned,
                                        "scope": "model inference only (no capture, preprocessing or decoding)"},
           "configs": configs}
    atomic_write_json(out / "bench.json", res)
    atomic_write_text(out / "bench.md", render_md(res))
    print(render_md(res))
    print(f"-> {out}")
    return out


def render_md(res: dict) -> str:
    f = res["device"]
    lines = [f"# Phone benchmark: {f.get('manufacturer')} {f.get('model')} ({res['device_label']}, {res['utc']} UTC)", "",
             f"SoC {f.get('soc_manufacturer')} {f.get('soc_model')} · Android {f.get('android')} (SDK {f.get('sdk')}) · "
             f"{res['abi_used']} · RAM {f.get('ram_total_mb')} MB · {f.get('cpu_cores')} cores, max MHz "
             f"{f.get('cpu_max_mhz')} · airplane mode {'on' if f.get('airplane_mode') else 'OFF'}", "",
             f"ONNX Runtime {res['build'].get('ort_version')} (Android AAR, native CLI); model {res['inputs']['run_id']}; "
             f"input {res['inputs']['input_hw']}; {res['protocol']['warmup']} warm-up + {res['protocol']['runs']} timed "
             f"runs; {res['protocol']['scope']}. Peak RSS = VmHWM of the benchmark process. Parity: detections from "
             f"the phone's outputs vs the host's ONNX Runtime outputs on {len(res['inputs']['fields'])} field(s).", ""]
    pin = res["protocol"].get("affinity")
    if pin:
        lines += [f"**Pinned** with taskset to CPUs {pin['cpus']} (max MHz {pin['max_mhz']}; {pin['check']}): a proxy "
                  f"for a slower CPU, not a measurement on a slower phone.", ""]
    lines += ["| model | EP | threads | load ms | first ms | p50 ms | p95 ms | peak RSS MB | F1 vs host (same model) | "
              "F1 vs host fp32 | thermal before→after | battery °C | powered |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in res["configs"]:
        t, p = c["timing"], c.get("parity") or {}
        same, ref = p.get("vs_host_same_model") or {}, p.get("vs_host_fp32") or {}
        b, e = c["state_before"], c["state_after"]
        if t.get("error"):
            lines.append(f"| {c['variant']} | {c['ep']} | {c['threads']} | error: {t['error'][:80]} |||||||||| ")
            continue
        lines.append(
            f"| {c['variant']} | {c['ep']} | {c['threads']} | {t['load_ms']:.0f} | {t['first_ms']:.0f} | "
            f"{t['p50_ms']:.1f} | {t['p95_ms']:.1f} | {t['peak_rss_kb'] / 1024:.0f} | "
            f"{_f(same.get('detection_F1_min'))} | {_f(ref.get('detection_F1_min'))} | "
            f"{b.get('thermal_status')}→{e.get('thermal_status')} | {b.get('temperature_c')}→{e.get('temperature_c')} | "
            f"{b.get('powered')} |")
    lines += ["", "F1 columns show the minimum over fields. Generated by tools/phone_bench.py — do not edit."]
    return "\n".join(lines) + "\n"


def _f(v) -> str:
    return "" if v is None else f"{v:.4f}"


def main(argv: list[str]) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    if not argv or argv[0] not in ("build", "prepare", "run", "all"):
        print(__doc__)
        return 1
    kv = dict(x.split("=", 1) for x in argv[1:] if "=" in x)
    built = read_json(WORK / "bin" / "build.json") or {}
    if argv[0] == "build" or (argv[0] == "all" and built.get("src_sha256") != sha256_file(SRC)):
        build(kv)
    if argv[0] in ("prepare", "all"):
        run_id = read_json(_run_dir(kv) / "run.json")["run_id"]
        if argv[0] == "prepare" or not (WORK / "inputs" / run_id / "inputs.json").exists():
            prepare(kv)
    if argv[0] in ("run", "all"):
        run(kv)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
