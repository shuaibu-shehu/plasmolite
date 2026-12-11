"""Host-side parts of the phone benchmark (tools/phone_bench.py): parsers, grid order, parity and the report table."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import phone_bench as B

BATTERY = """Current Battery Service state:
  AC powered: false
  USB powered: true
  Wireless powered: false
  status: 2
  level: 87
  temperature: 312
"""


def test_parsers():
    assert B.parse_bench_output('noise\nPLASMOLITE_BENCH_JSON {"p50_ms": 12.5}\n') == {"p50_ms": 12.5}
    assert B.parse_bench_output("onnxruntime error: boom") is None
    assert B.parse_meminfo_kb("MemTotal:        7812345 kB\nMemFree: 1 kB\n") == 7812345
    assert B.parse_cpu_count("0-7\n") == 8 and B.parse_cpu_count("0-3,4-7") == 8 and B.parse_cpu_count("0") == 1
    assert B.parse_battery(BATTERY) == {"level": 87, "temperature_c": 31.2, "powered": "USB"}
    assert B.parse_thermal_status("IsStatusOverride: false\nThermal Status: 2\n") == 2
    assert B.parse_thermal_status("") is None
    assert B.slug(" Pixel 9 / test ") == "pixel-9-test"
    with pytest.raises(SystemExit):
        B.slug("  ")


def test_grid_puts_the_deployed_model_first():
    g = B.grid(["fp32", "int8", "fp16"], ["cpu", "xnnpack"], [4, 1])
    assert g[0] == ("fp16", "cpu", 1) and g[1] == ("fp16", "cpu", 4) and g[-1] == ("fp32", "xnnpack", 4)
    assert len(g) == 12


def _outs(peaks):
    heat = np.full((1, 2, 264, 264), -10.0, np.float32)
    for c, y, x in peaks:
        heat[0, c, y, x] = 5.0
    z2, z1 = np.zeros((1, 2, 264, 264), np.float32), np.zeros((1, 1, 264, 264), np.float32)
    return [heat, z2, z1, z2]


def test_parity_detects_a_moved_detection():
    host = [_outs([(0, 50, 50), (1, 120, 30)])]
    same = B.parity(host, [_outs([(0, 50, 50), (1, 120, 30)])])
    assert same["detection_F1_min"] == 1.0 and same["max_abs_heat_logit_diff"] == 0.0
    moved = B.parity(host, [_outs([(0, 50, 50), (1, 126, 30)])])  # 6 heatmap cells = 24 px > 6 px radius
    assert moved["detection_F1_min"] == pytest.approx(0.5)


def test_report_has_one_full_row_per_config():
    state = {"thermal_status": 0, "temperature_c": 30.0, "powered": "USB"}
    ok = {"order": 0, "variant": "fp16", "ep": "cpu", "threads": 4, "state_before": state, "state_after": state,
          "timing": {"load_ms": 80.0, "first_ms": 300.0, "p50_ms": 120.0, "p95_ms": 130.0, "peak_rss_kb": 204800},
          "parity": {"vs_host_same_model": {"detection_F1_min": 1.0}, "vs_host_fp32": {"detection_F1_min": 0.999}}}
    bad = {**ok, "variant": "int8", "ep": "xnnpack", "timing": {"error": "onnxruntime error: x"}, "parity": {}}
    res = {"device": {"manufacturer": "Google", "model": "Pixel 9"}, "device_label": "pixel9", "utc": "x",
           "abi_used": "arm64-v8a", "build": {"ort_version": "1.31.1"}, "configs": [ok, bad],
           "inputs": {"run_id": "E1", "input_hw": [1056, 1056], "fields": [{}]},
           "protocol": {"warmup": 10, "runs": 100, "scope": "model inference only"}}
    rows = [ln for ln in B.render_md(res).splitlines() if ln.startswith("| fp16") or ln.startswith("| int8")]
    assert len(rows) == 2 and all(r.count("|") == 14 for r in rows)
    assert "| 120.0 | 130.0 | 200 | 1.0000 | 0.9990 |" in rows[0]


def test_cpp_and_python_agree_on_the_output_marker():
    src = (Path(B.__file__).parent / "phone_bench" / "plasmolite_bench.cpp").read_text(encoding="utf-8")
    assert "PLASMOLITE_BENCH_JSON %s" in src and "VmHWM:" in src


def test_affinity_mask_and_cpu_frequencies():
    assert B.mask_cpus("f") == [0, 1, 2, 3] and B.mask_cpus("0x30") == [4, 5] and B.mask_cpus("80") == [7]
    for bad in ("", "0", "g1", "0-3"):
        with pytest.raises(SystemExit):
            B.mask_cpus(bad)
    assert B.parse_cpu_freqs("0 1950000\n7 3105000\nnoise\n") == {0: 1950, 7: 3105}


class _FakeAdb:
    def __init__(self):
        self.cmds = []

    def __call__(self, *args, check=True):
        self.cmds.append(args[-1])
        return type("P", (), {"returncode": 0, "stdout": 'PLASMOLITE_BENCH_JSON {"p50_ms": 1}', "stderr": ""})()


def test_bench_command_is_pinned_only_when_asked():
    a = _FakeAdb()
    assert B._bench(a, ["--runs=1"]) == {"p50_ms": 1} and B._bench(a, ["--runs=1"], "f") == {"p50_ms": 1}
    assert "taskset" not in a.cmds[0] and " taskset f ./plasmolite_bench --runs=1" in a.cmds[1]


def test_report_states_the_pinning():
    res = {"device": {}, "device_label": "pixel9-effcores", "utc": "x", "abi_used": "arm64-v8a",
           "build": {"ort_version": "1.31.1"}, "configs": [], "inputs": {"run_id": "E1", "input_hw": [1, 1], "fields": []},
           "protocol": {"warmup": 1, "runs": 1, "scope": "s", "affinity": {"cpus": [0, 1], "max_mhz": [1950, 1950],
                                                                            "check": "Cpus_allowed_list: 0-1"}}}
    md = B.render_md(res)
    assert "**Pinned**" in md and "not a measurement on a slower phone" in md
    res["protocol"]["affinity"] = None
    assert "Pinned" not in B.render_md(res)
