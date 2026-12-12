"""One bounded GPU window for the C1 graph step (R0 profile, R1 deterministic equivalence, R2 speed). NOT run by the author.

  python gpu_request.py --dry-run                       print the plan, touch nothing (no torch, no nvidia-smi)
  python gpu_request.py --i-have-approval [--only R0 R1 R2] [--budget-min 60]

Refuses (exit 2) unless --i-have-approval is given, CUDA is available, nvidia-smi shows >= 5 GB free and no compute process.
Same rows and settings as experiments/pcqm_stage1_speedup_20261212/window.py C1 jobs (train rows 0..25,599 of shard 0, first dev shard;
no tail rows, no official valid/test). Logs and results.json go to D:/molgap-artifacts/c1-graph-speed-20261212/; gpu_done.flag at the end.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = "D:/文档/molgap/.venv/Scripts/python.exe"
OUT = Path("D:/molgap-artifacts/c1-graph-speed-20261212")
FRONT = "D:/molgap-artifacts/stage1-ceiling-push-20261211/local/n250k/base/final_ema.pt"
ENV = dict(os.environ, TGT_RSS_LIMIT_GB="9", TGT_VRAM_LIMIT_GB="7.4", PYTHONUNBUFFERED="1")
ENV.setdefault("C1_MEMFRAC", "0.6")  # R1 graph OOMed at 0.6 (4.76 GiB): static cache 3 GB + graph pool 1.9 GB
C1 = ["--front-ckpt", FRONT, "--rows", "25600", "--passes", "4", "--light", "--no-finalize", "--static-cache"]
FP = ["--rows", "25600", "--passes", "3"]
DET = ["--deterministic"]


def c1(mode, *extra):
    return ["c1_graph.py", [*C1, "--step-mode", mode.removesuffix("_2"), *extra]]


# (group, name, [script, args]); every script gets --out <OUT>/<name>
STEPS = [
    ("R0", "R0_profile_orig", c1("orig", "--profile-steps", "30", "--eval-every", "100")),
    *[("R1", f"R1_c1_{m}", c1(m, *DET)) for m in ("orig", "orig_2", "padded_eager", "graph")],
    *[("R1", f"R1_front_{m}", ["front_attrib.py", ["--front-mode", m.removesuffix("_2"), *DET, *FP]])
      for m in ("eager_unpadded", "eager_unpadded_2", "eager_padded", "graph_padded")],
    ("R2", "R2_c1_orig_a", c1("orig")), ("R2", "R2_c1_orig_b", c1("orig")), ("R2", "R2_c1_graph", c1("graph")),
]
GATE_PAIRS = [("R1_c1_orig_2", "R1_c1_orig"), ("R1_front_eager_unpadded_2", "R1_front_eager_unpadded")]  # determinism repeats


def command(name, spec):
    script, args = spec
    return [PY, "-X", "utf8", str(HERE / script), *args, "--out", str(OUT / name)]


def guard():
    """Exit 2 with what was seen unless the GPU is usable and otherwise idle."""
    import torch
    query = lambda *a: subprocess.run(["nvidia-smi", *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    gpu = query("--query-gpu=memory.free,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits")
    apps = query("--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader")
    cuda = torch.cuda.is_available()
    print(f"GUARD cuda_available={cuda} gpu(free,used,total MiB,util%)={gpu!r} compute_apps={apps!r}", flush=True)
    problems = []
    if not cuda:
        problems.append("CUDA is not available")
    free = int(gpu.split(",")[0]) if gpu else 0
    if free < 5 * 1024:
        problems.append(f"only {free} MiB free (< 5 GiB)")
    # On Windows nvidia-smi lists every desktop app that touches the GPU; only python jobs are ours to respect.
    jobs = [ln for ln in apps.splitlines() if "python" in ln.lower()]
    if jobs:
        problems.append(f"another python GPU process is running: {jobs}")
    if problems:
        print("REFUSED: " + "; ".join(problems), flush=True)
        sys.exit(2)


def load_weights(name):
    import torch
    for sub in ("C1_exrbf_frozen", "run"):
        path = OUT / name / sub / "final_ema.pt"
        if path.exists():
            return torch.load(path, map_location="cpu", weights_only=False)["model"]
    return None


def sha(state):
    return hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for v in state.values())).hexdigest()


def weight_diff(a, b):
    return max(float((x - b[k]).abs().max()) for k, x in a.items() if x.is_floating_point())


def run_step(name, spec):
    started = time.time()
    with open(OUT / f"{name}.log", "w", encoding="utf-8") as log:
        code = subprocess.call(command(name, spec), env=ENV, cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
    record = dict(name=name, exit=code, wall_s=round(time.time() - started, 1))
    folder = OUT / name
    for label, path in (("profile", folder / "C1_exrbf_frozen" / "profile.json"), ("step_timing", folder / "C1_exrbf_frozen" / "step_timing.json"),
                        ("probe", folder / "probe.json")):
        if path.exists():
            record[label] = json.loads(path.read_text())
    for sub in ("C1_exrbf_frozen", "run"):
        log_path = folder / sub / "train_log.jsonl"
        if log_path.exists():
            rows = [json.loads(line) for line in log_path.read_text().splitlines()]
            record.update(pass_train_s=[round(r["train_seconds"], 2) for r in rows], dev_mae_meV=[r.get("dev_k1_mae_meV") for r in rows],
                          train_gap_l1=[r.get("train_gap_l1") for r in rows], train_ce=[r.get("train_ce_molmean") for r in rows],
                          vram_peak_gb=[round(r.get("vram_peak_gb", 0), 2) for r in rows])
    weights = load_weights(name)
    if weights is not None:
        record["ema_sha256"] = sha(weights)
    return record


def analyse(results):
    """Max weight difference and sha equality of each run against its group's reference run."""
    pairs = [*GATE_PAIRS, ("R1_c1_padded_eager", "R1_c1_orig"), ("R1_c1_graph", "R1_c1_orig"), ("R1_c1_graph", "R1_c1_padded_eager"),
             ("R1_front_eager_padded", "R1_front_eager_unpadded"), ("R1_front_graph_padded", "R1_front_eager_unpadded"),
             ("R1_front_graph_padded", "R1_front_eager_padded"), ("R2_c1_orig_b", "R2_c1_orig_a"), ("R2_c1_graph", "R2_c1_orig_a"),
             ("R2_c1_graph", "R2_c1_orig_b")]
    out = {}
    for left, right in pairs:
        a, b = load_weights(left), load_weights(right)
        if a is not None and b is not None:
            out[f"{left} vs {right}"] = dict(max_abs_weight_diff=weight_diff(a, b), bitwise=weight_diff(a, b) == 0.0)
    return out


def verdict(ok):
    return "PASS" if ok else "FAIL"


def gates(results):
    """PASS/FAIL per gate (see DESIGN.md). A gate whose inputs are missing reports MISSING, never PASS."""
    runs, diffs = results["runs"], results.get("analysis", {})
    diff = lambda a, b: diffs.get(f"{a} vs {b}", {})  # noqa: E731
    out = {}
    pre = diff("R1_c1_orig_2", "R1_c1_orig")
    out["G1_precondition_det_c1_orig_repeat_bitwise"] = verdict(pre["bitwise"]) if pre else "MISSING"
    front = diff("R1_front_eager_unpadded_2", "R1_front_eager_unpadded")
    out["G1_precondition_det_front_repeat_bitwise"] = verdict(front["bitwise"]) if front else "MISSING"
    graph = diff("R1_c1_graph", "R1_c1_padded_eager")
    out["G1_graph_equals_padded_eager_bitwise"] = verdict(graph["bitwise"]) if graph else "MISSING"
    floor, padded_eager = diff("R2_c1_orig_b", "R2_c1_orig_a"), diff("R1_c1_padded_eager", "R1_c1_orig")
    out["G1_padded_weight_diff_within_noise_floor"] = (verdict(padded_eager["max_abs_weight_diff"] <= floor["max_abs_weight_diff"])
                                                      if floor and padded_eager else "MISSING")
    for mode in ("padded_eager", "graph"):
        a, b = runs.get(f"R1_c1_{mode}", {}).get("dev_mae_meV"), runs.get("R1_c1_orig", {}).get("dev_mae_meV")
        ok = a and b and len(a) == len(b) and all(x is not None and y is not None for x, y in zip(a, b))
        out[f"G1_dev_delta_{mode}_le_0.05meV_every_pass"] = verdict(all(abs(x - y) <= 0.05 for x, y in zip(a, b))) if ok else "MISSING"
    times = lambda n: runs.get(n, {}).get("pass_train_s")  # noqa: E731
    base = [times("R2_c1_orig_a"), times("R2_c1_orig_b")]
    fast = times("R2_c1_graph")
    if fast and all(base) and len(fast) > 1:
        mean = lambda t: sum(t[1:]) / len(t[1:])  # noqa: E731  pass 1 builds caches and captures graphs
        ratio = (mean(base[0]) + mean(base[1])) / 2 / mean(fast)
        out["G1_speed_graph_ge_1.15x_orig"] = verdict(ratio >= 1.15)
        out["G1_speed_ratio_passes_2_on"] = round(ratio, 3)
    else:
        out["G1_speed_graph_ge_1.15x_orig"] = "MISSING"
    profile = runs.get("R0_profile_orig", {}).get("profile")
    valid = profile and profile["gpu_kernel_ms_per_step"] > 0  # 0.0 means the profiler recorded no kernel time: not a measurement
    out["R0_graph_worth_it_gpu_kernel_le_0.87_step"] = verdict(profile["gpu_kernel_ms_per_step"] <= 0.87 * profile["wall_ms"]) if valid else "MISSING"
    attribution = diff("R1_front_graph_padded", "R1_front_eager_padded")
    out["INFO_front_graph_padded_equals_eager_padded_bitwise"] = attribution.get("bitwise", "MISSING")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--i-have-approval", action="store_true")
    parser.add_argument("--only", nargs="*", choices=("R0", "R1", "R2"))
    parser.add_argument("--names", nargs="*", help="rerun only these step names; earlier results in results.json are kept")
    parser.add_argument("--budget-min", type=float, default=60)
    options = parser.parse_args()
    plan = [(g, n, s) for g, n, s in STEPS if (not options.only or g in options.only) and (not options.names or n in options.names)]
    if options.dry_run:
        print(f"output dir {OUT}; env {{TGT_RSS_LIMIT_GB, TGT_VRAM_LIMIT_GB, C1_MEMFRAC}} = "
              f"{ENV['TGT_RSS_LIMIT_GB']}, {ENV['TGT_VRAM_LIMIT_GB']}, {ENV['C1_MEMFRAC']}")
        for group, name, spec in plan:
            print(f"[{group}] {name}: " + " ".join(command(name, spec)))
        return 0
    if not options.i_have_approval:
        print("REFUSED: pass --i-have-approval (the owner of the GPU must approve this window)")
        return 2
    guard()
    OUT.mkdir(parents=True, exist_ok=True)
    results_path = OUT / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else dict(runs={})
    started = time.time()
    try:
        for group, name, spec in plan:
            if time.time() - started > options.budget_min * 60:
                results["budget_stop_before"] = name
                break
            results["runs"][name] = run_step(name, spec)
            results_path.write_text(json.dumps(results, indent=1))
            print(name, "exit", results["runs"][name]["exit"], results["runs"][name]["wall_s"], "s", flush=True)
        results["analysis"] = analyse(results)
        results["gates"] = gates(results)
        print(json.dumps(results["gates"], indent=1), flush=True)
        results_path.write_text(json.dumps(results, indent=1))
    finally:
        (OUT / "gpu_done.flag").write_text(json.dumps(dict(status="done", results=str(results_path), finished=time.strftime("%Y-%m-%d %H:%M:%S"))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
