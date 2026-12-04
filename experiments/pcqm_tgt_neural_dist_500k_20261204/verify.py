"""Local RTX 5060 verification -> verification.json. Run: `.venv\\Scripts\\python.exe verify.py [--only a,b]`.

Sections write verification.json incrementally; heavy training smokes run in fresh subprocesses (workers=0,
RSS/VRAM watchdog via environment limits). Work files live outside the repository.
"""
import engine  # noqa: F401  (sets CUBLAS_WORKSPACE_CONFIG before torch)

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from engine import HERE, LOCAL, Engine, load_config
from sidecar import Cohort, sidecar_shards, read_json, sha256_file

WORK = Path("D:/molgap-artifacts/tgt-neural-dist-500k-20261204/verify_work")
RESULT = HERE / "verification.json"
LIMITS = {"TGT_RSS_LIMIT_GB": "12", "TGT_VRAM_LIMIT_GB": "7.4"}
FULL_TOPOLOGY = Path("D:/molgap-data/pcqm_full_train_v1/store/topology/train")
STAGE1B_SUMMARY = Path("D:/molgap-artifacts/stage1b-matched-500k-20261202/output_k2/stage1b_matched_500k/summary.json")
INIT_RECIPE = HERE.parents[1] / "experiments/pcqm_gptrans_bondlocal_pairnorm_lr_500k/reference_recipe.json"
PYTHON = sys.executable


def save(section, value):
    record = json.loads(RESULT.read_text(encoding="utf-8")) if RESULT.is_file() else {}
    record[section] = value
    RESULT.write_text(json.dumps(record, indent=1, default=float), encoding="utf-8")
    print(f"[verify] {section}: {json.dumps(value, default=float)[:400]}", flush=True)


def shards():
    return sidecar_shards(LOCAL["sidecar_dir"], LOCAL["train_manifest"], LOCAL["dev_manifest"], LOCAL["dev_dir"])


def run(script, *args, check=True):
    env = dict(os.environ, **LIMITS)
    cmd = [PYTHON, str(HERE / script), *map(str, args)]
    t = time.perf_counter()
    done = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd=HERE)
    if check and done.returncode:
        raise RuntimeError(f"{script} failed ({done.returncode}):\n{done.stdout[-1500:]}\n{done.stderr[-2500:]}")
    return done, time.perf_counter() - t


def read_log(directory):
    return [json.loads(line) for line in (Path(directory) / "train_log.jsonl").read_text().splitlines()]


# ------------------------------------------------------------------ 1. alignment
def alignment():
    from torch_geometric.data import Data  # noqa: F401
    from molgap.packed_graph_dataset import PackedGraphDataset
    s = shards()
    train, dev = Cohort(LOCAL["fixed"], s, "train"), Cohort(LOCAL["fixed"], s, "development")
    topology_ok, shard_rows = [], []
    train_manifest, dev_manifest = read_json(LOCAL["train_manifest"]), read_json(LOCAL["dev_manifest"])
    bound = {r["file"]: r["sha256"] for r in train_manifest["topology"] + dev_manifest["topology"]}
    for k in range(11):
        cohort, first = (train, 0) if k < 10 else (dev, 10)
        lo, hi = (k - first) * 50_000, (k - first + 1) * 50_000
        path = FULL_TOPOLOGY / f"train_shard_{k:04d}.pt"
        full = PackedGraphDataset(path, mmap=True).topology_only()
        fx, fp = full._data.x.numpy(), full.slices["x"].numpy()
        a, b = cohort.xptr[lo], cohort.xptr[hi]
        x_equal = bool(np.array_equal(cohort.x[a:b], fx.astype(np.int32)) and np.array_equal(cohort.xptr[lo:hi + 1] - a, fp))
        ep = full.slices["edge_index"].numpy()
        mol_full = np.repeat(np.arange(50_000), np.diff(ep))
        full_edges = np.concatenate([mol_full[None], full._data.edge_index.numpy(), full._data.edge_attr.numpy().T])
        ea, eb = cohort.eptr[lo], cohort.eptr[hi]
        mol_fix = np.repeat(np.arange(50_000), np.diff(cohort.eptr[lo:hi + 1]))
        fix_edges = np.concatenate([mol_fix[None], cohort.edge[:, ea:eb], cohort.bond[ea:eb].T])
        edges_equal = bool(np.array_equal(full_edges[:, np.lexsort(full_edges[::-1])],
                                          fix_edges[:, np.lexsort(fix_edges[::-1])]))
        sha_bound = sha256_file(path) == bound[f"store/topology/train/train_shard_{k:04d}.pt"]
        shard_rows.append(dict(shard=k, atoms=int(b - a), x_equal=x_equal, edges_equal=edges_equal, bound_topology_sha=sha_bound))
        topology_ok.append(x_equal and edges_equal and sha_bound)
    out = dict(train=train.alignment, dev=dev.alignment, per_shard=shard_rows, all_topology_identical=all(topology_ok),
               fixed_manifest_sha256=sha256_file(Path(LOCAL["fixed"]) / "manifest.json"),
               data_dir_note="D:/molgap-data/pcqm_fixed_500k_v1 contains only manifest.json; shards read from the "
                             "same-manifest copy under D:/molgap-artifacts/stage1b-matched-500k-20261202/fixed")
    out["pass"] = bool(all(topology_ok) and not any(
        out[r][key] for r in ("train", "dev") for key in ("source_idx_mismatch", "atom_offset_mismatch", "nan_on_valid", "sha_mismatch")))
    out["max_heavy_atoms"] = int(max(np.diff(train.xptr).max(), np.diff(dev.xptr).max()))
    save("alignment", out)
    return train, dev


# ------------------------------------------------------------------ 2. noise audit
def noise_audit(train):
    from noise import audit, audit_rows
    rows = audit_rows(train)
    result = audit(train, rows)
    ratios = {name: {k: v["per_axis_rms"] / float(k.split("sigma")[1]) for k, v in s["noise"].items()}
              for name, s in result.items()}
    worst = max(r for table in ratios.values() for r in table.values())
    cfg = load_config("stage2")
    save("noise_audit", dict(
        molecules=int(len(rows)), strata={n: s["molecules"] for n, s in result.items()},
        note="PCQM4Mv2 graphs are heavy-atom only with <= 20 atoms; no 40-50 atom molecule exists (that count includes H).",
        results=result, rms_over_sigma=ratios, worst_rms_over_sigma=worst, explosion=bool(worst > 1.25),
        locked_default=dict(normalize=cfg["noise_normalize"], sigma=cfg["noise_sigma"], nu=cfg["noise_nu"],
                            rule="row-L2 normalization gives per-axis std exactly sigma at any density; sigma at the top of "
                                 "the preregistered [0.10, 0.20] range keeps non-bonded noise MAE (~0.21 A) below the "
                                 "topological lookup baseline (>=4 bond MAE ~0.49 A); re-tune only inside that range after Gate 1")))


# ------------------------------------------------------------------ 3. invariants
def invariants():
    from models import PARAMS, TGTNet, assert_no_batchnorm, weight_hash
    torch.manual_seed(42)
    m1, m2 = TGTNet("m1"), TGTNet("m2")
    backbone_hash = weight_hash(m1.backbone)
    recipe = json.loads(INIT_RECIPE.read_text())["initialization_sha256"] if INIT_RECIPE.is_file() else None
    from molgap.v4_runtime import state_dict_sha256
    torch.manual_seed(42)
    from models import bare_backbone
    init_hash = state_dict_sha256(bare_backbone().state_dict())
    save("invariants", dict(
        backbone_params=sum(p.numel() for p in m1.backbone.parameters()), expected=PARAMS,
        zero_batchnorm=bool(assert_no_batchnorm(m1) and assert_no_batchnorm(m2)),
        backbone_init_sha256=init_hash, gptt_500k_recipe_init_sha256=recipe,
        init_matches_gptt_500k=bool(init_hash == recipe), m1_total_params=sum(p.numel() for p in m1.parameters()),
        m2_total_params=sum(p.numel() for p in m2.parameters()), seeded_backbone_equals_fresh_seed42=bool(backbone_hash == init_hash)))


# ------------------------------------------------------------------ 4. stage 1
def baseline_timing(train, norm, rows):
    """GPT-T gap-only passes on the same slice with the same engine: the denominator of the head overhead ratio."""
    import torch.nn.functional as F
    from models import TGTNet

    class GapTask:
        def __init__(self):
            self.model = TGTNet("m1").cuda()

        identity = lambda self: dict(task="gap")  # noqa: E731
        extra_state = lambda self: {}  # noqa: E731
        load_extra_state = lambda self, s: None  # noqa: E731

        def loss(self, batch, r, step):
            gap, _ = self.model(batch)
            l1 = F.l1_loss(gap.float(), (batch.y - norm[0]) / norm[1])
            return l1, dict(l1=l1.detach())

        def evaluate(self):
            return {}

    torch.manual_seed(42)
    cfg = dict(load_config("stage1"), rows=rows, dev_rows=None, passes=2, warmup=1)
    eng = Engine(GapTask(), cfg, WORK / "baseline_gap")
    eng.run(train.batches(256))
    return read_log(WORK / "baseline_gap")


def stage1_smoke(train, norm):
    rows, dev = 51_200, 5_120
    out, args = {}, ["--rows", rows, "--dev-rows", dev, "--passes", 2]
    for arm in ("M1_molmean", "M1_softbin"):
        _, secs = run("stage1_train.py", "--arm", arm, *args, "--out", WORK / "s1")
        log = read_log(WORK / "s1" / arm)
        gate = json.loads((WORK / "s1" / arm / "gate1.json").read_text())
        out[arm] = dict(wall_s=secs, passes=[{k: r[k] for k in ("train_seconds", "eval_seconds", "rss_gb", "vram_peak_gb",
                        "train_ce_molmean", "train_ce_pairmean", "dev_mae_ge4", "dev_lookup_mae_ge4", "dev_lookup_mae_all",
                        "dev_lookup_ce_pair", "dev_ce_pair", "dev_overflow_rate", "live_dev_mae_ge4", "live_dev_ce_pair",
                        "live_dev_overflow_rate")} for r in log],
                        lookup_baseline=dict(mae_all=gate["metrics"]["lookup_mae_all"], mae_ge4=gate["metrics"]["lookup_mae_ge4"],
                                             ce_pair=gate["metrics"]["lookup_ce_pair"], by_spd=gate["metrics"]["by_spd"]))
        out[arm]["rss_flat"] = bool(abs(log[1]["rss_gb"] - log[0]["rss_gb"]) < 0.15)
        # Wiring check only (2 passes, 51K rows): with EMA warmup both weight views should already beat the lookup on >= 4 bonds.
        last = log[-1]
        out[arm]["ema_beats_lookup_ge4"] = bool(last["dev_mae_ge4"] < last["dev_lookup_mae_ge4"])
        out[arm]["live_beats_lookup_ge4"] = bool(last["live_dev_mae_ge4"] < last["dev_lookup_mae_ge4"])
    gap = baseline_timing(train, norm, rows)
    ratio = out["M1_molmean"]["passes"][1]["train_seconds"] / gap[1]["train_seconds"]
    out["gap_only_pass2_s"], out["head_overhead_ratio"] = gap[1]["train_seconds"], ratio
    out["lookup_sane"] = bool(0.05 < out["M1_molmean"]["lookup_baseline"]["mae_all"] < 1.0)
    save("stage1_smoke", out)


def projection(memory=None):
    """Kaggle T4 hours from MEASURED T4 GPT-T passes (stage1b scratch arms, FP32 B256) x measured head overhead."""
    summary = json.loads(STAGE1B_SUMMARY.read_text())["scratch_500k"]["passes"]
    t4_train = float(np.mean([p["train_seconds"] for p in summary[5:]]))
    t4_eval = float(np.mean([p["evaluation_seconds"] for p in summary[5:]]))
    s1 = json.loads(RESULT.read_text())["stage1_smoke"]
    ratio = s1["head_overhead_ratio"]
    # Dev pass: forward plus SPD and pair metrics; 5K-row eval time scaled to 50K and the stage1b T4/5060 factor (2.0).
    dev_eval_t4 = s1["M1_molmean"]["passes"][1]["eval_seconds"] * 10 * 2.0  # eval_seconds already covers the live + EMA dev passes
    per_pass = t4_train * ratio + max(dev_eval_t4, t4_eval)
    hours = (60 * per_pass + 300) / 3600
    cross = (s1["M1_molmean"]["passes"][1]["train_seconds"] * (500_000 / 51_200) * 2.0 + dev_eval_t4) * 60 / 3600
    save("projection", dict(t4_gptt_train_s_per_pass=t4_train, t4_gptt_eval_s=t4_eval, head_overhead_ratio=ratio,
                            t4_pass_seconds=per_pass, stage1_hours_60_passes=hours,
                            cross_check_5060_x2_hours=cross, budget_cap_hours=8.5, within_cap=bool(max(hours, cross) <= 8.5),
                            basis="T4 stage1b scratch_500k passes 6-60 (FP32 B256) x head ratio measured on RTX 5060"))


def precision_benchmark():
    """FP16 AMP cannot run on the unmodified backbone; record the failure and the FP32 baseline numbers."""
    from models import TGTNet
    from sidecar import to_device
    rows = ["--rows", 20_480, "--dev-rows", 5_120, "--passes", 2]
    run("stage1_train.py", "--arm", "M1_molmean", *rows, "--out", WORK / "prec_fp32")
    log = read_log(WORK / "prec_fp32" / "M1_molmean")
    out = dict(fp32=dict(pass2_train_s=log[1]["train_seconds"], dev_ce_pair=log[1]["dev_ce_pair"], vram_peak_gb=log[1]["vram_peak_gb"],
                         finite=bool(all(np.isfinite([r["train_ce_pairmean"], r["dev_ce_pair"], r["grad_norm"]]).all() for r in log))))
    _, dev, _ = _cohorts_small()
    model = TGTNet("m1").cuda().eval()
    batch = to_device(dev.batches(64)[0][0])
    try:
        with torch.autocast("cuda", dtype=torch.float16):
            model(batch)
        out["fp16"] = dict(runs=True)
    except RuntimeError as error:
        out["fp16"] = dict(runs=False, error=str(error).splitlines()[0],
                           where="molgap/gptrans_bond_local.py update.index_add_ (fp32 buffer, fp16 message); fixing it needs a src/molgap edit")
    out["choice"] = ("fp32 (T4 has no bf16; fp16 autocast fails in the stock backbone; baselines 101.97 / 100.27 meV are also fp32); "
                     "engine rejects any other precision")
    save("precision", out)


def gate1_local_cli():
    """The desktop post-retrieval Gate 1 entrypoint on the smoke M1 (200 ETKDG molecules; the real run uses 5000)."""
    out = WORK / "gate1_full.json"
    _, secs = run("eval_gates.py", "--gate1-local", "--ckpt", WORK / "s1" / "M1_molmean" / "final_ema.pt", "--out", out,
                  "--n-etkdg", 200, "--lookup-rows", 20_480, "--dev-rows", 5_120)
    record = json.loads(out.read_text())
    save("gate1_local_cli", dict(
        command="eval_gates.py --gate1-local --ckpt final_ema.pt --out gate1_full.json --n-etkdg 5000 (verify: 200, dev 5,120 rows)",
        wall_s=secs, keys=sorted(record), verdict=record["verdict"], overflow_rate=record["metrics"]["overflow_rate"],
        reduction_ge4=record["metrics"]["reduction_ge4"], etkdg=record["etkdg"],
        note="smoke-trained M1: numbers are wiring checks only; ETKDG here is unoptimized (no MMFF)"))


def _cohorts_small():
    s = shards()
    train, dev = Cohort(LOCAL["fixed"], s, "train", rows=20_480), Cohort(LOCAL["fixed"], s, "development", rows=5_120)
    return train, dev, (float(train.labels.mean()), float(train.labels.std()))


def kill_resume():
    base = ["--arm", "M1_molmean", "--rows", 10_240, "--dev-rows", 2_560, "--passes", 3, "--deterministic"]
    run("stage1_train.py", *base, "--out", WORK / "kr_full")
    out_dir = WORK / "kr_kill"
    env = dict(os.environ, **LIMITS)
    cmd = [PYTHON, str(HERE / "stage1_train.py"), *map(str, base), "--out", str(out_dir)]
    proc = subprocess.Popen(cmd, env=env, cwd=HERE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    log = out_dir / "M1_molmean" / "train_log.jsonl"
    while proc.poll() is None and not (log.is_file() and len(log.read_text().splitlines()) >= 1):
        time.sleep(0.2)
    proc.kill()  # hard kill during pass 2
    proc.wait()
    completed_at_kill = len(log.read_text().splitlines())
    run("stage1_train.py", *base, "--out", out_dir)
    a = torch.load(WORK / "kr_full" / "M1_molmean" / "final_ema.pt", weights_only=False)["model"]
    b = torch.load(out_dir / "M1_molmean" / "final_ema.pt", weights_only=False)["model"]
    diffs = {k: float((a[k].float() - b[k].float()).abs().max()) for k in a}
    la, lb = read_log(WORK / "kr_full" / "M1_molmean"), read_log(out_dir / "M1_molmean")
    save("kill_resume", dict(completed_passes_at_kill=completed_at_kill, bit_exact=bool(max(diffs.values()) == 0.0),
                             max_abs_diff=max(diffs.values()), tensors=len(diffs),
                             train_ce_identical=bool([r["train_ce_pairmean"] for r in la] == [r["train_ce_pairmean"] for r in lb]),
                             deterministic_mode="torch.use_deterministic_algorithms(True, warn_only=True) + CUBLAS_WORKSPACE_CONFIG; "
                                                "seeds derived per (seed, pass, step), so no RNG state is needed to resume"))


def memprobe(args):
    import psutil
    t = time.perf_counter()
    s = shards()
    train = Cohort(LOCAL["fixed"], s, "train")
    after_load = psutil.Process().memory_info().rss / 1e9
    batches = train.batches(256)
    print(json.dumps(dict(load_s=time.perf_counter() - t, rss_after_load_gb=after_load,
                          rss_after_batches_gb=psutil.Process().memory_info().rss / 1e9, batches=len(batches))))


def full_memory():
    done, _ = run("verify.py", "--memprobe")
    save("full_500k_host_memory", json.loads(done.stdout.strip().splitlines()[-1]))


# ------------------------------------------------------------------ 5. stage 2 / 3
def stage2_smoke(norm):
    from stage2_train import Stage2Task
    from models import TGTNet
    s = shards()
    train, dev = Cohort(LOCAL["fixed"], s, "train", rows=25_600), Cohort(LOCAL["fixed"], s, "development", rows=5_120)
    cfg = dict(load_config("stage2"), rows=25_600, dev_rows=5_120, passes=1, warmup=0, lr=1e-3)
    torch.manual_seed(42)
    task = Stage2Task(cfg, norm, dev.batches(256))
    batches = train.batches(256)
    from sidecar import to_device
    probe = [to_device(batches[i][0]) for i in (0, 20, 50, 80)]
    before = [task.grad_ratio(b, 7 + i) for i, b in enumerate(probe)]
    eng = Engine(task, cfg, WORK / "s2")
    eng.run(batches)
    after = [task.grad_ratio(b, 7 + i) for i, b in enumerate(probe)]
    log = read_log(WORK / "s2")[0]
    ema_ok = all(not t.requires_grad and t.grad_fn is None for t in eng.ema.state_dict().values())
    mean = lambda rows: float(np.mean([r[0] for r in rows]))  # noqa: E731
    ratio = mean(after)
    save("stage2_smoke", dict(steps=len(batches), grad_ratio_aux_over_main_init=mean(before), grad_ratio_aux_over_main_after_100=ratio,
                              grad_norm_main_aux_after=[float(np.mean([r[1] for r in after])), float(np.mean([r[2] for r in after]))],
                              ratio_in_0p1_to_0p5=bool(0.1 <= ratio <= 0.5), lambda_denoise=cfg["lambda_denoise"],
                              finite=bool(np.isfinite(log["train_gap_l1"]) and np.isfinite(log["train_denoise_ce"]) and np.isfinite(log["grad_norm"])),
                              ema_requires_grad_false=ema_ok, train_gap_l1=log["train_gap_l1"], train_denoise_ce=log["train_denoise_ce"],
                              dev_clean_dft_mae_meV=log["dev_clean_dft_mae_meV"], pass_seconds=log["train_seconds"],
                              noise=dict(normalize=cfg["noise_normalize"], sigma=cfg["noise_sigma"])))
    from eval_gates import gate2
    task.model.load_state_dict(torch.load(WORK / "s2" / "final_ema.pt", weights_only=False)["model"])
    controls = gate2(task.model, task.dev, norm, controls=True)
    controls["note"] = "1 smoke pass: wiring check of the zero / shuffled 3D-channel controls only"
    out = json.loads(RESULT.read_text())["stage2_smoke"]
    out["gate2_controls"] = controls
    save("stage2_smoke", out)
    return eng


def stage3_smoke(norm):
    s1 = WORK / "s1" / "M1_molmean" / "final_ema.pt"
    s2 = WORK / "s2" / "final_ema.pt"
    done, secs = run("stage3_train.py", "--rows", 5_120, "--dev-rows", 5_120, "--passes", 1, "--m1", s1, "--m2", s2, "--out", WORK / "s3")
    log = read_log(WORK / "s3" / "M3")[0]
    gate = json.loads((WORK / "s3" / "M3" / "gate3.json").read_text())
    from models import FrozenSampler, TGTNet, weight_hash
    from sidecar import to_device_pure2d
    m1 = TGTNet("m1").cuda()
    m1.load_state_dict(torch.load(s1, weights_only=False)["model"])
    sampler = FrozenSampler(m1)
    _, dev, _ = _cohorts_small()
    cpu = dev.batches(64)[3][0]
    base = sampler.distances(to_device_pure2d(cpu), stochastic=False)
    from eval_gates import distance_spread
    torch.manual_seed(0)
    spread = distance_spread(sampler, [cpu], 8, "sample")
    argmax_spread = distance_spread(sampler, [cpu], 8, "argmax")
    stack = torch.stack([sampler.distances(to_device_pure2d(cpu), stochastic=True, mode="sample") for _ in range(2)])
    det_equal = bool(torch.equal(sampler.distances(to_device_pure2d(cpu), False), base))
    symmetric = bool(torch.equal(stack[0], stack[0].transpose(1, 2)))
    sampler.assert_unchanged()
    save("stage3_smoke", dict(
        steps=5_120 // 256, m1_sha256_before_after_equal=bool(log["m1_unchanged"]),
        m1_sha256=gate["m1_sha256"], m1_sha256_recomputed=weight_hash(m1), k8_sample_distance_std_angstrom=spread,
        k8_argmax_distance_std_angstrom=argmax_spread, k8_sample_spread_ok=bool(spread >= 0.15),
        m1_sha256_invariant=bool(gate["m1_sha256"] == weight_hash(m1) == log_sha(s1)),
        gate3_k8_sample_distance_std_angstrom=gate["k8_sample_distance_std_angstrom"], k1_deterministic_repeatable=det_equal, distances_symmetric=symmetric,
        k1_mae_meV=gate["mae_k1_single_meV"], headline=gate["headline"], k8_sample_m1_m2_dropout_mean_mae_meV=gate["mae_k8_sample_m1_m2_dropout_mean_meV"],
        k8_sample_m1_m2_dropout_median_mae_meV=gate["mae_k8_sample_m1_m2_dropout_median_meV"],
        k8_sample_m1_only_dropout_mean_mae_meV=gate["mae_k8_sample_m1_only_dropout_mean_meV"],
        k8_argmax_m1_m2_dropout_mean_mae_meV=gate["mae_k8_argmax_m1_m2_dropout_mean_meV"], latency=gate["latency"],
        finite=bool(np.isfinite(log["train_gap_l1"]) and np.isfinite(log["grad_norm"])), wall_s=secs,
        note="smoke weights are barely trained: only wiring, finiteness and invariances are checked, not accuracy"))


def log_sha(path):
    """M1 weight hash straight from the Stage 1 checkpoint tensors (independent of the Stage 3 process)."""
    from models import TGTNet, weight_hash
    m1 = TGTNet("m1")
    m1.load_state_dict(torch.load(path, weights_only=False, map_location="cpu")["model"])
    return weight_hash(m1)


SECTIONS = ("alignment", "invariants", "noise", "stage1", "etkdg", "projection", "precision", "kill_resume", "memory", "stage2", "stage3")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=",".join(SECTIONS))
    parser.add_argument("--memprobe", action="store_true")
    args = parser.parse_args()
    if args.memprobe:
        return memprobe(args)
    WORK.mkdir(parents=True, exist_ok=True)
    want = args.only.split(",")
    if RESULT.is_file():  # drop records of removed or superseded checks so a stale failure cannot contradict the protocol
        record = json.loads(RESULT.read_text(encoding="utf-8"))
        for key in ("stage2_grad_ratio_flag", "etkdg_smoke", "staging"):
            record.pop(key, None)
        RESULT.write_text(json.dumps(record, indent=1, default=float), encoding="utf-8")
    torch.manual_seed(42)
    train = dev = None
    if "alignment" in want or "noise" in want or "stage1" in want:
        train, dev = alignment() if "alignment" in want else (Cohort(LOCAL["fixed"], shards(), "train"), None)
    s = shards()
    small_train = Cohort(LOCAL["fixed"], s, "train", rows=51_200)
    norm = (float(train.labels.mean(dtype=np.float64)), float(train.labels.std(dtype=np.float64))) if train is not None else \
        (lambda t: (float(t.labels.mean(dtype=np.float64)), float(t.labels.std(dtype=np.float64))))(Cohort(LOCAL["fixed"], s, "train"))
    if "invariants" in want:
        invariants()
    if "noise" in want:
        noise_audit(train)
    if "stage1" in want:
        stage1_smoke(small_train, norm)
    if "etkdg" in want:
        gate1_local_cli()
    if "projection" in want:
        projection()
    if "precision" in want:
        precision_benchmark()
    if "kill_resume" in want:
        kill_resume()
    if "memory" in want:
        full_memory()
    if "stage2" in want:
        stage2_smoke(norm)
    if "stage3" in want:
        stage3_smoke(norm)


if __name__ == "__main__":
    main()
