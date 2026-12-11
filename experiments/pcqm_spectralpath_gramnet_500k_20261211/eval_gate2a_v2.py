"""Gate 2A-v2 evaluator: final_ema.pt on the 50K dev rows [500000, 550000), strict FP32 (TF32 off), pure-2D forward.

Writes gate2a_v2.json (+ dev_predictions.npz). Verdict rules: gate2a_v2_prereg.json (registered before the 500K run).
Zero-shot M2: accepted M2_sigma015 final_ema.pt fed the SERVED distances sqrt(max(d2, 0)) of K3 (no MDS, no refinement).
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spectralpath as sp  # noqa: E402
import bench  # noqa: E402
import data  # noqa: E402
from sidecar import sha256_file, to_device  # noqa: E402

M2_DIR = "D:/molgap-artifacts/tgt-neural-dist-500k-20261204/retrieved_stage2_v1/tgt_m2_500k/M2_sigma015"
M2_SHA_PREFIX = "00165a4e"
GATES = dict(spd1=0.021, spd2=0.035, spd3=0.140, spd4=0.225, spd5plus=0.460, rmsd=0.77, clash=0.0001, overlap=0.005, zero_shot_m2_meV=126.0)
GATE2A_SPD4_A = 0.2323  # the borrowed 9-layer Gate 2A result this architecture must beat
KILL_ZERO_SHOT_MEV = 140.15  # worse than M2 on expected M1 distances
PARAM_LIMIT, LATENCY_KILL_MS = 2_200_000, 0.080
LATENCY_SWEEP = (15, 19, 24, 31, 32, 33, 50)


def load_model(path, device="cuda"):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model = sp.SpectralPathGramNet(**saved["identity"]["model_cfg"]).to(device)
    model.load_state_dict(saved["model"], strict=True)
    return model.eval(), saved


@torch.no_grad()
def latency_report(model, dev, dev_batches, device="cuda"):
    before = bench.gpu_state()
    out = dict(gpu=torch.cuda.get_device_name(), gpu_before=before, batch_size=256, cpu_threads_torch=torch.get_num_threads(),
               tf32=dict(matmul=bool(torch.backends.cuda.matmul.allow_tf32), cudnn=bool(torch.backends.cudnn.allow_tf32)))
    sweep = {}
    for n in LATENCY_SWEEP:
        cpu, source, unique = bench.sweep_batch(dev, n)
        batch = to_device(cpu, device)
        sweep[str(n)] = dict(ms_per_mol=1000 * bench.forward_time(lambda: model(batch)) / 256, source=source, dev_unique=unique)
    out["sweep_N"] = sweep
    per_batch = []
    for cpu, rows in dev_batches[::max(1, len(dev_batches) // 40)]:
        batch = to_device(cpu, device)
        per_batch.append(1000 * bench.forward_time(lambda: model(batch), repeats=5, warmup=2) / len(rows))
    out["dev_median_ms_per_mol"] = float(np.median(per_batch))
    torch.cuda.synchronize()
    time.sleep(3.0)  # let our own last kernels leave nvidia-smi's utilisation window
    out["gpu_after"] = bench.gpu_state()
    out["valid"] = bool(before.get("busy") is False and out["gpu_after"].get("busy") is False)
    if not out["valid"]:
        out["status"] = "invalid_gpu_busy"
    return out


@torch.no_grad()
def pure2d_check(model, dev_batches, device="cuda", n_batches=3):
    """Max |difference| of served outputs with `pos` present+random vs absent (deterministic kernels)."""
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    worst, noise = 0.0, 0.0
    gen = torch.Generator(device="cpu").manual_seed(0)
    try:
        for cpu, _ in dev_batches[:n_batches]:
            batch = to_device(cpu, device)
            ref, again = model(batch), model(batch)
            noise = max(noise, float((ref["d2"] - again["d2"]).abs().max()))
            del batch.pos
            absent = model(batch)
            batch.pos = (torch.randn(cpu.pos.shape, generator=gen) * 10).to(device)
            mutated = model(batch)
            worst = max(worst, float((ref["d2"] - absent["d2"]).abs().max()), float((ref["d2"] - mutated["d2"]).abs().max()),
                        float((ref["x"] - mutated["x"]).abs().max()))
    finally:
        torch.use_deterministic_algorithms(previous)
    return worst, noise


def verdict(m, zero_shot, contract):
    kill, hold = [], []
    if not (np.isfinite(m["mae_spd1"]) and m["finite_coordinates"]):
        kill.append("non_finite_coordinates")
    if m["mae_spd4"] > GATE2A_SPD4_A:
        kill.append("spd4_not_better_than_gate2a_0.2323")
    if m["clash_lt1.2_rate"] > 0.02:
        kill.append("clash_rate_gt_2pct")
    if m["overlap_lt0.3_mol_rate"] > 0.01:
        kill.append("coordinate_collapse_overlap_gt_1pct")
    if zero_shot > KILL_ZERO_SHOT_MEV:
        kill.append("zero_shot_m2_worse_than_expected_d_m1")
    if kill:
        return "KILL", kill, hold
    for key, gate in (("mae_spd1", "spd1"), ("mae_spd2", "spd2"), ("mae_spd3", "spd3"), ("mae_spd4", "spd4"), ("mae_spd5plus", "spd5plus"),
                      ("rmsd_o3_mean", "rmsd")):
        if not m[key] <= GATES[gate]:
            hold.append(f"{key}_gt_{GATES[gate]}")
    if not m["clash_lt1.2_rate"] < GATES["clash"]:
        hold.append("clash_rate_not_below_0.01pct")
    if not m["overlap_lt0.3_mol_rate"] < GATES["overlap"]:
        hold.append("overlap_rate_not_below_0.5pct")
    if zero_shot > GATES["zero_shot_m2_meV"]:
        hold.append("zero_shot_m2_gt_126_meV")
    hold += ["contract_" + k for k, ok in contract.items() if not ok]
    return ("PASS" if not hold else "HOLD"), kill, hold


@torch.no_grad()
def run(ckpt, out_dir, dev_rows=None, latency=True, device="cuda", m2_dir=M2_DIR):
    sp.strict_fp32()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, saved = load_model(ckpt, device)
    dev = data.load("development", rows=dev_rows)
    dev_batches = dev.batches(256)
    from models import TGTNet
    m2 = TGTNet("m2").to(device)
    m2_path = Path(m2_dir) / "final_ema.pt"
    m2_sha = sha256_file(m2_path)
    if not m2_sha.startswith(M2_SHA_PREFIX):
        raise ValueError(f"M2 checkpoint SHA differs: {m2_sha}")
    m2.load_state_dict(torch.load(m2_path, map_location="cpu", weights_only=False)["model"], strict=True)
    m2.eval()
    mean, std = json.loads((Path(m2_dir) / "gate2.json").read_text())["norm"]
    accs, pred, truth, order, finite = [], [], [], [], True
    for cpu, rows in dev_batches:
        batch = to_device(cpu, device)
        acc, out, _, _ = sp.batch_geometry(model, batch)
        finite &= bool(torch.isfinite(out["x"]).all() and torch.isfinite(out["d2"]).all())
        accs.append(acc)
        mask = batch.execution_layout["mask"]
        dist = (out["d2"].clamp_min(0.0)).sqrt() * (1 - torch.eye(mask.shape[1], device=device))[None]
        gap, _ = m2(batch, delta=m2.dist_in(dist, mask))
        pred.append((gap.float() * std + mean).cpu().numpy())
        truth.append(batch.y.cpu().numpy())
        order.append(rows)
    idx = np.argsort(np.concatenate(order))
    pred, truth = np.concatenate(pred)[idx], np.concatenate(truth)[idx]
    metrics = sp.merge_geometry(accs)
    metrics["finite_coordinates"] = bool(finite)
    zero_shot = float(np.abs(pred - truth).mean() * 1000)
    params = sp.parameter_count(model)
    invariance, repeat_noise = pure2d_check(model, dev_batches, device)
    result = dict(
        format="molgap-gate2a-v2-result-v1", checkpoint=str(ckpt), checkpoint_sha256=sha256_file(ckpt),
        dev_rows=dict(start=500_000, n=dev.num_rows), prereg_sha256=hashlib.sha256((HERE / "gate2a_v2_prereg.json").read_bytes()).hexdigest(),
        precision=dict(fp32=True, tf32_matmul=bool(torch.backends.cuda.matmul.allow_tf32), tf32_cudnn=bool(torch.backends.cudnn.allow_tf32)),
        parameters=params, mutated_pos_max_abs_diff=invariance, repeat_run_max_abs_diff_deterministic=repeat_noise, geometry=metrics,
        m1_reference_mae_A=sp.M1_REFERENCE_A, gates=GATES, gate2a_spd4_A=GATE2A_SPD4_A,
        zero_shot_m2=dict(variant="M2_sigma015", m2_checkpoint=str(m2_path), m2_sha256=m2_sha, gap_mae_meV=zero_shot),
        training=dict(passes=saved.get("passes"), model_cfg=saved["identity"]["model_cfg"]))
    contract = dict(params_le_2_2m=bool(params <= PARAM_LIMIT), pure2d_invariance=bool(invariance == 0.0))
    if latency:
        result["latency"] = latency_report(model, dev, dev_batches, device)
        contract["latency_le_0.080ms_valid"] = bool(result["latency"]["valid"] and result["latency"]["dev_median_ms_per_mol"] <= LATENCY_KILL_MS)
    else:
        result["latency"] = dict(status="not_measured")
        contract["latency_le_0.080ms_valid"] = False
    result["verdict"], result["kill_reasons"], result["hold_reasons"] = verdict(metrics, zero_shot, contract)
    result["contract"] = contract
    (out_dir / "gate2a_v2.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    np.savez_compressed(out_dir / "dev_predictions.npz", source_idx=500_000 + np.arange(len(pred)), truth_eV=truth, m2_zero_shot_pred_eV=pred)
    print("GATE2A_V2 " + json.dumps(dict(verdict=result["verdict"], kill=result["kill_reasons"], hold=result["hold_reasons"],
                                         geometry=metrics, zero_shot_m2=zero_shot, params=params)), flush=True)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dev-rows", type=int, default=None)
    ap.add_argument("--no-latency", action="store_true")
    args = ap.parse_args(argv)
    run(args.checkpoint, args.out, args.dev_rows, latency=not args.no_latency)
    return 0


if __name__ == "__main__":
    sys.exit(main())
