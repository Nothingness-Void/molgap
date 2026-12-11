"""Gate 2A evaluator: final_ema.pt on the 50K dev rows [500000, 550000), strict FP32 (TF32 off), pure-2D forward.

Writes gate2a.json (+ dev_predictions.npz). Verdict rules: gate2a_prereg.json (registered before training).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coordgen as cg  # noqa: E402
from bench import forward_time, gpu_state, sweep_batch  # noqa: E402
from sidecar import Cohort, sha256_file, sidecar_shards, to_device  # noqa: E402

M2_DIR = "D:/molgap-artifacts/tgt-neural-dist-500k-20261204/retrieved_stage2_v1/tgt_m2_500k/M2_sigma015"
M2_SHA_PREFIX = "00165a4e"
M2_EXPECTED_D_M1_MEV, M2_MDS_M1_MEV = 140.15, 126.61
LATENCY_SWEEP = (15, 19, 24, 30, 40, 50)
LATENCY_LIMIT_MS = 0.35
PARAM_LIMIT = 6_500_000
HERE = Path(__file__).resolve().parent
DATA = dict(fixed="D:/molgap-artifacts/stage1b-matched-500k-20261202/fixed",
            sidecar_dir="D:/molgap-artifacts/dft_sidecar_500k_v3_20261121",
            train_manifest="D:/molgap-artifacts/dft_sidecar_500k_v3_20261121/manifest.json",
            dev_dir="D:/molgap-artifacts/dft_dev_sidecar_500k_550k_20261123",
            dev_manifest="D:/molgap-artifacts/dft_dev_sidecar_500k_550k_20261123/manifest.json")


def load_dev(dev_rows=None):
    shards = sidecar_shards(DATA["sidecar_dir"], DATA["train_manifest"], DATA["dev_manifest"], DATA["dev_dir"])
    return Cohort(DATA["fixed"], shards, "development", rows=dev_rows)


def load_generator(path, device="cuda"):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    cfg = saved["identity"]["model_cfg"]
    model = cg.CoordGen(**cfg).to(device)
    model.load_state_dict(saved["model"], strict=True)
    return model.eval(), saved


@torch.no_grad()
def latency_report(model, dev, dev_batches, device="cuda"):
    state_before = gpu_state()
    out = dict(gpu=torch.cuda.get_device_name(), gpu_before=state_before, tf32=dict(
        matmul=bool(torch.backends.cuda.matmul.allow_tf32), cudnn=bool(torch.backends.cudnn.allow_tf32)), batch_size=256)
    sweep = {}
    for n in LATENCY_SWEEP:
        cpu, source, unique = sweep_batch(dev, n)  # dev has only N <= 19: larger N are synthetic chain+ring graphs
        batch = to_device(cpu, device)
        sweep[str(n)] = dict(ms_per_mol=1000 * forward_time(lambda: model(batch)) / 256, source=source, dev_unique=unique, atoms=n)
    out["sweep_N"] = sweep
    per_batch = []
    for cpu, rows in dev_batches[::max(1, len(dev_batches) // 40)]:
        batch = to_device(cpu, device)
        per_batch.append(1000 * forward_time(lambda: model(batch), repeats=5, warmup=2) / len(rows))
    out["dev_median_ms_per_mol"] = float(np.median(per_batch))
    out["dev_batches_timed"] = len(per_batch)
    out["gpu_after"] = gpu_state()
    out["valid"] = bool(state_before.get("busy") is False and out["gpu_after"].get("busy") is False)
    if not out["valid"]:
        out["status"] = "invalid_gpu_busy"
    return out


@torch.no_grad()
def pure2d_check(model, dev_batches, device="cuda", n_batches=3):
    """Max |difference| of generated coordinates with `pos` present+random vs absent, under deterministic kernels
    (CUDA index_add_ is order-nondeterministic in default mode, ~1e-6 run-to-run noise even for identical inputs)."""
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    worst, noise = 0.0, 0.0
    gen = torch.Generator(device="cpu").manual_seed(0)
    try:
        for cpu, _ in dev_batches[:n_batches]:
            batch = to_device(cpu, device)
            ref, _, _ = model(batch)
            again, _, _ = model(batch)
            noise = max(noise, float((ref - again).abs().max()))
            del batch.pos  # absent
            a, _, _ = model(batch)
            batch.pos = (torch.randn(cpu.pos.shape, generator=gen) * 10).to(device)
            b, _, _ = model(batch)
            worst = max(worst, float((ref - a).abs().max()), float((ref - b).abs().max()))
    finally:
        torch.use_deterministic_algorithms(previous)
    return worst, noise


def verdict(m, zero_shot, contract):
    ref = cg.M1_REFERENCE_A
    kill, hold = [], []
    if not np.isfinite(m["mae_spd1"]):
        kill.append("non_finite_coordinates")
    if m["mae_spd3"] > 1.10 * ref["3"] or m["mae_spd4"] > 1.10 * ref["4"]:
        kill.append("spd3_or_spd4_more_than_10pct_worse_than_m1")
    if m["clash_lt1.2_rate"] > 0.02:
        kill.append("clash_rate_gt_2pct")
    if m["overlap_lt0.3_mol_rate"] > 0.01:
        kill.append("coordinate_collapse_overlap_gt_1pct")
    if zero_shot > M2_EXPECTED_D_M1_MEV:
        kill.append("zero_shot_m2_worse_than_expected_d_m1")
    if kill:
        return "KILL", kill, hold
    if not m["mae_spd1"] < 0.035:
        hold.append("spd1_not_below_0.035")
    if m["mae_spd3"] > ref["3"] or m["mae_spd4"] > ref["4"]:
        hold.append("spd3_or_spd4_worse_than_m1_within_10pct")
    if not m["clash_lt1.2_rate"] < 0.005:
        hold.append("clash_rate_not_below_0.5pct")
    if zero_shot > M2_MDS_M1_MEV:
        hold.append("zero_shot_m2_between_mds_and_expected_d_m1")
    if m["overlap_lt0.3_mol_rate"] > 0.001:
        hold.append("overlap_rate_gt_0.1pct")
    for key, ok in contract.items():
        if not ok:
            hold.append("contract_" + key)
    return ("PASS" if not hold else "HOLD"), kill, hold


@torch.no_grad()
def run(ckpt, out_dir, dev_rows=None, latency=True, device="cuda"):
    cg.strict_fp32()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, saved = load_generator(ckpt, device)
    dev = load_dev(dev_rows)
    dev_batches = dev.batches(256)
    accs, rmsd_all, row_ids = [], [], []
    m2 = None
    from models import TGTNet
    m2 = TGTNet("m2").to(device)
    m2_path = Path(M2_DIR) / "final_ema.pt"
    m2_sha = sha256_file(m2_path)
    if not m2_sha.startswith(M2_SHA_PREFIX):
        raise ValueError(f"M2 checkpoint SHA differs: {m2_sha}")
    m2.load_state_dict(torch.load(m2_path, map_location="cpu", weights_only=False)["model"], strict=True)
    m2.eval()
    mean, std = json.loads((Path(M2_DIR) / "gate2.json").read_text())["norm"]
    pred, truth, rmsd_rows, finite = [], [], [], True
    for cpu, rows in dev_batches:
        batch = to_device(cpu, device)
        acc, x, rmsd, per_mol, has = cg.batch_geometry(model, batch)
        finite &= bool(torch.isfinite(x).all())
        accs.append(acc)
        mask = batch.execution_layout["mask"]
        gap, _ = m2(batch, delta=m2.dist_in(torch.cdist(x, x), mask))
        pred.append((gap.float() * std + mean).cpu().numpy())
        truth.append(batch.y.cpu().numpy())
        rmsd_rows.append((rows, rmsd.cpu().numpy(), has.cpu().numpy()))
    rows = np.concatenate([r for r, _, _ in rmsd_rows])
    order = np.argsort(rows)
    pred, truth = np.concatenate(pred)[order], np.concatenate(truth)[order]
    metrics = cg.merge_geometry(accs)
    metrics["finite_coordinates"] = bool(finite)
    zero_shot = float(np.abs(pred - truth).mean() * 1000)
    params = cg.parameter_count(model)
    invariance, repeat_noise = pure2d_check(model, dev_batches, device)
    result = dict(
        format="molgap-gate2a-result-v1", checkpoint=str(ckpt), checkpoint_sha256=sha256_file(ckpt),
        dev_rows=dict(start=500_000, n=dev.num_rows), prereg_sha256=hashlib.sha256((HERE / "gate2a_prereg.json").read_bytes()).hexdigest(),
        precision=dict(fp32=True, tf32_matmul=bool(torch.backends.cuda.matmul.allow_tf32), tf32_cudnn=bool(torch.backends.cudnn.allow_tf32)),
        parameters=params, mutated_pos_max_abs_diff=invariance, repeat_run_max_abs_diff_deterministic=repeat_noise, geometry=metrics, m1_reference_mae_A=cg.M1_REFERENCE_A,
        geometry_vs_m1={k: metrics[v] - cg.M1_REFERENCE_A[k] for k, v in (("1", "mae_spd1"), ("2", "mae_spd2"), ("3", "mae_spd3"), ("4", "mae_spd4"), ("5", "mae_spd5plus"), ("all", "mae_all_near"))},
        zero_shot_m2=dict(m2_checkpoint=str(m2_path), m2_sha256=m2_sha, gap_mae_meV=zero_shot, expected_d_m1_meV=M2_EXPECTED_D_M1_MEV, mds_m1_meV=M2_MDS_M1_MEV),
        training=dict(passes=saved.get("passes"), model_cfg=saved["identity"]["model_cfg"]))
    contract = dict(params_le_6_5m=bool(params <= PARAM_LIMIT), pure2d_invariance=bool(invariance < 1e-6))
    if latency:
        result["latency"] = latency_report(model, dev, dev_batches, device)
        contract["latency_lt_0.35ms_valid"] = bool(result["latency"]["valid"] and result["latency"]["dev_median_ms_per_mol"] < LATENCY_LIMIT_MS)
    else:
        result["latency"] = dict(status="not_measured")
        contract["latency_lt_0.35ms_valid"] = False
    result["verdict"], result["kill_reasons"], result["hold_reasons"] = verdict(metrics, zero_shot, contract)
    result["contract"] = contract
    (out_dir / "gate2a.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    np.savez_compressed(out_dir / "dev_predictions.npz", source_idx=500_000 + np.arange(len(pred)),
                        truth_eV=truth, m2_zero_shot_pred_eV=pred)
    print("GATE2A " + json.dumps(dict(verdict=result["verdict"], kill=result["kill_reasons"], hold=result["hold_reasons"],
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
