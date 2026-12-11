"""Cure Alpha evaluator: final_ema.pt on the dev rows [500000, 550000) (default all 50K), strict FP32 (TF32 off), pure-2D forward.

Served geometry = refined coordinates X (SPD MAE, clash, overlap, RMSD, zero-shot M2 all use d(X)); K_+ d_+ columns are secondary.
Raw columns use the DFT atom labels (Gate 2A definition, the pre-registered gates); `aligned` columns re-label the DFT atoms to the closest graph
automorphism of X (losses.aligned_positions) and are reported next to them. Everything is stratified by exact automorphism class
(topo_prep.automorphic_flags). Also: 4-permutation M2 gap spread (p50/p90/p99) on the same seeded stratified subset as Step 0, mutated-pos check, latency.
Writes gate2a_v2_cure_alpha.json (+ dev_predictions.npz). Verdict rules: gate2a_v2_cure_alpha_prereg.json.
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
import audit  # noqa: E402
import bench  # noqa: E402
import data  # noqa: E402
import geometry as geo  # noqa: E402
import losses  # noqa: E402
import topo_prep  # noqa: E402
from sidecar import sha256_file, to_device  # noqa: E402

GATES = dict(spd1=0.021, spd2=0.035, spd3=0.140, spd4=0.225, spd5plus=0.460, rmsd=0.77, clash=0.0001, overlap=0.005, zero_shot_m2_meV=126.0)
GATE2A_SPD4_A = 0.2323
KILL_ZERO_SHOT_MEV = 140.15
PARAM_LIMIT, LATENCY_KILL_MS = 2_200_000, 0.080
LATENCY_SWEEP = (15, 19, 24, 31, 32, 33, 50)
PREREG = HERE / "gate2a_v2_cure_alpha_prereg.json"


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
def pure2d_check(model, batches, device="cuda", n_batches=3):
    """Max |difference| of served x / d_+ with `pos` present+random vs absent (deterministic kernels)."""
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    worst, noise = 0.0, 0.0
    gen = torch.Generator(device="cpu").manual_seed(0)
    try:
        for cpu, _ in batches[:n_batches]:
            batch = to_device(cpu, device)
            ref, again = model(batch), model(batch)
            noise = max(noise, float((ref["x"] - again["x"]).abs().max()))
            del batch.pos
            absent = model(batch)
            batch.pos = (torch.randn(cpu.pos.shape, generator=gen) * 10).to(device)
            mutated = model(batch)
            for k in ("x", "d_plus"):
                worst = max(worst, float((ref[k] - absent[k]).abs().max()), float((ref[k] - mutated[k]).abs().max()))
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
    if not m["clash_lt1.0_rate"] < GATES["clash"]:
        hold.append("clash_lt1.0_rate_not_below_0.01pct")
    if not m["overlap_lt0.3_mol_rate"] < GATES["overlap"]:
        hold.append("overlap_rate_not_below_0.5pct")
    if zero_shot > GATES["zero_shot_m2_meV"]:
        hold.append("zero_shot_m2_gt_126_meV")
    hold += ["contract_" + k for k, ok in contract.items() if not ok]
    return ("PASS" if not hold else "HOLD"), kill, hold


def select_rows(dev, spec):
    """spec: None -> all dev rows, int -> first N rows, 'cohort5k' -> the fixed stride-10 5,000-row cohort."""
    if spec == "cohort5k":
        return audit.cohort_5k_rows()
    return np.arange(dev.num_rows)


@torch.no_grad()
def run(ckpt, out_dir, dev_rows=None, latency=True, device="cuda", spread=True):
    sp.strict_fp32()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, saved = load_model(ckpt, device)
    cohort5k = dev_rows == "cohort5k"
    dev = data.load("development", rows=None if (cohort5k or dev_rows is None) else dev_rows)
    rows = select_rows(dev, dev_rows)
    batches = audit.cohort_batches(dev, rows)
    m2_pack = audit.load_m2(device)
    m2, mean, std, m2_sha = m2_pack
    accs, accs_al, accs_plus, order, aut_all, finite = [], [], [], [], [], True
    err_x, err_plus, truth, pred = [], [], [], []
    for cpu, r in batches:
        batch = to_device(cpu, device)
        out = model(batch)
        layout = batch.execution_layout
        aut = layout["topo"]["n_aut"] > 1
        d_x = geo.pair_dist(out["x"])
        finite &= bool(torch.isfinite(out["x"]).all() and torch.isfinite(out["d_plus"]).all())
        pos_al, _ = losses.aligned_positions(d_x, geo.dense_true(batch), layout["topo"], layout["mask"])
        accs.append(geo.accumulate(d_x, out["x"], batch, aut))
        accs_al.append(geo.accumulate(d_x, out["x"], batch, aut, pos=pos_al))
        accs_plus.append(geo.accumulate(out["d_plus"], out["x"], batch, aut))
        y = batch.y.cpu().numpy()
        gx, gp = audit.m2_gap(m2, (mean, std), batch, d_x), audit.m2_gap(m2, (mean, std), batch, out["d_plus"])
        err_x.append(np.abs(gx - y) * 1000)
        err_plus.append(np.abs(gp - y) * 1000)
        pred.append(gx)
        truth.append(y)
        aut_all.append(aut.cpu().numpy())
        order.append(r)
    order = np.concatenate(order)
    aut = np.concatenate(aut_all)
    idx = np.argsort(order)
    metrics = {k: geo.merge(v) for k, v in (("raw_served_x", accs), ("aligned_served_x", accs_al), ("raw_d_plus", accs_plus))}
    metrics["raw_served_x"]["all"]["finite_coordinates"] = bool(finite)
    m2_x, m2_p = geo.m2_by_stratum(np.concatenate(err_x), aut), geo.m2_by_stratum(np.concatenate(err_plus), aut)
    zero_shot = m2_x["all"]["gap_mae_meV"]
    params = sp.parameter_count(model)
    invariance, repeat_noise = pure2d_check(model, batches, device)
    result = dict(
        format="molgap-gate2a-v2-cure-alpha-result-v1", checkpoint=str(ckpt), checkpoint_sha256=sha256_file(ckpt),
        dev_rows=dict(start=500_000, n=int(len(rows)), selection="fixed 5,000-row stride-10 cohort" if cohort5k else "contiguous dev rows"),
        prereg_sha256=hashlib.sha256(PREREG.read_bytes()).hexdigest(), served_geometry="refined X (K=1), pure 2D",
        precision=dict(fp32=True, tf32_matmul=bool(torch.backends.cuda.matmul.allow_tf32), tf32_cudnn=bool(torch.backends.cudnn.allow_tf32)),
        parameters=params, steps=saved["identity"]["model_cfg"].get("steps"), mutated_pos_max_abs_diff=invariance,
        repeat_run_max_abs_diff_deterministic=repeat_noise, geometry=metrics, gates=GATES, gate2a_spd4_A=GATE2A_SPD4_A,
        automorphic_molecules=int(aut.sum()), zero_shot_m2=dict(variant="M2_sigma015", m2_sha256=m2_sha, served_x_by_stratum=m2_x, d_plus_by_stratum=m2_p),
        training=dict(passes=saved.get("passes"), model_cfg=saved["identity"]["model_cfg"]))
    if spread:  # always on the fixed 5,000-row cohort, same seeded stratified subset as Step 0
        spread_dev = dev if dev.num_rows >= 50_000 else data.load("development")
        order5, flags5 = [], []
        for cpu, r in audit.cohort_batches(spread_dev, audit.cohort_5k_rows()):
            order5.append(r)
            flags5.append(topo_prep.automorphic_flags(cpu))
        order5, flags5 = np.concatenate(order5), np.concatenate(flags5)
        flag_of_row = np.zeros(spread_dev.num_rows, dtype=bool)
        flag_of_row[order5] = flags5
        pick = audit.perm_pick(order5, flags5)
        result["four_permutation_m2_spread"] = dict(
            subset=dict(rows=int(len(pick)), per_stratum=400, seed=20261211), permutations_per_molecule=4,
            **audit.permutation_spread(lambda b: geo.pair_dist(model(b)["x"]), spread_dev, pick, flag_of_row, m2_pack, perms=4, seed=20261211))
    contract = dict(params_le_2_2m=bool(params <= PARAM_LIMIT), pure2d_invariance=bool(invariance == 0.0))
    if latency:
        result["latency"] = latency_report(model, dev, batches, device)
        contract["latency_le_0.080ms_valid"] = bool(result["latency"]["valid"] and result["latency"]["dev_median_ms_per_mol"] <= LATENCY_KILL_MS)
    else:
        result["latency"] = dict(status="not_measured")
        contract["latency_le_0.080ms_valid"] = False
    gate_view = {**metrics["raw_served_x"]["all"]}
    result["verdict"], result["kill_reasons"], result["hold_reasons"] = verdict(gate_view, zero_shot, contract)
    result["contract"] = contract
    (out_dir / "gate2a_v2_cure_alpha.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    np.savez_compressed(out_dir / "dev_predictions.npz", source_idx=500_000 + order[idx], automorphic=aut[idx],
                        truth_eV=np.concatenate(truth)[idx], m2_zero_shot_pred_eV=np.concatenate(pred)[idx])
    print("CURE_ALPHA_EVAL " + json.dumps(dict(verdict=result["verdict"], kill=result["kill_reasons"], hold=result["hold_reasons"],
                                               geometry=metrics["raw_served_x"]["all"], zero_shot_m2=zero_shot, params=params)), flush=True)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dev-rows", default=None, help="int = first N dev rows; 'cohort5k' = the fixed 5,000-row cohort; default all 50K")
    ap.add_argument("--no-latency", action="store_true")
    ap.add_argument("--no-spread", action="store_true")
    args = ap.parse_args(argv)
    rows = args.dev_rows if args.dev_rows in (None, "cohort5k") else int(args.dev_rows)
    run(args.checkpoint, args.out, rows, latency=not args.no_latency, spread=not args.no_spread)
    return 0


if __name__ == "__main__":
    sys.exit(main())
