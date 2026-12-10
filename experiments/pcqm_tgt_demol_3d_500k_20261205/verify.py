"""Single RTX 5060 rehearsal with fixed-role data and the real Stage 2/3 entrypoints."""
import sys

sys.dont_write_bytecode = True

from engine import HERE, LOCAL, Engine, atomic_json_write, load_config, load_data, preflight, source_sha, telemetry

import argparse
from copy import copy
from pathlib import Path
import os
import struct
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch_geometric.data import Batch, Data

from cells import attach_batch, build_cache
from demol3d import DeMol3D
from eval_gates import M1_LOCAL, M1_SHA256, load_sampler, pure2d_predictions
from molgap.demol_cin import DeMolCIN, extract_cellular_complex
from molgap.gptrans_execution_backend import prepare_layout
from sidecar import (DEV_START, alignment_audit, clean_distance, fixed_items, pair_index, read_json, sha256_file,
                     shortest_paths, to_device, to_device_pure2d, true_bins)
from stage2_train import Stage2Task

ROOT = HERE.parents[1]
TRAIN, DEV, BATCH = 51_200, 5_000, 256
CAP_SECONDS = 8.3 * 3600
REPORT = HERE / "verification.json"
WORK = HERE / ".verify_work"
BOOT = """import runpy, sys
sys.dont_write_bytecode = True
src, entry = sys.argv[1:3]
sys.path[:0] = [src, str(__import__('pathlib').Path(entry).parent)]
sys.argv = [entry, *sys.argv[3:]]
runpy.run_path(entry, run_name='__main__')
"""


def command(script, *args):
    return [sys.executable, "-B", "-u", "-c", BOOT, str(ROOT / "src"), str(HERE / script), *map(str, args)]


def read_data(cells, dev_rows=DEV):
    return load_data(SimpleNamespace(**LOCAL, cells=cells, rows=TRAIN, dev_rows=dev_rows))


def save(report, key, value):
    report[key] = value
    atomic_json_write(report, REPORT)
    print(f"VERIFICATION {key} {value}", flush=True)


def guard():
    use = telemetry(HERE)
    if use["rss_gb"] > 12 or use.get("vram_used_gb", 0) > 4:
        raise MemoryError(f"Rehearsal exceeded memory limits: {use}")
    return use


@torch.no_grad()
def architecture_check():
    torch.use_deterministic_algorithms(True)
    graphs = []
    for size in (1, 2, 20):
        x = torch.zeros((size, 9), dtype=torch.long)
        source, target = torch.arange(size - 1), torch.arange(1, size)
        edges = torch.stack((torch.cat((source, target)), torch.cat((target, source))))
        graphs.append(Data(x=x, edge_index=edges, edge_attr=torch.zeros((edges.shape[1], 3), dtype=torch.long)))
    cpu = prepare_layout(Batch.from_data_list(graphs))
    attach_batch(cpu, [extract_cellular_complex(g) for g in graphs])
    batch = to_device_pure2d(cpu)
    reference = DeMolCIN(drop_path=0.10).cuda().eval()
    expected = reference(batch)
    random = torch.rand(3, 20, 20, device="cuda") * 8.5
    random = (random + random.transpose(1, 2)) * 0.5
    random.diagonal(dim1=1, dim2=2).zero_()
    record = {}
    for name, full in (("D3_full", True), ("D3_local", False)):
        model = DeMol3D(use_through_space=full).cuda().eval()
        missing, extra = model.load_state_dict(reference.state_dict(), strict=False)
        assert not extra and all(
            key.startswith(("head.", "initial_bond_length.")) or key.split(".")[2] in
            ("bond_length", "angle_gate", "angle_message", "qkv", "spatial_bias", "spatial_out")
            for key in missing
        )
        diffs = [float((model(batch, d)[0] - expected).abs().max()) for d in (random, torch.zeros_like(random))]
        assert max(diffs) <= 1e-5, diffs
        # Activate zero-initialized paths so the padding check can detect a mask defect.
        for block in model.blocks:
            if full:
                block.spatial_out.reset_parameters()
        if full:
            for size, graph in zip((1, 2, 20), graphs):
                single_cpu = prepare_layout(Batch.from_data_list([graph]))
                attach_batch(single_cpu, [extract_cellular_complex(graph)])
                single = to_device_pure2d(single_cpu)
                gap, atoms = model(single, torch.zeros(1, size, size, device="cuda"))
                assert torch.isfinite(gap).all() and torch.isfinite(atoms).all()
        mask = batch.execution_layout["mask"]
        altered = random.masked_fill(~(mask[:, :, None] & mask[:, None, :]), 1e5)
        gap, ha = model(batch, random)
        other_gap, other_ha = model(batch, altered)
        assert all(torch.isfinite(v).all() for v in (gap, ha, other_gap, other_ha))
        pad_diff = max(float((gap - other_gap).abs().max()), float((ha - other_ha).abs().max()))
        assert pad_diff == 0.0, pad_diff
        record[name] = dict(random_max_abs=diffs[0], zero_max_abs=diffs[1], padding_max_abs=pad_diff,
                            parameters=sum(p.numel() for p in model.parameters()))
        assert record[name]["parameters"] < 15_000_000
    record["DeMolCIN_parameters"] = sum(p.numel() for p in reference.parameters())
    torch.use_deterministic_algorithms(False)
    return record


def benchmark(train_batches, norm):
    bench = {}
    order = np.linspace(0, len(train_batches) - 1, 24, dtype=int)
    cfg = load_config("stage2")
    for name in ("DeMolCIN", "D3_local", "D3_full"):
        torch.manual_seed(42)
        model = DeMolCIN(drop_path=0.10).cuda() if name == "DeMolCIN" else DeMol3D(use_through_space=name == "D3_full").cuda()
        task = Stage2Task(cfg, norm, [], arm=name, model=model)
        eng = Engine(task, cfg, WORK / "bench" / name)
        eng.seed_pass(0)
        model.train()
        def step(k, index):
            cpu, rows = train_batches[index]
            if name == "DeMolCIN":
                batch = to_device_pure2d(cpu)
                eng.optimizer.zero_grad(set_to_none=True)
                ((model(batch) - (batch.y - norm[0]) / norm[1]).abs().mean()).backward()
                torch.nn.utils.clip_grad_norm_(eng.params, cfg["clip"])
                eng.optimizer.step()
                with torch.no_grad():
                    eng.ema.update(model)
            else:
                eng.step(to_device(cpu), rows, 0, k, k)

        for k, ix in enumerate(order[:3]):
            step(k, ix)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        for k, ix in enumerate(order):
            step(k + 3, ix)
            guard()
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        local = seconds / len(order) * ((500_000 + BATCH - 1) // BATCH)
        bench[name] = dict(steps=len(order), batch_size=BATCH, seconds=seconds, ms_per_step=1000 * seconds / len(order),
                           local_seconds_per_500k_pass=local, t4_gptrans_ratio_projection_seconds=local * 1.67,
                           vram_peak_gb=torch.cuda.max_memory_allocated() / 1e9, memory=guard())
        del eng, task, model
        torch.cuda.empty_cache()
    ref = bench["DeMolCIN"]["local_seconds_per_500k_pass"]
    factors = [900 / ref, 1290 / ref]
    for name in ("D3_local", "D3_full"):
        observed = bench[name]["local_seconds_per_500k_pass"]
        bench[name]["t4_demol_ratio_projection_seconds"] = [observed * f for f in factors]
        bench[name]["single_session_passes_8_3h_demol_range"] = [
            min(50, int(CAP_SECONDS // (observed * f))) for f in reversed(factors)]
        bench[name]["single_session_passes_8_3h_gptrans_ratio"] = min(50, int(CAP_SECONDS // (observed * 1.67)))
    bench["projection_basis"] = {"gptrans_ratio": 1.67, "demol_t4_historical_seconds": [900, 1290],
                                 "historical_batch": 128, "local_batch": 256,
                                 "scope": "training-step projection; historical DeMol recipe differs"}
    return bench


@torch.no_grad()
def m1_check(dev):
    sampler = load_sampler(M1_LOCAL)
    error, pairs = 0.0, 0
    for start in range(0, dev.num_rows, BATCH):
        cpu = dev.make_batch(np.arange(start, min(start + BATCH, dev.num_rows)))
        batch = to_device(cpu)
        pure = to_device_pure2d(cpu)
        distance = sampler.distances(pure, stochastic=False)
        g, i, j = pair_index(batch)
        d, _ = true_bins(batch, g, i, j)
        on_scope = (d < 8.0) & (shortest_paths(batch)[g, i, j] >= 4)
        error += float((distance[g, i, j] - d).abs()[on_scope].double().sum())
        pairs += int(on_scope.sum())
        if start % (BATCH * 20) == 0:
            guard()
    mae = error / pairs
    return dict(sha256=sha256_file(M1_LOCAL), mae_ge4_angstrom=mae, expected_angstrom=0.3848,
                rounded_match=round(mae, 4) == 0.3848, pairs_ge4=pairs, dev_rows=dev.num_rows,
                weights_unchanged=sampler.assert_unchanged())


def gradient_and_pure2d(cells, report):
    torch.use_deterministic_algorithms(True)
    train, dev, norm = read_data(cells)
    batches = train.batches(BATCH)
    cfg = load_config("stage2")
    out = {}
    for arm in ("D3_full", "D3_local"):
        torch.manual_seed(cfg["seed"])
        task = Stage2Task(cfg, norm, [], arm=arm)
        chosen = [batches[i][0] for i in (30, 90, 150)]
        checkpoints = WORK / "stage2" / arm / "last_checkpoint.pt"
        values = {}
        for label in ("step_0", "after_2_passes"):
            if label == "after_2_passes":
                saved = torch.load(checkpoints, map_location="cpu", weights_only=True)
                assert saved["completed"] == 2
                task.model.load_state_dict(saved["model"])
            torch.manual_seed(cfg["seed"] * 100_003)
            values[label] = [task.grad_ratio(to_device(batch), idx) for idx, batch in enumerate(chosen)]
            guard()
        out[arm] = values
    all_ratios = [x["ratio"] for arm in out.values() for stage in arm.values() for x in stage]
    save(report, "gradient_ratio", dict(arms=out, required_range=[0.1, 0.5],
                                       in_range=all(0.1 <= x <= 0.5 for x in all_ratios)))
    del task
    torch.cuda.empty_cache()
    sampler = load_sampler(M1_LOCAL)
    model = DeMol3D().cuda()
    state = torch.load(WORK / "stage3" / "D3_full" / "final_ema.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    chosen = np.arange(BATCH)
    batch = attach_batch(dev.make_batch(chosen), [dev.cell(int(row)) for row in chosen])
    physical = copy(batch)
    del physical.pos
    zero = copy(batch)
    zero.pos = torch.zeros_like(batch.pos)
    scopes = [(batch, chosen)], [(physical, chosen)], [(zero, chosen)]
    record = {}
    for draws, mode in ((1, "argmax"), (8, "sample")):
        predictions = []
        for scope in scopes:
            torch.manual_seed(123)
            predictions.append(pure2d_predictions(sampler, model, scope, norm, draws, False, mode))
        assert "pos" not in to_device_pure2d(batch)
        assert all(torch.isfinite(p).all() for p in predictions)
        assert all(torch.equal(predictions[0], p) for p in predictions[1:])
        record[f"k{draws}"] = dict(rows=BATCH, bitwise_identical_without_pos=True, bitwise_identical_zero_pos=True)
    save(report, "pure2d_pos_invariance", record)


def run_stage(report, script, tag, *args, kill_after_checkpoint=None, expected=0):
    log_path = WORK / f"{tag}.log"
    print(f"Starting {tag}", flush=True)
    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(command(script, *args), stdout=log, stderr=subprocess.STDOUT)
        if kill_after_checkpoint is not None:
            while proc.poll() is None and not kill_after_checkpoint.exists():
                time.sleep(0.1)
            if proc.poll() is None:
                proc.kill()
            else:
                raise RuntimeError(f"{tag} exited before its first checkpoint; see {log_path}")
        code = proc.wait()
    if kill_after_checkpoint is None and code != expected:
        raise RuntimeError(f"{tag} exited {code}, expected {expected}; see {log_path}")
    return dict(seconds=time.monotonic() - started, exit_code=code, log=log_path.name)


def smoke(cells, report):
    args = ["--rows", TRAIN, "--dev-rows", DEV, "--cells", cells, "--deterministic"]
    stage2 = [*args, "--passes", 2, "--out", WORK / "stage2"]
    full = WORK / "stage2" / "D3_full"
    last = full / "last_checkpoint.pt"
    kill = run_stage(report, "stage2_train.py", "stage2_kill", *stage2, "--arm", "D3_full", kill_after_checkpoint=last)
    first = torch.load(last, map_location="cpu", weights_only=True)
    assert first["completed"] == 1
    pause = run_stage(report, "stage2_train.py", "stage2_pause", *stage2, "--arm", "D3_full", "--pause-after", 1, expected=2)
    pause["record"] = read_json(full / "PAUSED.json")
    assert pause["record"]["completed"] == 1
    resumed = run_stage(report, "stage2_train.py", "stage2_resume", *stage2, "--arm", "D3_full", "--m1", M1_LOCAL)
    reference = run_stage(report, "stage2_train.py", "stage2_uninterrupted", *stage2, "--arm", "D3_full",
                          "--out", WORK / "repeat", "--m1", M1_LOCAL)
    local = run_stage(report, "stage2_train.py", "stage2_local", *stage2, "--arm", "D3_local")
    runs = {}
    for name, path in (("resumed_full", full), ("uninterrupted_full", WORK / "repeat" / "D3_full"),
                       ("local", WORK / "stage2" / "D3_local")):
        gate = read_json(path / "gate2.json")
        saved = torch.load(path / "last_checkpoint.pt", map_location="cpu", weights_only=True)
        assert saved["completed"] == 2 and not (path / "PAUSED.json").exists()
        assert all(torch.isfinite(p).all() for p in saved["ema"].values())
        assert all(np.isfinite(gate[k]) for k in ("clean_dft_mae_meV", "zero_distance_mae_meV", "shuffled_distance_mae_meV"))
        runs[name] = dict(gate2=gate, passes=saved["logs"])
    a, b = runs["resumed_full"]["gate2"], runs["uninterrupted_full"]["gate2"]
    same_mae = struct.pack("d", a["clean_dft_mae_meV"]) == struct.pack("d", b["clean_dft_mae_meV"])
    assert same_mae and a["m2_weight_sha256"] == b["m2_weight_sha256"]
    save(report, "stage2_smoke", dict(kill=kill, first_completed=first["completed"], pause=pause, resume=resumed,
                                    uninterrupted=reference, local=local, runs=runs, deterministic_bitwise_mae=same_mae))
    stage3 = run_stage(report, "stage3_train.py", "stage3", *args, "--passes", 2, "--smoke", "--cloud-eval",
                       "--out", WORK / "stage3", "--arm", "D3_full", "--m2", full / "final_ema.pt", "--m1", M1_LOCAL)
    path = WORK / "stage3" / "D3_full"
    stage3["gate3"] = read_json(path / "gate3_cloud.json")
    with np.load(path / "dev_predictions.npz", allow_pickle=False) as predictions:
        assert np.array_equal(predictions["source_idx"], np.arange(DEV_START, DEV_START + DEV))
        for label, k in (("k1", 1), ("k8_sample_m1_only_dropout", 8), ("k8_sample_m1_m2_dropout", 8)):
            assert predictions[f"{label}_draws_eV"].shape == (k, DEV)
    assert stage3["gate3"]["m1_unchanged"] and stage3["gate3"]["m1_checkpoint_sha256"] == M1_SHA256
    save(report, "stage3_smoke", stage3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("gpu", "post"), help=argparse.SUPPRESS)
    parser.add_argument("--resume", action="store_true", help="Reuse the recorded CPU cache build after an interrupted GPU check")
    args = parser.parse_args()
    os.environ.update(MOLGAP_CELL_WORKERS="1", TGT_RSS_LIMIT_GB="12", TGT_VRAM_LIMIT_GB="4")
    torch.set_num_threads(1)
    cells = WORK / "cells"
    if args.phase:
        report = read_json(REPORT)
        save(report, "gpu", preflight())
        assert "RTX 5060" in report["gpu"]["gpu"]
        guard()
        if args.phase == "post":
            gradient_and_pure2d(cells, report)
        else:
            save(report, "architecture", architecture_check())
            train, dev, norm = read_data(cells, dev_rows=50_000)
            batches, development = train.batches(BATCH), dev.batches(BATCH)
            save(report, "alignment", alignment_audit(train, dev, batches, development))
            save(report, "throughput", benchmark(batches, norm))
            save(report, "m1", m1_check(dev))
        return
    if args.resume:
        report = read_json(REPORT)
        if "cell_build" not in report:
            raise ValueError("No measured CPU build to resume")
        report.pop("error", None)
        report.update(status="RUNNING", source_sha256=source_sha())
    else:
        WORK.mkdir()
        report = dict(status="RUNNING", source_sha256=source_sha(), train_rows=TRAIN, dev_rows=DEV, batch_size=BATCH,
                      precision="fp32", limits=dict(rss_gb=12, vram_gb=4, cell_workers=1, dataloader_workers=0))
    atomic_json_write(report, REPORT)
    try:
        items = fixed_items(Path(LOCAL["fixed"]))
        if not args.resume:
            timing = build_cache(Path(LOCAL["fixed"]), cells, items[:1], workers=1)
            timing["projected_550k_4workers_ideal_seconds"] = timing["seconds"] * 11 / 4
            timing["projection_is_ideal_parallel_scaling"] = True
            timing["memory_after"] = telemetry(HERE)
            save(report, "cell_build", timing)
        build_cache(Path(LOCAL["fixed"]), cells, [items[1], items[10]], workers=1)
        for _ in range(60):
            used = int(subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).splitlines()[0])
            if used <= 2300:
                break
            time.sleep(10)
        else:
            raise MemoryError(f"GPU is still occupied ({used} MiB) after waiting ten minutes")
        for phase in ("gpu", "post"):
            if phase == "post":
                report = read_json(REPORT)
                smoke(cells, report)
            with (WORK / f"{phase}.log").open("w", encoding="utf-8") as log:
                subprocess.run(command("verify.py", "--phase", phase), stdout=log, stderr=subprocess.STDOUT, check=True)
        report = read_json(REPORT)
        issues = []
        if not report["gradient_ratio"]["in_range"]:
            issues.append("gradient_ratio_outside_registered_range")
        if not report["m1"]["rounded_match"]:
            issues.append("m1_mae_ge4_does_not_round_to_reference")
        if report["cell_build"]["projected_550k_4workers_ideal_seconds"] > 600:
            issues.append("projected_cell_build_exceeds_600_seconds")
        report.update(status="CHECKS_FAILED" if issues else "PASS", issues=issues)
    except (AssertionError, MemoryError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        report = read_json(REPORT)
        report.update(status="INCOMPLETE", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        atomic_json_write(report, REPORT)


if __name__ == "__main__":
    main()

