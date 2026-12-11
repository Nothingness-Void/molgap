"""Local verification on the host GPU. Writes D:/molgap-artifacts/tgt-sub20m-500k-20261208/verify_local.json.

Real inputs: only the 50K development cohort (latency, pure-2D invariance) and the retrieved M2_sigma015 checkpoint.
Training mechanics use synthetic graphs (no real training row is read). Exit code 0 = every check passed."""
import sub20m_models as sm

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

import build_kaggle_bundle as bb
import train_sub20m as ts
from engine import LOCAL
from eval_gates import dev_truth
from models import TGTNet
from sidecar import Cohort, sidecar_shards, to_device, to_device_pure2d
from synthetic import SyntheticCohort

ARTIFACTS = Path("D:/molgap-artifacts/tgt-sub20m-500k-20261208")
T4_SLOWDOWN = 2.5  # assumed T4 / RTX 5060 FP16 step-time ratio; no T4 measurement exists yet
CHECKS = []


def check(name, ok, **info):
    CHECKS.append(dict(name=name, ok=bool(ok), **info))
    print(("PASS " if ok else "FAIL ") + name, json.dumps(info, default=str)[:400], flush=True)
    return ok


def pipelines(cfg_arms, device="cuda"):
    """arm -> (front, back or None). Back halves are random-init with Expected-RBF (same shapes as the trained ones)."""
    out = {}
    for arm, front_arm, back_arm in (("A1_bigA_tri", "A1_bigA_tri", "M2_sigma015"), ("A2_bigA_tri_share", "A2_bigA_tri_share", "M2_sigma015"),
                                     ("S3_smallA_bigB", "S1_smallA", "S2_bigB")):
        front = sm.build_net(dict(cfg_arms[front_arm], angle_aux_weight=cfg_arms[front_arm].get("angle_aux_weight", 0)), "m1")
        out[arm] = (front.to(device).eval(), ts.make_back(cfg_arms[back_arm]).eval())
    out["U1_unified_loop"] = (sm.build_net(cfg_arms["U1_unified_loop"]).to(device).eval(), None)
    return out


def params_section(models):
    for arm, (front, back) in models.items():
        counts = sm.inference_params(front, back)
        check(f"params:{arm}", counts["total_with_angle_head"] <= sm.LIMIT, **counts)


@torch.no_grad()
def timed(front, back, batches, repeats=5):
    total_time, total_mols = 0.0, 0
    for cpu in batches:
        batch = to_device_pure2d(cpu)
        for _ in range(2):
            sm.pipeline_gap(front, back, batch)
        times = []
        for _ in range(repeats):
            torch.cuda.synchronize()
            began = time.perf_counter()
            sm.pipeline_gap(front, back, batch)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - began)
        total_time, total_mols = total_time + float(np.median(times)), total_mols + cpu.num_graphs
    return 1000 * total_time / total_mols


def dev_section(models, args):
    shards = sidecar_shards(LOCAL["sidecar_dir"], LOCAL["train_manifest"], LOCAL["dev_manifest"], LOCAL["dev_dir"])
    dev = Cohort(LOCAL["fixed"], shards, "development", rows=args.dev_rows)
    batches = dev.batches(256)
    sizes = dev.sizes()
    check("dev:sizes", True, mean=float(sizes.mean()), max=int(sizes.max()), batches=len(batches))
    picks = np.linspace(0, len(batches) - 1, min(12, len(batches))).astype(int)
    stress = SyntheticCohort(512, 3, max_atoms=29, mean_atoms=14.5)
    stress_batch = stress.make_batch(np.argsort(stress.sizes())[-256:])
    norm = (6.0, 1.2)
    for arm, (front, back) in models.items():
        real_ms = timed(front, back, [batches[i][0] for i in picks])
        stress_ms = timed(front, back, [stress_batch], repeats=3)
        audit = ts.pure2d_audit(front, back, batches, norm)
        check(f"latency:{arm}", real_ms < 1.0, ms_per_mol_real_dev_fp32=real_ms, ms_per_mol_stress_padded_fp32=stress_ms,
              stress_max_nodes=stress_batch.execution_layout["max_nodes"], gpu=torch.cuda.get_device_name())
        check(f"pure2d:{arm}", audit["max_abs_diff_mutated_pos_ev"] < 1e-4, max_abs_diff_mutated_pos_ev=audit["max_abs_diff_mutated_pos_ev"])
    return dev


def m2_section():
    if not sm.M2_500K.is_file():
        return check("m2:real_checkpoint", False, reason="missing", path=str(sm.M2_500K))
    saved = torch.load(sm.M2_500K, map_location="cpu", weights_only=False)["model"]
    raw = TGTNet("m2")
    raw.load_state_dict(saved, strict=True)
    exrbf = sm.load_pretrained_m2_500k(device="cpu")
    base = sum(p.numel() for p in raw.parameters())
    same = torch.allclose(exrbf.dist_in.mlp[0].weight[:, :64], raw.dist_in.mlp[0].weight) and \
        bool((exrbf.dist_in.mlp[0].weight[:, 64:] == 0).all())
    return check("m2:real_checkpoint", base == 5_886_881 and same and sm.count_params(exrbf) == 5_886_945,
                 params_stage2=base, params_exrbf=sm.count_params(exrbf), exrbf_extra_columns_zero=same)


def front_invariance(front, batch_cpu):
    front.eval()
    with torch.no_grad():
        batch = to_device(batch_cpu)
        clean = front(batch)[1]
        batch.pos = torch.randn_like(batch.pos) * 7.0
        return float((clean - front(batch)[1]).abs().max())


def e2e(mode, arm, workdir, train, dev, norm, extra=()):
    """Pause (exit 2) then resume (exit 0) under FP16; returns the final train-log record and the output directory."""
    base = ["--mode", mode, "--arm", arm, "--out", str(workdir), "--passes", "2", *extra]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    accum = []
    try:
        first = ts.main(base + ["--wall-seconds", "0.5"], data=(train, dev, norm))
    except (torch.OutOfMemoryError, MemoryError):
        gc.collect()
        torch.cuda.empty_cache()
        shutil.rmtree(workdir / arm, ignore_errors=True)
        accum = ["--grad-accum", "2"]
        torch.cuda.reset_peak_memory_stats()
        first = ts.main(base + ["--wall-seconds", "0.5", *accum], data=(train, dev, norm))
    paused = (workdir / arm / "PAUSED.json").is_file()
    second = ts.main(base + accum, data=(train, dev, norm))
    logs = [json.loads(line) for line in (workdir / arm / "train_log.jsonl").read_text().splitlines()]
    finite = all(np.isfinite(v) for r in logs for k, v in r.items() if k.startswith("train_") and isinstance(v, float))
    last = logs[-1]
    check(f"e2e:{mode}:{arm}", (first, second) == (2, 0) and paused and not (workdir / arm / "PAUSED.json").is_file() and finite
          and last["epoch"] == 2 and (workdir / arm / "final_ema.pt").is_file() and (workdir / arm / "best_ema.pt").is_file(),
          exit_codes=[first, second], finite_train_metrics=finite, grad_accum=accum or 1,
          skipped_steps=sum(r["skipped_steps"] for r in logs), vram_peak_gb=last["vram_peak_gb"],
          vram_peak_gb_upper_bound_at_256=last["vram_peak_gb"] * (2 if accum else 1),
          ms_per_graph_fp16_train=1000 * last["train_seconds"] / last["graphs"],
          est_t4_hours_60_passes=last["train_seconds"] / last["graphs"] * 500_000 * 60 * T4_SLOWDOWN / 3600)
    return last


def mechanics_section(args, models):
    work = ARTIFACTS / "e2e"
    shutil.rmtree(work, ignore_errors=True)
    train = SyntheticCohort(768, 0)
    dev = SyntheticCohort(300, 1, role="development", invalid_every=50)
    norm = (float(train.labels.mean()), float(train.labels.std()))
    arms = json.loads((sm.HERE / "train_config.json").read_text())["arms"]
    for arm in ("A1_bigA_tri", "A2_bigA_tri_share", "S1_smallA"):
        e2e("stage1", arm, work, train, dev, norm)
        front = ts.load_front(dict(arms[arm]), work / arm / "final_ema.pt")
        diff = front_invariance(front, dev.batches(256)[0][0])
        check(f"pure2d:stage1:{arm}", diff < 1e-4, max_abs_diff_mutated_pos=diff,
              inference_ckpt_has_angle_head=any(k.startswith(sm.AUX_PREFIX) for k in
                                                torch.load(work / arm / "final_ema_inference.pt", weights_only=False)["model"]))
    e2e("stage2", "S2_bigB", work, train, dev, norm)
    if sm.M2_500K.is_file():
        e2e("stage3_exrbf", "S3_A1_M2", work, train, dev, norm, ("--front-ckpt", str(work / "A1_bigA_tri" / "final_ema.pt")))
        record = json.loads((work / "S3_A1_M2" / "gate3_exrbf.json").read_text())
        check("gate3_schema:stage3", {"m1_unchanged", "total_inference_params", "max_abs_diff_mutated_pos_ev",
                                      "mae_k1_single_meV"} <= record.keys() and record["m1_unchanged"], total=record["total_inference_params"])
    e2e("stage3_exrbf", "S3_smallA_bigB", work, train, dev, norm, ("--front-ckpt", str(work / "S1_smallA" / "final_ema_inference.pt"),
                                                                    "--back-ckpt", str(work / "S2_bigB" / "final_ema.pt")))
    e2e("unified", "U1_unified_loop", work, train, dev, norm)
    with np.load(work / "U1_unified_loop" / "dev_predictions.npz") as archive:
        check("gate3_schema:unified", {"source_idx", "truth_eV", "pred_k1_eV"} <= set(archive.files))


def bundle_section(args):
    tool = [sys.executable, "-X", "utf8", str(sm.HERE / "build_kaggle_bundle.py")]
    probe = subprocess.run(tool + ["--check-imports"], capture_output=True, text=True)
    check("bundle:check_imports", probe.returncode == 0 and "Embedded source imports verified" in probe.stdout,
          tail=(probe.stdout + probe.stderr)[-400:])
    arms = json.loads((sm.HERE / "train_config.json").read_text())["arms"]
    files = {f"{arms[a][k]}.pt": "0" * 64 for a in ("S3_A1_M2", "S3_A2_M2") for k in ("front", "back")}
    manifests = {}
    for label, m2 in (("good", bb.M2_SHA), ("wrong_m2", "1" * 64)):
        manifests[label] = ARTIFACTS / "staged" / f"ckpt_manifest_{label}.json"
        manifests[label].parent.mkdir(parents=True, exist_ok=True)
        manifests[label].write_text(json.dumps(dict(checkpoints=dict(files, **{"M2_sigma015.pt": m2}))))
    for preset, label in (("wave1a", None), ("wave2_s3", "good"), ("wave2_s3", "wrong_m2")):
        out = ARTIFACTS / "staged" / f"{preset}_{label or 'plain'}"
        shutil.rmtree(out, ignore_errors=True)
        done = subprocess.run(tool + [str(out), "--preset", preset, "--owner", "owner-placeholder", "--allow-dirty"]
                              + (["--ckpt-manifest", str(manifests[label])] if label else []), capture_output=True, text=True)
        receipt = out / "build_receipt.json"
        if label == "wrong_m2":
            check("bundle:rejects_wrong_m2", done.returncode != 0 and not receipt.is_file(), tail=(done.stdout + done.stderr)[-200:])
            continue
        record = json.loads(receipt.read_text()) if receipt.is_file() else {}
        ok = done.returncode == 0 and record.get("pushed") is False and record.get("sidecar_manifest_sha256") == bb.SIDECAR_SHA \
            and (preset != "wave2_s3" or bool(record.get("ckpt_manifest_sha256")))
        check(f"bundle:stage:{preset}", ok, pushed=record.get("pushed"), sidecar=str(record.get("sidecar_manifest_sha256"))[:8],
              ckpt_manifest=str(record.get("ckpt_manifest_sha256"))[:8], tail="" if ok else (done.stdout + done.stderr)[-300:])


def real_cli_section(args):
    """The Kaggle path in subprocesses: argparse -> real fixed cohorts (real pos, valid_mol) -> process exit code."""
    env = dict(os.environ, TGT_RSS_LIMIT_GB="24", PYTHONIOENCODING="utf-8")
    out = ARTIFACTS / "real_cli"
    shutil.rmtree(out, ignore_errors=True)
    base = [sys.executable, "-X", "utf8", str(sm.HERE / "train_sub20m.py"), "--out", str(out), "--rows", "512", "--dev-rows", "512",
            "--passes", "2"]
    runs = (("stage1", "A1_bigA_tri", []), ("unified", "U1_unified_loop", ["--grad-accum", "2"]),
            ("stage3_exrbf", "S3_A1_M2", ["--front-ckpt", str(out / "A1_bigA_tri" / "final_ema.pt")]))
    for mode, arm, extra in runs:
        if mode == "stage3_exrbf" and not sm.M2_500K.is_file():
            continue
        began = time.time()
        done = subprocess.run(base + ["--mode", mode, "--arm", arm, *extra], env=env, capture_output=True, text=True)
        log = out / arm / "train_log.jsonl"
        logs = [json.loads(line) for line in log.read_text().splitlines()] if log.is_file() else []
        finite = bool(logs) and all(np.isfinite(v) for r in logs for k, v in r.items()
                                    if k.startswith(("train_", "dev_")) and isinstance(v, float))
        skipped = sum(r["skipped_steps"] for r in logs)
        check(f"real_cli:{mode}:{arm}", done.returncode == 0 and finite and len(logs) == 2 and skipped < 4,
              exit_code=done.returncode, finite=finite, skipped_steps=skipped, seconds=time.time() - began,
              tail=done.stderr[-300:] if done.returncode else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-real", action="store_true", help="skip the real dev cohort (latency/invariance)")
    parser.add_argument("--dev-rows", type=int)
    parser.add_argument("--skip-mechanics", action="store_true")
    parser.add_argument("--skip-bundle", action="store_true")
    parser.add_argument("--real-cli", action="store_true", help="also run 2-pass subprocess smokes on the real fixed cohorts (slow)")
    args = parser.parse_args()
    os.environ.setdefault("TGT_VRAM_LIMIT_GB", "7.9")  # 8 GB card shared with the desktop
    started = time.time()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    check("molgap_from_worktree", Path(sys.modules["molgap"].__file__).resolve().is_relative_to(sm.ROOT), path=sys.modules["molgap"].__file__)
    arms = json.loads((sm.HERE / "train_config.json").read_text())["arms"]
    models = pipelines(arms)
    params_section(models)
    m2_section()
    if not args.skip_real:
        dev_section(models, args)
    del models
    if not args.skip_mechanics:
        mechanics_section(args, None)
    if not args.skip_bundle:
        bundle_section(args)
    if args.real_cli:
        real_cli_section(args)
    report = dict(passed=all(c["ok"] for c in CHECKS), seconds=time.time() - started, gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, t4_slowdown_assumed=T4_SLOWDOWN, checks=CHECKS)
    (ARTIFACTS / "verify_local.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print(f"VERIFY_LOCAL {'PASS' if report['passed'] else 'FAIL'} in {report['seconds']:.0f}s -> {ARTIFACTS / 'verify_local.json'}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
