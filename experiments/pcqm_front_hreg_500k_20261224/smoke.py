"""Pre-run checks. CPU part uses 1,000 train rows; the GPU part goes through local_sched ahead of the long jobs.

  smoke.py cpu --h-sidecar DIR     CPU: stored heavy M2 hashes; on 1,000 train rows H counts, finite hreg loss with
                                   gradients on all heads, seeded init, strict export load
  smoke.py gpu --h-sidecar DIR --out DIR   GPU, compiled: front on 2048 / 512 rows, 2 passes with pause + resume and
                                   export; then C1 of seed 43 for 1 pass on 2048 / 512 rows from that front
Any failed check exits non-zero.
"""
import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FAST_RUN = HERE.with_name("pcqm_fast_backbone_500k_20261223") / "fast_run.py"
ROWS = dict(train=2048, development=512)
sys.dont_write_bytecode = True


def scorer():
    spec = importlib.util.spec_from_file_location("score_front_hreg", HERE / "score.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def heavy_m2(seed):
    return scorer().stack.replicate_lane(seed, "heavy")[0] / "final_ema.pt"


def cpu(h_dir):
    sys.path.insert(0, str(HERE))
    import hreg_front as front

    import numpy as np
    import torch

    import engine
    import models
    import runtime as rt
    import sidecar
    from molgap.v4_runtime import state_dict_sha256

    score = scorer()
    for seed in (43, 44):
        record = score.stack.read(score.stack.replicate_lane(seed, "heavy")[2] / "gate3_cloud.json")
        found = state_dict_sha256(torch.load(heavy_m2(seed), map_location="cpu", weights_only=False)["model"])
        print(f"CHECK_M2 s{seed} weight={found[:12]} stored={record['task']['m2_init_sha256'][:12]}")
        assert found == record["task"]["m2_init_sha256"]

    local = {k: Path(v) for k, v in engine.LOCAL.items()}
    shards = sidecar.sidecar_shards(local["sidecar_dir"], local["train_manifest"], local["dev_manifest"], local["dev_dir"])
    cohort = rt.VerificationPrefix(local["fixed"], shards, "train")
    sides = [torch.load(shards[k][0], map_location="cpu", weights_only=True, mmap=True) for k in range(10)]
    counts = np.concatenate([np.diff(s["atom_offsets"].numpy()) for s in sides])
    ptr = np.r_[0, counts.cumsum()]
    valid = np.concatenate([s["valid"].numpy() for s in sides])
    store = front.h_store(h_dir, ptr, valid, local["sidecar_dir"] / "manifest.json")
    n = cohort.num_rows
    assert np.array_equal(cohort.xptr, ptr[: n + 1])
    prefix = argparse.Namespace(h=store.h[: n + 1], parent=store.parent[: store.h[n]], valid=store.valid[:n])
    front.check_alignment(prefix, cohort.x, cohort.xptr, cohort.valid)

    backbones = {}
    for seed in (43, 44):
        front.polar_chain.INIT_SEED = seed
        front.polar_chain.patch(None)
        torch.manual_seed(42)
        model = models.TGTNet("m1")
        backbones[seed] = state_dict_sha256(model.backbone.state_dict())
        assert backbones[seed] == state_dict_sha256(front.polar_chain.seeded_backbone().state_dict())
    assert backbones[43] != backbones[44]
    print(f"CHECK_INIT s43={backbones[43][:12]} s44={backbones[44][:12]}")

    front.add_heads(model)
    rows = np.arange(8)
    batch = cohort.make_batch(rows)
    total, ce = front.full.M1WithH.objective(model, batch, rows, store, front.H_WEIGHT)
    total.backward()
    heads = [p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
             for p in model.h_heads.parameters()]
    print(f"CHECK_LOSS total={total.item():.4f} heavy_ce={ce.item():.4f} h_aux={total.item() - ce.item():.4f} "
          f"head_tensors_with_grad={sum(map(bool, heads))}/{len(heads)}")
    assert torch.isfinite(total) and total > ce and len(heads) == front.HEAD_TENSORS and all(heads)
    stripped = {k: v for k, v in model.state_dict().items() if not k.startswith("h_heads.")}
    assert len(model.state_dict()) - len(stripped) == front.HEAD_TENSORS
    models.TGTNet("m1").load_state_dict(stripped, strict=True)
    print("CHECK_EXPORT strict load ok")


def c1child(rest):
    """Runs inside fast_run's process: shorten the C1 cohorts and schedule, then the replicate's C1 stage."""
    sys.path.insert(0, str(HERE.with_name("pcqm_polar_h_replicate_500k_20261216")))
    import polar_chain

    import exrbf_train as ex

    cohort_class, config = ex.Cohort, ex.train_config

    def short(fixed, shards, role):
        cohort = cohort_class(fixed, shards, role, rows=ROWS[role])
        if role == "development":
            cohort.labels = cohort.labels[: ROWS[role]]  # main() reads the truth from the whole array
        return cohort

    ex.Cohort, ex.train_config = short, lambda: dict(config(), passes=1)
    return polar_chain.main(rest)


def lines(folder):
    return [json.loads(x) for x in (folder / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]


def gpu(h_dir, out):
    import torch

    shutil.rmtree(out, ignore_errors=True)
    command = [sys.executable, "-B", "-u", str(FAST_RUN), "--compile", "--", str(HERE / "hreg_front.py"),
               "--init-seed", "43", "--h-sidecar", str(h_dir), "--out", str(out / "front"),
               "--rows", str(ROWS["train"]), "--dev-rows", str(ROWS["development"]), "--passes", "2"]
    first = subprocess.call([*command, "--wall-seconds", "1"])
    second = subprocess.call(command)
    folder = out / "front/M1_molmean"
    log = lines(folder)
    print("CHECK_FRONT " + json.dumps(dict(codes=[first, second], passes=len(log), loss=[
        {k: round(r[k], 4) for k in ("train_ce_molmean", "train_h_aux", "train_loss_total", "pass_seconds")} for r in log])))
    assert (first, second, len(log)) == (2, 0, 2) and all(r["train_h_aux"] > 0 for r in log)
    saved = torch.load(folder / "front_ema.pt", map_location="cpu", weights_only=False)
    assert saved["passes"] == 2 and not any(k.startswith("h_heads.") for k in saved["model"])
    torch.save(dict(saved, passes=35), out / "smoke_front.pt")  # the C1 stage insists on a 35-pass front
    code = subprocess.call([sys.executable, "-B", "-u", str(FAST_RUN), "--compile", "--", __file__, "c1child",
                            "--stage", "c1", "--init-seed", "43", "--m1", str(out / "smoke_front.pt"),
                            "--m2", str(heavy_m2(43)), "--out", str(out / "c1")])
    c1 = out / "c1/C1_exrbf_frozen"
    assert code == 0 and (c1 / "completion.json").is_file()
    record = json.loads((c1 / "gate3_cloud.json").read_text(encoding="utf-8"))
    print("CHECK_C1 " + json.dumps(dict(code=code, fast_backbone=record["fast_backbone"],
                                        gap_l1=round(lines(c1)[0]["train_gap_l1"], 4),
                                        m1_loaded=record["frozen_m1_unchanged"])))
    assert record["fast_backbone"] == "compile" and record["lambda_denoise"] == 0.5


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["c1child"]:
        return c1child(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("what", choices=("cpu", "gpu"))
    parser.add_argument("--h-sidecar", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    cpu(args.h_sidecar) if args.what == "cpu" else gpu(args.h_sidecar, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
