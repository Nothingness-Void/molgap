"""Pre-run checks. CPU part uses 1,000 train rows; the GPU part goes through local_sched ahead of the long jobs.

  smoke.py cpu --h-sidecar DIR             CPU: the H-node index map against the heavy-topology targets; loss, head
                                           gradients, strict export
  smoke.py gpu --h-sidecar DIR --out DIR   GPU, compiled: front of seed 45 on 2048 / 512 rows, 2 passes with pause +
                                           resume and export; then its C1 probe (2 passes)
Any failed check exits non-zero.
"""
import argparse
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAST_RUN = HERE.with_name("pcqm_fast_backbone_500k_20261223") / "fast_run.py"
ROWS = dict(train=2048, development=512)
sys.dont_write_bytecode = True


def cpu(h_dir):
    sys.path.insert(0, str(HERE))
    import polar_hreg_front as front

    import numpy as np
    import torch

    import engine
    import models
    import runtime as rt
    import sidecar
    import stage1_train
    from molgap.v4_runtime import state_dict_sha256

    torch.set_num_threads(2)
    hreg, full = front.hreg, front.hreg.full
    assert not torch.cuda.is_available(), "run with CUDA_VISIBLE_DEVICES=-1"
    assert sidecar.sha256_file(front.OVERLAY) == front.stack_chain.OVERLAY_SHA

    local = {k: Path(v) for k, v in engine.LOCAL.items()}
    shards = sidecar.sidecar_shards(local["sidecar_dir"], local["train_manifest"], local["dev_manifest"], local["dev_dir"])
    heavy = rt.VerificationPrefix(local["fixed"], shards, "train")  # its own loader: no patch acts on it
    overlay = torch.load(front.OVERLAY, map_location="cpu", weights_only=False)
    polar = copy.copy(heavy)
    hreg.polar_chain.add_polar_h(polar, overlay)

    sides = [torch.load(shards[k][0], map_location="cpu", weights_only=True, mmap=True) for k in range(10)]
    ptr = np.r_[0, np.concatenate([np.diff(s["atom_offsets"].numpy()) for s in sides]).cumsum()]
    valid = np.concatenate([s["valid"].numpy() for s in sides])
    store = hreg.h_store(h_dir, ptr, valid, local["sidecar_dir"] / "manifest.json")
    n = heavy.num_rows
    assert np.array_equal(heavy.xptr, ptr[: n + 1])
    wrapped = front.HeavyTargets(store)

    # 1. Aux targets from the polar batch equal those of the heavy-topology front, over the same rows.
    order = np.argsort(np.diff(polar.xptr)[:n], kind="stable")  # mixed and size-sorted batches both occur in training
    totals, mixed = [0, 0, 0, 0], np.arange(n)
    for rows in [*np.split(order, range(100, n, 100)), *np.split(mixed, range(100, n, 100))]:
        a, b = heavy.make_batch(rows), polar.make_batch(rows)
        expected = store.targets(a, rows, sidecar.dense_positions(a), full.spd_ge4(a))
        before = b.execution_layout["mask"].clone()
        got = wrapped.targets(b, rows, sidecar.dense_positions(b), full.spd_ge4(b))
        assert torch.equal(before, b.execution_layout["mask"])
        for k, ((index, value), (index2, value2)) in enumerate(zip(expected, got, strict=True)):
            assert all(torch.equal(i, j) for i, j in zip(index, index2)) and torch.equal(value, value2), f"T{k + 1}"
            totals[k] += len(value)
    print(f"CHECK_TARGETS rows {n} (twice) polar batch equals heavy batch; T1-T4 targets {totals}; "
          f"H nodes added {int(polar.xptr[n] - heavy.xptr[n])}")

    # 2. Independently: every overlay H sits where the H sidecar has an H on the same parent.
    parent, position, pointer = (overlay[k].numpy() for k in ("polar_parent", "polar_pos", "polar_ptr"))
    worst, count = 0.0, 0
    for row in np.flatnonzero(heavy.valid):
        first, last = store.h[row], store.h[row + 1]
        for h in range(pointer[row], pointer[row + 1]):
            same = np.flatnonzero(store.parent[first:last] == parent[h]) + first
            assert len(same), f"row {row}: no sidecar H on parent {parent[h]}"
            worst = max(worst, float(np.linalg.norm(store.pos[same].astype(np.float32) - position[h], axis=1).min()))
            count += 1
    print(f"CHECK_PARENT {count} overlay H matched by parent; largest position difference {worst:.4f} A")
    assert count > 500 and worst < 0.02

    # 3. Loss: CE is the stored polar front's, all heads get gradient, the export loads strictly.
    hreg.polar_chain.INIT_SEED = 45
    hreg.polar_chain.patch(None)
    torch.manual_seed(42)
    model = models.TGTNet("m1")
    assert state_dict_sha256(model.backbone.state_dict()) == state_dict_sha256(
        hreg.polar_chain.seeded_backbone().state_dict())
    hreg.add_heads(model).eval()
    rows = np.arange(16)
    batch = polar.make_batch(rows)
    owner, _ = stage1_train.Stage1Task.loss(argparse.Namespace(model=model, weighting="molmean"), batch, rows, 0)
    total, ce = full.M1WithH.objective(model, batch, rows, wrapped, hreg.H_WEIGHT)
    total.backward()
    heads = [p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
             for p in model.h_heads.parameters()]
    print(f"CHECK_LOSS total={total.item():.4f} ce={ce.item():.4f} owner_ce={owner.item():.4f} "
          f"h_aux={total.item() - ce.item():.4f} head_tensors_with_grad={sum(map(bool, heads))}/{len(heads)}")
    assert torch.equal(ce, owner.detach()) and total > ce and len(heads) == hreg.HEAD_TENSORS and all(heads)
    stripped = {k: v for k, v in model.state_dict().items() if not k.startswith("h_heads.")}
    assert len(model.state_dict()) - len(stripped) == hreg.HEAD_TENSORS
    models.TGTNet("m1").load_state_dict(stripped, strict=True)
    print("CHECK_EXPORT strict load ok")

    # 4. The recipe equals the stored polar front's.
    import c1  # noqa: E402  # stored lane paths
    for seed in (45, 46):
        stored = torch.load(c1.c1_local.lane(seed)[0], map_location="cpu", weights_only=False)["identity"]
        now = dict(engine.load_config("stage1"), passes=35, arm="M1_molmean")
        differ = {k: (stored.get(k), v) for k, v in now.items() if stored.get(k) != v}
        print(f"CHECK_RECIPE s{seed} config keys that differ from the stored polar M1: {differ}; "
              f"engine source hash equal: {engine.source_sha() == stored['source_sha256']}")
        assert not differ


def lines(folder):
    return [json.loads(x) for x in (folder / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]


def gpu(h_dir, out):
    import torch

    shutil.rmtree(out, ignore_errors=True)
    command = [sys.executable, "-B", "-u", str(FAST_RUN), "--compile", "--", str(HERE / "polar_hreg_front.py"),
               "--init-seed", "45", "--h-sidecar", str(h_dir), "--out", str(out / "front"),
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
    code = subprocess.call([sys.executable, "-B", "-u", str(FAST_RUN), "--compile", "--", str(HERE / "c1.py"),
                            "--seed", "45", "--front", str(out / "smoke_front.pt"), "--probe", "--out", str(out / "c1")])
    c1 = out / "c1/C1_exrbf_frozen"
    assert code == 0 and (c1 / "completion.json").is_file()
    record = json.loads((c1 / "gate3_cloud.json").read_text(encoding="utf-8"))
    print("CHECK_C1 " + json.dumps(dict(code=code, fast_backbone=record["fast_backbone"],
                                        lambda_denoise=record["lambda_denoise"],
                                        gap_l1=round(lines(c1)[0]["train_gap_l1"], 4),
                                        m1_loaded=record["frozen_m1_unchanged"])))
    assert record["fast_backbone"] == "compile" and record["lambda_denoise"] == 0.1


def main(argv=None):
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
