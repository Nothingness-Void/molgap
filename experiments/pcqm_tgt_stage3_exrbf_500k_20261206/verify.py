"""RTX 5060 checks on train [0, 1000) and dev [500000, 500500) only."""

import argparse
import os
import subprocess
import sys
import tempfile
from copy import copy
from pathlib import Path

import runtime as rt

import numpy as np
import torch
from torch.nn import functional as F

from exrbf_train import ARMS, ExpectedEngine, ExpectedRBFDistanceInput, ExpectedTask, predictions, train_config
from infer_diag import inverse_cdf, stratified_quantiles, symmetric_distances
from models import weight_hash
from sidecar import BIN_CENTERS, NBINS, pair_index, to_device

INTERRUPTED = 75


def check_equivalence(original):
    expected = ExpectedRBFDistanceInput.from_pretrained(original)
    assert torch.equal(expected.mlp[0].weight[:, :64], original.mlp[0].weight)
    assert torch.equal(expected.mlp[0].bias, original.mlp[0].bias)
    assert not torch.count_nonzero(expected.mlp[0].weight[:, 64:])
    assert torch.equal(expected.mlp[2].weight, original.mlp[2].weight)
    mask = torch.arange(13, device="cuda")[None, :] < torch.tensor([[13], [7]], device="cuda")
    pair_mask = mask[:, :, None] & mask[:, None, :]
    indices = pair_mask.triu(diagonal=1).nonzero(as_tuple=True)
    bins = torch.arange(len(indices[0]), device="cuda") % NBINS
    probs = F.one_hot(bins, NBINS).float()
    distances = symmetric_distances(bins, indices, mask)
    with torch.no_grad():
        assert torch.equal(expected.features(probs)[:, :64], expected.rbf_table[bins])
        old = original(distances, mask)
        new = expected(probs, mask, indices)
        diff = float((old - new).abs().max())
        assert diff < 1e-6, f"Distance input max_diff={diff}"
        assert torch.equal(new, new.transpose(-1, -2))
        assert not torch.count_nonzero(new.diagonal(dim1=-2, dim2=-1))
        assert not torch.count_nonzero(new.permute(0, 2, 3, 1)[~pair_mask])
    print(f"ONE_HOT max_diff={diff:.9g}", flush=True)


def check_sampling():
    generator = torch.Generator(device="cuda").manual_seed(42)
    pairs, draws, trials = 28, 8, 512
    logits = torch.randn((pairs, NBINS), device="cuda", generator=generator) * 2.0
    probs = logits.softmax(-1).repeat(trials, 1)
    stratified = stratified_quantiles(len(probs), draws, generator)
    strata = (stratified * draws).long().sort(-1).values
    assert torch.equal(strata, torch.arange(draws, device="cuda").expand_as(strata))
    iid = torch.rand(stratified.shape, device="cuda", generator=generator)
    lhs_bins, iid_bins = inverse_cdf(probs, stratified), inverse_cdf(probs, iid)
    centers = BIN_CENTERS.cuda()
    lhs_var, iid_var = (
        float(centers[bins].mean(-1).reshape(trials, pairs).var(dim=0).mean())
        for bins in (lhs_bins, iid_bins)
    )
    mask = torch.ones((1, 8), device="cuda", dtype=torch.bool)
    indices = torch.ones((1, 8, 8), device="cuda", dtype=torch.bool).triu(diagonal=1).nonzero(as_tuple=True)
    for bins in lhs_bins[:pairs].T:
        dense = symmetric_distances(bins, indices, mask)
        assert torch.equal(dense, dense.transpose(-1, -2))
        assert torch.equal(dense[indices], centers[bins])
    assert 0.0 < lhs_var < iid_var, (lhs_var, iid_var)
    print(f"LHS variance={lhs_var:.9g} iid_variance={iid_var:.9g}", flush=True)


def load_prefixes(args):
    shards = rt.load_shards(args)
    return tuple(rt.VerificationPrefix(args.fixed, shards, role) for role in ("train", "development"))


def make_task(args, train, dev, arm, *, check_rbf=False):
    cfg = dict(train_config(), passes=2, batch_size=64, deterministic=True)
    m1 = rt.accepted_model("m1", args.m1)
    m2 = rt.accepted_model("m2", args.m2)
    if check_rbf:
        check_equivalence(m2.dist_in)
    return ExpectedTask(cfg, rt.normalization(train), list(rt.Batches(dev, cfg["batch_size"])),
                        m1, m2, arm, {"verification_rows": [train.num_rows, dev.num_rows]}, dev.labels)


def check_gradients_and_invariance(args, train, dev):
    batch = to_device(train.make_batch(np.arange(32)))
    zero_dev, noise_dev = copy(dev), copy(dev)
    zero_dev.pos = np.zeros_like(dev.pos)
    noise_dev.pos = np.random.default_rng(42).standard_normal(dev.pos.shape).astype(dev.pos.dtype)
    noise_batches = list(rt.Batches(noise_dev, 64))
    for arm in ARMS:
        task = make_task(args, train, zero_dev, arm, check_rbf=arm == ARMS[0])
        task.model.train()
        gap, _, _ = task.terms(batch)
        gap.backward()
        grads = [param.grad for param in task.m1.parameters() if param.grad is not None]
        if arm == ARMS[0]:
            assert not grads
        else:
            assert grads and all(bool(grad.isfinite().all()) for grad in grads)
            assert any(bool(torch.count_nonzero(grad)) for grad in grads)
            # Exercise the full loss too so the frozen KL branch is checked.
            loss, _ = task.loss(batch, None, 0)
            loss.backward()
        assert task.assert_frozen()
        for k in (1, 8):
            zero_pred = predictions(task.m1, task.model, task.dev, task.norm, k)
            noise_pred = predictions(task.m1, task.model, noise_batches, task.norm, k)
            np.testing.assert_array_equal(zero_pred.view(np.uint32), noise_pred.view(np.uint32))
        print(f"{arm} gap_gradient_and_pure2d_invariance PASS", flush=True)


def check_peak_vram(args, train, dev):
    arm, batch_size = ARMS[1], 256
    # Use the largest molecules in the authorized train prefix for the probe.
    rows = np.argsort(train.sizes(), kind="stable")[-batch_size:]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        task = make_task(args, train, dev, arm)
        task.model.train()
        batch = to_device(train.make_batch(rows))
        loss, _ = task.loss(batch, rows, 0)
        loss.backward()
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError:
        status = "CUDA_OOM"
    else:
        assert bool(loss.isfinite())
        status = "PASS"
    peak_gib = torch.cuda.max_memory_allocated() / 2**30
    total_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"PEAK_VRAM {arm} {batch_size=} {status} peak_allocated_GiB={peak_gib:.3f} "
          f"device_total_GiB={total_gib:.3f}", flush=True)
    return status == "PASS"


def run_two_passes(args, train, dev, out, *, interrupt=False):
    task = make_task(args, train, dev, ARMS[1])
    engine = ExpectedEngine(task, task.cfg, out)
    batches = rt.Batches(train, task.cfg["batch_size"], task.cfg["seed"])

    def stop():
        if interrupt and engine.completed == 1:
            os._exit(INTERRUPTED)
        return False

    assert engine.run(batches, stop=stop)
    assert task.assert_frozen()
    return weight_hash(task.model), weight_hash(task.m1)


def check_resume(args, original_argv, train, dev):
    with tempfile.TemporaryDirectory(prefix=".verify-", dir=rt.HERE) as directory:
        root = Path(directory)
        paused, full = root / "resumed", root / "uninterrupted"
        cmd = [sys.executable, "-B", __file__, *original_argv, "--interrupt-at", str(paused)]
        proc = subprocess.run(cmd, check=False)
        assert proc.returncode == INTERRUPTED, f"Pass-1 worker exited {proc.returncode}"
        checkpoint = torch.load(paused / "last_checkpoint.pt", map_location="cpu", weights_only=False)
        assert checkpoint["completed"] == 1
        assert not (paused / "final_ema.pt").exists()
        del checkpoint
        uninterrupted = run_two_passes(args, train, dev, full)
        resumed = run_two_passes(args, train, dev, paused)
        assert uninterrupted == resumed, "Live weight hashes differ after resume"
        states = [torch.load(out / "last_checkpoint.pt", map_location="cpu", weights_only=False)
                  for out in (full, paused)]
        assert states[0]["identity"] == states[1]["identity"]
        for key in ("completed", "model", "optimizer", "ema", "task"):
            torch.testing.assert_close(states[0][key], states[1][key], atol=0, rtol=0)
    print("KILL_RESUME pass 1 -> 2 live weights, EMA and optimizer bit-exact", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    rt.add_inputs(parser, "m1", "m2")
    parser.add_argument("--interrupt-at", type=Path, help=argparse.SUPPRESS)
    argv = sys.argv[1:]
    args = parser.parse_args(argv)
    rt.resolve_bundle(args)
    rt.configure_precision("fp32")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    train, dev = load_prefixes(args)
    if args.interrupt_at is not None:
        run_two_passes(args, train, dev, args.interrupt_at, interrupt=True)
        raise RuntimeError("Expected worker exit after pass 1")
    print(rt.hardware(), flush=True)
    check_sampling()
    check_gradients_and_invariance(args, train, dev)
    check_resume(args, argv, train, dev)
    if not check_peak_vram(args, train, dev):
        return 1
    print("VERIFY PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
