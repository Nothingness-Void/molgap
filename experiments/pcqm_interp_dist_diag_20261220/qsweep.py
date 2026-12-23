"""Inference-only q-sweep on dev rows [500000, 550000): the frozen C1 back reads a mix of predicted and true distance features.

Derived from experiments/pcqm_distance_oracle_bands_500k_20261219/oracle_bands.py (same loaders, checkpoints, rows, batch order,
feature construction), C1 only. See protocol.md. Writes evidence/qsweep_preds.npz; score it with score.py.
Run through platforms/local/local_sched.py and platforms/local/run.py --script.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pcqm_tgt_stage3_exrbf_500k_20261206"))

import runtime as rt  # noqa: E402  # sets the 500K parent and worktree src import paths
import exrbf_train as ex  # noqa: E402
import numpy as np  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402
import models  # noqa: E402
from models import RBF_CENTERS, RBF_MAX, TGTNet  # noqa: E402
from sidecar import (BIN_CENTERS, DEV_START, Cohort, dense_positions, pair_index,  # noqa: E402
                     shortest_paths, sha256_file, to_device)

# The 500K parent calls construct_family_model(None, None); since commit 3d2333038 the backbone init needs recipe.seed.
# Weights are overwritten by a strict load_state_dict, so seed 42 only gives the shapes (same patch as oracle_bands.py).
_construct = models.construct_family_model
models.construct_family_model = lambda recipe, state: _construct(SimpleNamespace(seed=42), state)

C1_PATH = Path("D:/molgap-artifacts/tgt-stage3-exrbf-500k-20261206/kaggle_output/tgt_m3_exrbf_500k/C1_exrbf_frozen/final_ema.pt")
C1_SHA = "845b624a08285b79e43619a310c49c5bcaadaf360f653fbbf51344f3d4bcc263"
VRAM_LIMIT, RAM_FLOOR = 7.2e9, 3e9
QS = (0.0, 0.25, 0.5, 1.0)
BAND_QS = (0.25, 0.5, 1.0)
BANDS = ("h12", "h3", "h46", "h7p")  # 1-2, 3, 4-6, >6 hops
# F{q}_all: primary (feature-level mix of the whole input row). F{q}_{band}: same mix on the pairs of one hop band only.
# D{q}_all: secondary (distance-level mix: RBF of (1-q)*expected + q*true, predicted entropy/std scaled by 1-q).
CONDITIONS = ([f"F{int(q * 100)}_all" for q in QS] + [f"F{int(q * 100)}_{b}" for b in BANDS for q in BAND_QS]
              + [f"D{int(q * 100)}_all" for q in (0.0, 0.25, 0.5)])


def watchdog(device):
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info()
        if total - free > VRAM_LIMIT or torch.cuda.max_memory_reserved() > VRAM_LIMIT:
            raise SystemExit(f"WATCHDOG: VRAM {(total - free) / 1e9:.2f} GB > {VRAM_LIMIT / 1e9:.1f} GB")
    waited = 0
    while psutil.virtual_memory().available < RAM_FLOOR:  # pause (compute stops) until the host frees RAM, at most 60 min, then exit
        if waited >= 3600:
            raise SystemExit("Watchdog: host RAM free < 3 GB")  # the run resumes from partial_*.npz
        time.sleep(30)
        waited += 30


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    rt.add_inputs(parser, "m1")
    parser.add_argument("--out", type=Path, default=HERE / "evidence")
    parser.add_argument("--dev-rows", type=int, default=50_000, help="smoke: first N dev rows only")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--skip-bands", action="store_true", help="drop the per-hop-band arms (CPU time)")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_float32_matmul_precision("highest")
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(min(0.95, 7.0e9 / torch.cuda.get_device_properties(0).total_memory))
    else:
        torch.set_num_threads(args.threads)
    conditions = [c for c in CONDITIONS if not (args.skip_bands and c.split("_")[1] in BANDS)]
    t0 = time.time()
    shards = rt.load_shards(args)
    dev = Cohort(args.fixed, shards, "development")
    if args.dev_rows < dev.num_rows:
        dev.num_rows = args.dev_rows
    n = dev.num_rows
    source = DEV_START + np.arange(n)
    print(f"rows {n} device {device} threads {torch.get_num_threads()} {time.time() - t0:.0f}s", flush=True)

    if sha256_file(C1_PATH) != C1_SHA:
        raise ValueError("C1 checkpoint differs")
    saved = torch.load(C1_PATH, map_location="cpu", weights_only=False)
    mean, std = saved["identity"]["task"]["norm"]
    if sha256_file(args.m1) != rt.CHECKPOINTS["m1"][1]:
        raise ValueError("M1 differs from the accepted 500K checkpoint")
    m1 = TGTNet("m1")
    m1.load_state_dict(torch.load(args.m1, map_location="cpu", weights_only=False)["model"], strict=True)
    m1 = m1.to(device).eval().requires_grad_(False)
    c1 = TGTNet("m2").to(device)
    c1.dist_in = ex.ExpectedRBFDistanceInput.from_pretrained(c1.dist_in)
    c1.load_state_dict(saved["model"], strict=True)
    c1.eval().requires_grad_(False)
    centers = c1.dist_in.centers
    shas = dict(c1=C1_SHA, m1=rt.CHECKPOINTS["m1"][1])

    preds = {name: np.full(n, np.nan, np.float32) for name in conditions}
    natoms = np.zeros(n, np.int16)
    valid_mol = np.zeros(n, bool)
    args.out.mkdir(parents=True, exist_ok=True)
    partial = args.out / f"partial_{n}.npz"
    done_steps = 0
    if partial.exists():  # resume (batch order is deterministic)
        z = np.load(partial)
        done_steps = int(z["done_steps"])
        for k in conditions:
            preds[k] = z["pred_" + k]
        natoms, valid_mol = z["natoms"], z["valid"]
        print(f"resumed {done_steps} batches from {partial.name}", flush=True)

    batches = rt.Batches(dev, args.batch)
    checked = False
    with torch.no_grad():
        for step in range(done_steps, len(batches)):
            cpu, rows = batches[step]
            b = to_device(cpu, device)
            mask = b.execution_layout["mask"]
            size, widest = mask.shape
            idx = pair_index(b, only_valid=False)
            g, i, j = idx
            probs = ex.pair_log_probs(m1, b, idx).exp()
            pos = dense_positions(b)
            d = (pos[g, i] - pos[g, j]).norm(dim=-1)
            ok = b.valid_mol[g]
            spd = shortest_paths(b)[g, i, j]
            sel = dict(all=ok, h12=ok & (spd <= 2), h3=ok & (spd == 3), h46=ok & (spd >= 4) & (spd <= 6), h7p=ok & (spd > 6))
            natoms[rows] = mask.sum(1).cpu().numpy()
            valid_mol[rows] = b.valid_mol.cpu().numpy()

            pred_features = c1.dist_in.features(probs)  # (pairs, 66): expected RBF, entropy, std  (exactly what C1 reads)
            zeros2 = pred_features.new_zeros(len(d), 2)
            scale = RBF_MAX / (RBF_CENTERS - 1)

            def rbf(distance):
                return torch.exp(-0.5 * ((distance.clamp(0.0, RBF_MAX)[:, None] - centers) / scale).square())

            exact = torch.cat((rbf(d), zeros2), -1)  # true RBF, entropy 0, std 0 (oracle_bands.py C1_T_*)
            expected = (probs * c1.dist_in.bin_centers).sum(-1)

            def c1_delta(features):
                encoded = c1.dist_in.mlp(features)
                delta = encoded.new_zeros((size, widest, widest, encoded.shape[-1]))
                delta[g, i, j] = delta[g, j, i] = encoded
                return delta.permute(0, 3, 1, 2)

            def c1_run(features):
                return (c1(b, delta=c1_delta(features))[0].float() * std + mean).cpu().numpy()

            if not checked:
                assert torch.equal(c1.dist_in(probs, mask, idx), c1_delta(pred_features)), "C1 delta rebuild differs from ExpectedRBFDistanceInput"
                checked = True
            for name in conditions:
                kind, part = name.split("_")
                q = int(kind[1:]) / 100.0
                if kind[0] == "F":
                    mixed = (1.0 - q) * pred_features + q * exact
                else:  # D: mix the distance, then take its RBF; uncertainty features shrink with the weight on the prediction
                    mixed = torch.cat((rbf((1.0 - q) * expected + q * d), (1.0 - q) * pred_features[:, RBF_CENTERS:]), -1)
                preds[name][rows] = c1_run(torch.where(sel[part][:, None], mixed, pred_features))
            watchdog(device)
            if step % 10 == 0:
                vram = f" vram_peak {torch.cuda.max_memory_reserved() / 1e9:.2f} GB" if device.type == "cuda" else ""
                print(f"batch {step + 1}/{len(batches)} {time.time() - t0:.0f}s{vram}", flush=True)
            if step % 5 == 4:
                np.savez(partial, done_steps=step + 1, natoms=natoms, valid=valid_mol, **{f"pred_{k}": v for k, v in preds.items()})

    if any(np.isnan(v).any() for v in preds.values()):
        raise RuntimeError("Some rows were not predicted")
    name = "qsweep_preds.npz" if n == 50_000 else f"smoke_{n}.npz"
    np.savez_compressed(args.out / name, source_idx=source, truth_eV=dev.labels[:n].astype(np.float32), valid=valid_mol, natoms=natoms,
                        norm=np.array([mean, std]), **{f"pred_{k}": v for k, v in preds.items()},
                        meta_json=json.dumps(dict(shas=shas, device=str(device), threads=torch.get_num_threads(), seconds=time.time() - t0,
                                                  torch=torch.__version__, skip_bands=args.skip_bands,
                                                  vram_peak_gb=torch.cuda.max_memory_reserved() / 1e9 if device.type == "cuda" else None)))
    partial.unlink(missing_ok=True)
    truth = dev.labels[:n].astype(np.float64)
    for k in conditions:
        print(f"{k:10s} MAE {np.abs(preds[k].astype(np.float64) - truth).mean() * 1000:.3f} meV", flush=True)
    print(f"DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
