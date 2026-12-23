"""CPU check: padded static batches give the same losses and gradients as the production PyG batches.

Deterministic, FP32, DropPath off, M1 (stage 3) in eval mode with argmax distances. Prints one JSON line per task.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fastdemol  # noqa: E402,F401  (puts the reference experiment on sys.path)

from engine import LOCAL, load_config  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from cells import attach_batch  # noqa: E402
from demol3d import DeMol3D  # noqa: E402
from eval_gates import M1_LOCAL, M1_SHA256  # noqa: E402
from m1_models import FrozenSampler, TGTNet  # noqa: E402
from noise import noisy_distances  # noqa: E402
from sidecar import Cohort, dense_positions, pair_index, sha256_file, sidecar_shards, true_bins  # noqa: E402
from m1_models import molecule_mean_ce  # noqa: E402
from molgap.demol_cin import DeMolCIN  # noqa: E402

from fastdemol import PureTask, Stage2Fast, Stage3Fast, Store, collate, shape_of  # noqa: E402


def reference_loss(task, model, batch, cfg, norm, sampler):
    mean, std = norm
    if task == "pure":
        return torch.nn.functional.l1_loss(model(batch), (batch.y - mean) / std)
    if task == "stage2":
        generator = torch.Generator().manual_seed(7)
        dense, mask = dense_positions(batch), batch.execution_layout["mask"]
        distance = noisy_distances(dense, mask.float(), cfg["noise_sigma"], generator,
                                   nu=cfg["noise_nu"], normalize=cfg["noise_normalize"])
    else:
        distance = sampler.distances(batch, stochastic=False)
    distance = distance * batch.valid_mol[:, None, None]
    gap, atoms = model(batch, distance)
    valid = batch.valid_mol.float()
    gap_l1 = (torch.nn.functional.l1_loss(gap, (batch.y - mean) / std, reduction="none") * valid).sum() / valid.sum()
    g, i, j = pair_index(batch)
    _, bins = true_bins(batch, g, i, j)
    denoise, _ = molecule_mean_ce(model.logits(atoms, g, i, j), bins, g, batch.num_graphs)
    return gap_l1 + cfg["lambda_denoise"] * denoise


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, value in LOCAL.items():
        parser.add_argument("--" + name.replace("_", "-"), default=value)
    parser.add_argument("--cells", required=True, type=Path)
    parser.add_argument("--m1", type=Path, default=M1_LOCAL)
    parser.add_argument("--m2", type=Path, help="DeMol3D weights; without it the zero-init 3D hooks are perturbed")
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64",
                        help="float64 removes rounding-order noise and exposes real differences")
    parser.add_argument("--tasks", nargs="+", default=["pure", "stage2", "stage3"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    dtype = getattr(torch, args.dtype)
    shards = sidecar_shards(args.sidecar_dir, args.train_manifest, args.dev_manifest, args.dev_dir)
    cohort = Cohort(args.fixed, shards, "train", rows=args.rows, cells=args.cells)
    store = Store(cohort, "cpu")
    labels = cohort.labels[:cohort.num_rows]
    norm = (float(labels.mean(dtype=np.float64)), float(labels.std(dtype=np.float64)))
    # A shuffled batch (mixed sizes, the hardest padding case) and the last rows of a size-sorted pass.
    rng = np.random.default_rng(3)
    mixed = rng.choice(args.rows, args.batch_size, replace=False)
    largest = np.argsort(cohort.sizes(), kind="stable")[-args.batch_size:]
    m1 = None
    if "stage3" in args.tasks:
        if sha256_file(args.m1) != M1_SHA256:
            raise ValueError("M1 checkpoint differs")
        m1 = TGTNet("m1")
        m1.load_state_dict(torch.load(args.m1, map_location="cpu", weights_only=False)["model"])
        m1 = m1.to(dtype).eval().requires_grad_(False)
    default = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    worst = 0.0
    for task in args.tasks:
        cfg = load_config("stage3" if task == "stage3" else "stage2")
        torch.manual_seed(42)
        if task == "pure":
            model = DeMolCIN(drop_path=0.0)
        else:
            model = DeMol3D()
            if args.m2:
                model.load_state_dict(torch.load(args.m2, map_location="cpu", weights_only=True)["model"])
            else:
                with torch.no_grad():
                    for name, p in model.named_parameters():
                        if p.abs().sum() == 0:
                            p.normal_(std=0.02)
            model.drop_path = 0.0
        model = model.to(dtype).train()
        if task != "pure" and dtype == torch.float64:  # the reference casts the aux logits to float32
            model.logits = lambda ha, g, i, j, m=model: m.head(
                torch.cat((ha[g, i] + ha[g, j], (ha[g, i] - ha[g, j]).abs()), dim=-1))
        for name, rows in (("mixed", mixed), ("largest", largest)):
            batch = attach_batch(cohort.make_batch(rows), [cohort.cell(int(r)) for r in rows])
            for field in ("atom_spse", "bond_spse", "pos", "y"):
                batch[field] = batch[field].to(dtype)
            batch.cell_ctx = type(batch.cell_ctx)(batch, batch.num_graphs, batch.atom_spse)
            sampler = FrozenSampler(m1) if task == "stage3" else None
            model.zero_grad(set_to_none=True)
            expected = reference_loss(task, model, batch, cfg, norm, sampler)
            expected.backward()
            reference = {n: None if p.grad is None else p.grad.clone() for n, p in model.named_parameters()}

            fast = {"pure": lambda: PureTask(model, norm), "stage2": lambda: Stage2Fast(model, norm, cfg),
                    "stage3": lambda: Stage3Fast(model, norm, cfg, m1)}[task]()
            if task == "stage3":
                fast.sample = False
                fast.centers = fast.centers.to(dtype)
            caps = shape_of([store.totals(rows)])
            caps = {k: v + (7 if k not in ("L", "sink") else 0) for k, v in caps.items()}  # extra padding
            caps["sink"] += 1
            padded = collate(store, torch.from_numpy(rows), caps, dense=fast.dense, pairs=fast.pairs,
                             edges=fast.edges)
            for field in ("atom_spse", "bond_spse", "y") + (("dense_pos",) if fast.dense else ()):
                setattr(padded, field, getattr(padded, field).to(dtype))
            padded.cell_ctx = type(padded.cell_ctx)(padded, padded.num_graphs, padded.atom_spse)
            noise = None
            if fast.noise:
                generator = torch.Generator().manual_seed(7)
                noise = torch.randn((len(rows), caps["L"], 3), generator=generator)
            model.zero_grad(set_to_none=True)
            actual, _ = fast.loss(padded, noise)
            actual.backward()
            grad_diff, grad_scale, mismatch = 0.0, 0.0, []
            for n, p in model.named_parameters():
                a, b = reference[n], p.grad
                if a is None or b is None:
                    if (a is None) != (b is None) and (b if a is None else a).abs().max() > 0:
                        mismatch.append(n)
                    continue
                grad_diff = max(grad_diff, float((a - b).abs().max()))
                grad_scale = max(grad_scale, float(a.abs().max()))
            record = dict(task=task, batch=name, dtype=args.dtype, loss_reference=float(expected),
                          loss_padded=float(actual), loss_diff=float((expected - actual).abs()),
                          grad_max_diff=grad_diff, grad_max=grad_scale, grad_presence_mismatch=mismatch)
            worst = max(worst, record["loss_diff"], grad_diff / max(grad_scale, 1e-30))
            print(json.dumps(record), flush=True)
    torch.set_default_dtype(default)
    print(json.dumps(dict(worst_relative=worst)))


if __name__ == "__main__":
    main()
