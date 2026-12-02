"""Train any of the four FP32 pure-2D Stage 1B arms."""

import argparse
from copy import copy
import json
import os
from pathlib import Path
import sys
import time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from molgap.distillation import atomic_json_write, atomic_torch_save
from molgap.family_training_recipe import ScheduleSpec
from molgap.gptrans_bond_pair_norm import construct_family_model
from molgap.gptrans_execution_backend import bind_model_layout, prepared_forward
from molgap.gptrans_execution_hotpath import BoundForeachEMA, MODEL_FIELDS, ReusedWeightView
from molgap.training.core import optimizer_update
from molgap.v4_runtime import state_dict_sha256

from cohort import Cohort, packed_indices
from contract import (ACCOUNTS, ACTIVE, ARCHITECTURE, ARMS, ATOM_WIDTH, AUX, BANKS, EMA, FORMAT,
                      LAYERS, LR, MAX_3D_ERROR_EV, PASSES, ROWS, SEED, TEACHER_SHA, WARMUP, WD, WIDTH, read, sha)

MEMORY = 6_000_000_000
SCHEDULE = ScheduleSpec("warmup_cosine_epoch", PASSES, warmup_units=WARMUP)


def bare_model():
    return bind_model_layout(construct_family_model(None, None))


class TargetBank:
    def __init__(self, root, manifest, mode, topology_ptr):
        with np.load(root / "rows.npz") as metadata:
            self.ptr = metadata["atom_ptr"]
            if mode == "q1":
                rows = metadata["source_idx"]
                if (rows.shape != (ACTIVE,) or rows[0] < 0 or rows[-1] >= ROWS
                        or (np.diff(rows) <= 0).any()):
                    raise ValueError("Sparse target rows differ")
                self.index = np.full(ROWS, -1, dtype=np.int32)
                self.index[rows] = np.arange(ACTIVE)
                self.fraction = ACTIVE / ROWS
            else:
                rows = np.arange(ROWS)
                e2, e3 = metadata["e_2d"], metadata["e_3d"]
                gain = e2 - e3
                eligible = np.flatnonzero((gain > 0) & (e3 <= MAX_3D_ERROR_EV))
                top = eligible[np.argsort(-gain[eligible], kind="stable")[:ACTIVE]]
                if (len(top) != ACTIVE or not np.isfinite([e2, e3]).all()
                        or not np.array_equal(np.sort(top), metadata["q1_source_idx"])):
                    raise ValueError("Full cohort Q1 ranking differs")
                self.index, self.fraction = rows, 1.0
        if (self.ptr.shape != (len(rows) + 1,) or self.ptr[0] != 0
                or not np.array_equal(np.diff(self.ptr), np.diff(topology_ptr)[rows])):
            raise ValueError("Target atom offsets and student topology differ")
        names = f"molecules_{mode}.npy", f"atoms_{mode}.npy"
        for name in names:
            check_file(root, manifest, name)
        self.molecules, self.atoms = (np.load(root / name, mmap_mode="r") for name in names)
        if (self.molecules.shape != (len(rows), len(LAYERS), WIDTH) or
                self.atoms.shape != (self.ptr[-1], ATOM_WIDTH) or
                self.molecules.dtype != np.float16 or self.atoms.dtype != np.float16):
            raise ValueError("Teacher embedding layout differs")

    def batch(self, batch, rows, sizes):
        ids = self.index[rows]
        active, = np.nonzero(ids >= 0)
        if not len(active):
            return None
        ids, sizes = ids[active], sizes[active]
        indices, _, local = packed_indices(self.ptr, ids)
        atom_index = np.repeat(active * batch.execution_layout["max_nodes"], sizes) + local
        atom_weight = np.repeat(sizes.astype(np.float32) ** -2, sizes)
        return tuple(torch.from_numpy(array).to("cuda", non_blocking=True) for array in
                     (active, atom_index, atom_weight, self.molecules[ids], self.atoms[indices]))


def check_file(root, manifest, name):
    path = root / name
    expected = manifest["files"][name]
    if (path.stat().st_size, sha(path)) != (expected["bytes"], expected["sha256"]):
        raise ValueError(f"Mounted target file digest differs: {path}")
    return path


def target_manifest(root, expected_sha, bank):
    path = root / "target_manifest.json"
    observed = sha(path)
    manifest = read(path)
    if (expected_sha != observed or
            (manifest["format"], manifest["teacher_checkpoint_sha256"], manifest["train_rows"],
             manifest["layers"], manifest["atom_width"], manifest["bank"], manifest["target_rows"]) !=
            (FORMAT, TEACHER_SHA, [0, ROWS], list(LAYERS), ATOM_WIDTH, bank, ACTIVE if bank == "q1" else ROWS)):
        raise ValueError(f"Mounted target bank differs: {root}")
    check_file(root, manifest, "rows.npz")
    return manifest


def to_gpu(batch):
    return copy(batch).to("cuda", *MODEL_FIELDS, "y", non_blocking=True)


@torch.inference_mode()
def evaluate(model, dev, truth, mean, std):
    result = torch.empty(len(truth), device="cuda")
    for batch, rows, _ in dev:
        result[torch.from_numpy(rows).to("cuda", non_blocking=True)] = prepared_forward(model, to_gpu(batch)) * std + mean
    return result.cpu().numpy()


def save_array(path, array):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.save(stream, array)
    temp.replace(path)


def verify_reload(dev, truth, norm, expected, path):
    clean = bare_model().cuda().eval()
    clean.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"], strict=True)
    observed = evaluate(clean, dev, truth, *norm)
    if observed.tobytes() != expected.tobytes():
        raise ValueError("Head-free checkpoint changed the 50K pure-2D predictions")


def run_arm(arm, train, bank, projection, dev, truth, norm, initial, target_sha, output, smoke):
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = bare_model().cuda()
    model.load_state_dict(initial, strict=True)
    init_sha = state_dict_sha256(model.state_dict())
    heads = None
    if bank is not None:
        with torch.random.fork_rng(devices=[]):
            heads = nn.ModuleList(nn.Linear(WIDTH, WIDTH, bias=False) for _ in range(2))
            for head in heads:
                nn.init.eye_(head.weight)
        heads.cuda()
    params = tuple(model.parameters()) + (() if heads is None else tuple(heads.parameters()))
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=WD, fused=True)
    ema = BoundForeachEMA(model, EMA)
    view = ReusedWeightView()
    logs, best = [], None
    latest = output / "latest_training.pt"
    if not smoke and latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if (state["arm"], state["initialization_sha256"], state["target_manifest_sha256"]) != (arm, init_sha, target_sha):
            raise ValueError("Training resume state belongs to different inputs")
        model.load_state_dict(state["live"], strict=True)
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        if heads is not None:
            heads.load_state_dict(state["heads"], strict=True)
        torch.cuda.set_rng_state(state["cuda_rng"])
        logs, best = state["logs"], state["best"]
        best["predictions"] = best["predictions"].numpy()
        del state
        atomic_torch_save(best["checkpoint"], output / "best_model.pt")
        save_array(output / "dev_preds_best.npy", best["predictions"])
        if len(logs) == PASSES:
            atomic_torch_save(dict(model=ema.state_dict(), mean_eV=norm[0], std_eV=norm[1],
                                   pass_index=PASSES, architecture=ARCHITECTURE), output / "final_ema.pt")
            save_array(output / "dev_preds_pass60.npy", logs[-1].pop("resume_predictions").numpy())
    active = None
    captured, final = [], []

    def capture(layer):
        def hook(_, __, result):
            if active is not None:
                features = result[0][:, 1:]
                captured.append(torch.bmm(pool, features.index_select(0, active[0])).squeeze(1))
                if layer == LAYERS[-1]:
                    final.append(features.flatten(0, 1).index_select(0, active[1]))
        return hook

    mean, std = norm
    device = torch.cuda.get_device_name()
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "local")
    passes = 2 if smoke else PASSES
    selected = np.linspace(0, len(train) - 1, 391, dtype=int) if smoke else np.arange(len(train))
    train_rows = sum(len(train[index][1]) for index in selected)
    print(f"GPU {gpu} {arm} ready: {device}, {train_rows:,} rows/pass, init {init_sha}", flush=True)
    for epoch in range(len(logs), passes):
        started = time.monotonic()
        model.train()
        hooks = [] if heads is None else [model.blocks[k - 1].register_forward_hook(capture(k)) for k in LAYERS]
        optimizer.param_groups[0]["lr"] = lr = SCHEDULE.pre_update_lr(epoch, LR)
        totals = torch.zeros(4, device="cuda", dtype=torch.float64)
        for step, index in enumerate(np.random.default_rng(SEED + epoch).permutation(selected)):
            source, rows, sizes = train[index]
            active = None if bank is None else bank.batch(source, rows, sizes)
            batch = to_gpu(source)
            target = (batch.y.view(-1) - mean) / std
            if active is not None:
                mask = batch.execution_layout["mask"].index_select(0, active[0])
                pool = (mask.float() / mask.sum(1, keepdim=True)).unsqueeze(1)

            def objective():
                gap = F.l1_loss(prepared_forward(model, batch), target)
                if active is None:
                    return gap, (gap.detach(), 0, 0, gap.detach())
                denominator = len(rows) * bank.fraction
                _, _, atom_weight, teacher_mol, teacher_atom = active
                molecule = F.normalize(heads[0](torch.stack(captured, dim=1)), dim=-1)
                atom = F.normalize(heads[1](final.pop()) @ projection, dim=-1)
                captured.clear()
                mol_loss = (molecule - teacher_mol.float()).square().sum(-1).mean(1).sum() / denominator
                atom_loss = ((atom - teacher_atom.float()).square().sum(-1) * atom_weight).sum() / denominator
                loss = gap + AUX * (mol_loss + atom_loss)
                return loss, (gap.detach(), mol_loss.detach(), atom_loss.detach(), loss.detach())

            _, metrics = optimizer_update(model, optimizer, objective, clip_norm=1.0,
                check_finite=smoke or step % 50 == 0, clip_parameters=params, ema=ema)
            for total, value in zip(totals.unbind(), metrics, strict=True):
                total.add_(value * len(rows))
            if epoch == 0 and step in (0, 15, 63, 255, 1023):
                print(f"GPU {gpu} {arm} pass 1 update {step + 1}/{len(selected)}", flush=True)
        torch.cuda.synchronize()
        train_seconds = time.monotonic() - started
        for hook in hooks:
            hook.remove()
        active = None
        model.eval()
        torch.use_deterministic_algorithms(True)
        with view.use(model, ema, "ema"):
            eval_started = time.monotonic()
            predictions = evaluate(model, dev, truth, mean, std)
            evaluation_seconds = time.monotonic() - eval_started
            mae = float(np.abs(predictions.astype(np.float64) - truth).mean())
            if not np.isfinite(mae):
                raise ValueError("Non-finite development MAE")
            if best is None or mae < best["mae"]:
                checkpoint = dict(model={name: tensor.detach().cpu().clone() for name, tensor in ema.state_dict().items()},
                                  mean_eV=mean, std_eV=std, pass_index=epoch + 1, architecture=ARCHITECTURE)
                best = dict(checkpoint=checkpoint, predictions=predictions, mae=mae)
            if smoke and epoch == 0:
                atomic_torch_save(best["checkpoint"], output / "best_model.pt")
                verify_reload(dev, truth, norm, predictions, output / "best_model.pt")
        torch.use_deterministic_algorithms(False)
        gap, mol, atom, loss = (value / train_rows for value in totals.tolist())
        metric = dict(arm=arm, pass_index=epoch + 1, lr=lr, train_rows=train_rows,
                      normalized_gap_l1=gap, molecule_loss=mol, atom_loss=atom,
                      weighted_aux_loss=AUX * (mol + atom), total_loss=loss, dev_mae_eV=mae,
                      train_seconds=train_seconds, evaluation_seconds=evaluation_seconds,
                      wall_seconds=time.monotonic() - started)
        logs.append(metric)
        print("TRAIN_LOG " + json.dumps(metric), flush=True)
        if not smoke and (epoch + 1) % 5 == 0:
            saved_logs = logs if epoch + 1 < PASSES else [*logs[:-1], dict(metric, resume_predictions=torch.from_numpy(predictions))]
            atomic_torch_save(dict(arm=arm, initialization_sha256=init_sha, target_manifest_sha256=target_sha,
                live=model.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict(),
                cuda_rng=torch.cuda.get_rng_state(), heads=None if heads is None else heads.state_dict(),
                logs=saved_logs, best=dict(best, predictions=torch.from_numpy(best["predictions"]))), latest)
            atomic_torch_save(best["checkpoint"], output / "best_model.pt")
            save_array(output / "dev_preds_best.npy", best["predictions"])
        if epoch + 1 == passes:
            atomic_torch_save(dict(model=ema.state_dict(), mean_eV=mean, std_eV=std, pass_index=passes,
                                   architecture=ARCHITECTURE), output / "final_ema.pt")
            save_array(output / f"dev_preds_pass{passes}.npy", predictions)
    result = dict(arm=arm, device=device, initialization_sha256=init_sha, target_manifest_sha256=target_sha,
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(), finite_gradients_all_updates=smoke,
                  head_free_reload_bit_identical=smoke, passes=logs, best_mae_eV=best["mae"],
                  best_pass=best["checkpoint"]["pass_index"])
    atomic_json_write(result, output / "summary.json")
    return result


def main(args):
    torch.set_num_threads(4 if args.smoke else 2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.cuda.get_device_name()
    if args.smoke:
        if "RTX 5060" not in device:
            raise ValueError(f"Smoke requires RTX 5060, observed {device}")
        arms = ARMS
    else:
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
        if (gpu not in ("0", "1") or torch.cuda.device_count() != 1 or device != "Tesla T4"
                or args.arm != ACCOUNTS[args.owner][-1][int(gpu)]):
            raise ValueError(f"Worker GPU/arm binding differs: {gpu} {device} {args.arm}")
        torch.cuda.set_per_process_memory_fraction(MEMORY / torch.cuda.get_device_properties(0).total_memory)
        arms = (args.arm,)
    available = ("full", "q1") if args.smoke else (ACCOUNTS[args.owner][2],)
    manifests = {bank: target_manifest(args.targets / bank, args.full_sha if bank == "full" else args.q1_sha, bank)
                 for bank in available}
    manifest = manifests[available[0]]
    if args.smoke and (manifests["q1"]["full_manifest_sha256"] != args.full_sha or
            manifests["q1"]["files"]["initialization.pt"] != manifest["files"]["initialization.pt"] or
            manifests["q1"]["files"]["projection.npy"] != manifest["files"]["projection.npy"]):
        raise ValueError("Full and sparse target banks disagree")
    initial_path = check_file(args.targets / available[0], manifest, "initialization.pt")
    initial = torch.load(initial_path, map_location="cpu", weights_only=True)
    if not args.smoke and state_dict_sha256(initial) != args.init_sha:
        raise ValueError("Mounted backbone initialization differs from smoke")
    training = Cohort(args.fixed, "train", manifest["fixed_topology_sha256"])
    sizes = training.xptr
    norm = float(training.labels.mean(dtype=np.float64)), float(training.labels.std(dtype=np.float64))
    train = training.batches()
    del training
    development = Cohort(args.fixed, "development")
    truth, dev = development.labels.astype(np.float64), development.batches()
    del development
    print(f"Prepared {len(train)} train batches, {len(dev)} dev batches on CPU", flush=True)
    results = {}
    for arm in arms:
        mode = BANKS[arm]
        name = "q1" if mode in ("q1", None) and "q1" in manifests else "full"
        root, bank_manifest = args.targets / name, manifests[name]
        bank = None if mode is None else TargetBank(root, bank_manifest, mode, sizes)
        projection = None if bank is None else torch.from_numpy(
            np.load(check_file(root, bank_manifest, "projection.npy"))).cuda()
        if projection is not None and (projection.shape, projection.dtype) != ((WIDTH, ATOM_WIDTH), torch.float32):
            raise ValueError("Fixed atom projection shape or precision differs")
        results[arm] = run_arm(arm, train, bank, projection, dev, truth, norm, initial,
                               args.q1_sha if name == "q1" else args.full_sha, args.output / arm, args.smoke)
        if not args.smoke:
            save_array(args.output / arm / "dev_labels.npy", truth)
    if args.smoke:
        atomic_json_write(results, args.output / "summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", required=True, type=Path)
    parser.add_argument("--targets", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--full-sha")
    parser.add_argument("--q1-sha")
    parser.add_argument("--init-sha")
    parser.add_argument("--owner", choices=ACCOUNTS)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args())
