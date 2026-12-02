"""Train the four Stage 1B FP32 pure-2D GPTrans arms."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Batch, Data

from molgap.distillation import atomic_json_write, atomic_torch_save
from molgap.family_training_recipe import ScheduleSpec
from molgap.gptrans_bond_pair_norm import construct_family_model
from molgap.gptrans_execution_backend import bind_model_layout, prepare_layout, prepared_forward
from molgap.gptrans_execution_hotpath import BoundForeachEMA, MODEL_FIELDS, ReusedWeightView
from molgap.packed_graph_dataset import PackedGraphDataset
from molgap.training.core import optimizer_update
from contract import (ACTIVE, ARRAY_FILES, DEV, DEV_START, DEV_STOP, LAYERS, MAX_3D_ERROR_EV,
                      ROWS, SEED, TARGET_FORMAT, TEACHER_SHA, TRAIN, WIDTH, sha, update_topology_digest)

ARMS = ("scratch", "uniform_3d_ccmd", "q1_gated_3d_ccmd", "random_15pct_3d_ccmd")
GPU_GROUPS = (ARMS[:2], ARMS[2:])
WEIGHT = 0.05
BATCH_SIZE = 256
PASSES = 60
T4_MEMORY_LIMIT = 6_500_000_000
SCHEDULE = ScheduleSpec("warmup_cosine_epoch", PASSES, warmup_units=4)


def load_graphs(root, files, start, stop):
    graphs = []
    for rel, expected_hash in files:
        path = root / rel
        if sha(path) != expected_hash:
            raise ValueError(f"Fixed shard hash mismatch: {path}")
        for graph in PackedGraphDataset(path).topology_only():
            graphs.append(Data(x=graph.x, edge_index=graph.edge_index, edge_attr=graph.edge_attr,
                               y=graph.y.reshape(-1).float(), source_idx=graph.source_idx.reshape(-1)))
    if not np.array_equal([int(g.source_idx) for g in graphs], np.arange(start, stop)):
        raise ValueError(f"Fixed source indices must be exactly [{start}, {stop})")
    return graphs


def load_targets(root, training):
    manifest_path = root / "target_manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if (manifest["format"], manifest["rows"], manifest["teacher_checkpoint_sha256"], manifest["layers"],
        manifest["atom_layer"], manifest["width"], manifest["dtype"]) != (
            TARGET_FORMAT, [0, ROWS], TEACHER_SHA, list(range(1, LAYERS + 1)), LAYERS, WIDTH, "float16"):
        raise ValueError("CCMD targets do not match the frozen P1 contract")
    for name in ARRAY_FILES:
        record = manifest["files"][name]
        path = root / name
        if path.stat().st_size != record["bytes"] or sha(path) != record["sha256"]:
            raise ValueError(f"CCMD file does not match its manifest: {name}")
    with np.load(root / "rows.npz") as arrays:
        rows, ptr, q1, random, e2, e3 = (arrays[key] for key in
            ("source_idx", "atom_ptr", "q1_mask", "random_mask", "e_2d", "e_3d"))
    if not np.array_equal(rows, np.arange(ROWS)) or ptr.shape != (ROWS + 1,) or ptr[0] != 0:
        raise ValueError("CCMD target rows or atom offsets differ")
    if not np.array_equal(np.diff(ptr), [g.num_nodes for g in training]):
        raise ValueError("CCMD atom counts differ from the student topology")
    if q1.dtype != bool or random.dtype != bool or q1.shape != (ROWS,) or random.shape != (ROWS,):
        raise ValueError("Invalid CCMD gate shapes or dtypes")
    gain = e2 - e3
    eligible = np.flatnonzero((gain > 0) & (e3 <= MAX_3D_ERROR_EV))
    expected_q1 = np.sort(eligible[np.argsort(-gain[eligible], kind="stable")[:ACTIVE]])
    expected_random = np.sort(np.random.default_rng(SEED).choice(ROWS, ACTIVE, replace=False))
    if (not np.isfinite([e2, e3]).all() or q1.sum() != ACTIVE or random.sum() != ACTIVE or
            not np.array_equal(np.flatnonzero(q1), expected_q1) or
            not np.array_equal(np.flatnonzero(random), expected_random)):
        raise ValueError("CCMD gates do not match the registered selection")
    alignment = []
    for i in range(0, ROWS, 50_000):
        digest = hashlib.sha256()
        for graph in training[i:i + 50_000]:
            update_topology_digest(digest, graph)
        alignment.append(digest.hexdigest())
    if alignment != manifest["fixed_topology_sha256"]:
        raise ValueError("Teacher/student atom order differs")
    mol = np.load(root / "molecules.npy", mmap_mode="r")
    atoms = np.load(root / "atoms.npy", mmap_mode="r")
    if (mol.shape != (ROWS, LAYERS, WIDTH) or atoms.shape != (ptr[-1], WIDTH) or
            mol.dtype != np.float16 or atoms.dtype != np.float16):
        raise ValueError("CCMD embedding layout differs")
    return (ptr, mol, atoms, dict(zip(ARMS[1:], (np.ones(ROWS, dtype=bool), q1, random)))), sha(manifest_path)


def resident_batches(graphs):
    sizes = np.array([g.num_nodes for g in graphs])
    randomized = np.random.default_rng(SEED).permutation(len(graphs))
    order = randomized[np.argsort(sizes[randomized], kind="stable")]
    batches = []
    for offset in range(0, len(order), BATCH_SIZE):
        indexes = order[offset:offset + BATCH_SIZE]
        batch = prepare_layout(Batch.from_data_list([graphs[i] for i in indexes]))
        batches.append((batch.to("cuda", *MODEL_FIELDS, "y"), indexes, sizes[indexes]))
    return batches


def resident_auxiliary(train, targets, arm):
    if arm == "scratch":
        return [None] * len(train)
    ptr, molecules, atoms, masks = targets
    result = []
    for batch, indices, sizes in train:
        active = np.flatnonzero(masks[arm][indices])
        if len(active) == 0:
            result.append(None)
            continue
        rows = indices[active]
        width = batch.execution_layout["max_nodes"]
        atom_index = np.concatenate([j * width + np.arange(sizes[j]) for j in active])
        atom_weight = np.repeat(1.0 / sizes[active].astype(np.float32)**2, sizes[active])
        target_atoms = np.concatenate([atoms[ptr[row]:ptr[row + 1]] for row in rows])
        result.append(tuple(torch.from_numpy(array).cuda() for array in
                            (active, atom_index, atom_weight, molecules[rows], target_atoms)))
    if sum(len(data[0]) for data in result if data is not None) != (ROWS if arm == ARMS[1] else ACTIVE):
        raise ValueError(f"Incorrect coverage in {arm}")
    return result


@torch.inference_mode()
def evaluate(model, dev, mean, std):
    predictions = torch.empty(DEV_STOP - DEV_START, device="cuda")
    for batch, indexes, _ in dev:
        predictions[indexes] = prepared_forward(model, batch) * std + mean
    return predictions.cpu().numpy()


def save_array(path, array):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.save(f, array)
    temp.replace(path)


def bare_model():
    return bind_model_layout(construct_family_model(None, None))


def check_head_free(model, dev, path):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    clean = bare_model().cuda().eval()
    clean.load_state_dict(checkpoint["model"], strict=True)
    with torch.inference_mode():
        for batch, _, _ in (dev[0], dev[-1]):
            if not torch.equal(prepared_forward(model, batch), prepared_forward(clean, batch)):
                raise ValueError("Head-free disk reload changed pure-2D predictions")


def run_arm(arm, train, targets, targets_sha, dev, truth, mean, std, output, passes, smoke, resume):
    output.mkdir(parents=True, exist_ok=resume)
    if resume and (output / "summary.json").is_file():
        previous = json.loads((output / "summary.json").read_bytes())
        if previous["target_manifest_sha256"] != targets_sha or len(previous["passes"]) != passes:
            raise ValueError("Completed arm input or pass count differs")
        return previous
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    auxiliary = resident_auxiliary(train, targets, arm)
    model = bare_model().cuda()
    state_id = hashlib.sha256()
    for tensor in model.state_dict().values():
        state_id.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    init_sha = state_id.hexdigest()
    heads = None
    if arm != "scratch":
        with torch.random.fork_rng(devices=[]):
            heads = nn.ModuleDict({name: nn.Linear(WIDTH, WIDTH, bias=False) for name in ("mol", "atom")})
            for head in heads.values():
                nn.init.eye_(head.weight)
            heads.cuda()
    parameters = tuple(model.parameters()) + (() if heads is None else tuple(heads.parameters()))
    optimizer = torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.05, fused=True)
    ema = BoundForeachEMA(model, 0.999)
    view = ReusedWeightView()
    logs = []
    best, best_pass, start = float("inf"), 0, 0
    latest = output / "latest_training.pt"
    if resume and latest.is_file():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if (state["arm"], state["initialization_sha256"], state["target_manifest_sha256"]) != (arm, init_sha, targets_sha):
            raise ValueError("Resume checkpoint inputs differ")
        model.load_state_dict(state["live"], strict=True)
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        if heads is not None:
            heads.load_state_dict(state["heads"], strict=True)
        torch.cuda.set_rng_state(state["cuda_rng"])
        logs = state["logs"]
        best, best_pass, start = state["best"], state["best_pass"], len(logs)
        del state
    captured = []
    active_targets = None

    def capture(_, __, result):
        if active_targets is not None:
            captured.append(result[0][:, 1:])

    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "local")
    for epoch in range(start, passes):
        started = time.monotonic()
        model.train()
        hooks = [block.register_forward_hook(capture) for block in model.blocks] if heads is not None else []
        lr = SCHEDULE.pre_update_lr(epoch, 0.001)
        optimizer.param_groups[0]["lr"] = lr
        totals = torch.zeros(4, device="cuda", dtype=torch.float64)
        for step, index in enumerate(np.random.default_rng(SEED + epoch).permutation(len(train))):
            batch, _, _ = train[index]
            active_targets = auxiliary[index]
            target = (batch.y.view(-1) - mean) / std

            def objective():
                prediction = prepared_forward(model, batch)
                gap = F.l1_loss(prediction, target)
                if active_targets is None:
                    return gap, (gap.detach(), 0, 0, gap.detach())
                active, atom_index, atom_weight, target_mol, target_atoms = active_targets
                mask = batch.execution_layout["mask"]
                pool = (mask.float() / mask.sum(1, keepdim=True)).unsqueeze(1)
                pooled = torch.stack([torch.bmm(pool, nodes).squeeze(1).index_select(0, active)
                                      for nodes in captured], dim=1)
                final = captured[-1].flatten(0, 1).index_select(0, atom_index)
                captured.clear()
                student_mol = F.normalize(heads["mol"](pooled), dim=-1)
                student_atoms = F.normalize(heads["atom"](final), dim=-1)
                mol = (student_mol - target_mol.float()).square().sum(-1).mean()
                atom = ((student_atoms - target_atoms.float()).square().sum(-1) * atom_weight).sum() / len(active)
                loss = gap + WEIGHT * (mol + atom)
                return loss, (gap.detach(), mol.detach(), atom.detach(), loss.detach())

            _, metrics = optimizer_update(
                model, optimizer, objective, clip_norm=1.0, check_finite=smoke or step % 50 == 0,
                clip_parameters=parameters, ema=ema)
            for total, metric in zip(totals.unbind(), metrics, strict=True):
                total.add_(metric * len(target))
            if epoch == 0 and step in (0, 63, 127, 255):
                print(f"GPU {gpu} {arm} pass 1 update {step + 1}/{len(train)}", flush=True)
        torch.cuda.synchronize()
        training_seconds = time.monotonic() - started
        for hook in hooks:
            hook.remove()
        model.eval()
        torch.use_deterministic_algorithms(True)
        with view.use(model, ema, "ema"):
            predictions = evaluate(model, dev, mean, std)
            mae = float(np.mean(np.abs(predictions.astype(np.float64) - truth)))
            if not np.isfinite(mae):
                raise ValueError("Non-finite development MAE")
            checkpoint = dict(model=ema.state_dict(), mean_eV=mean, std_eV=std, pass_index=epoch + 1,
                              architecture="degree_bond_local_pair_update_norm_ema999")
            if mae < best:
                best, best_pass = mae, epoch + 1
                atomic_torch_save(checkpoint, output / "best_model.pt")
                save_array(output / "dev_preds_best.npy", predictions)
            if smoke and epoch == 0:
                check_head_free(model, dev, output / "best_model.pt")
            if epoch + 1 == passes:
                atomic_torch_save(checkpoint, output / "final_ema.pt")
                save_array(output / f"dev_preds_pass{passes}.npy", predictions)
        torch.use_deterministic_algorithms(False)
        gap, mol, atom, loss = (value / ROWS for value in totals.tolist())
        row = dict(arm=arm, pass_index=epoch + 1, lr=lr, train_rows=ROWS, normalized_gap_l1=gap,
                   molecule_loss=mol, atom_loss=atom, weighted_aux_loss=WEIGHT * (mol + atom),
                   total_loss=loss, dev_mae_eV=mae, train_seconds=training_seconds,
                   train_rows_per_second=ROWS / training_seconds, wall_seconds=time.monotonic() - started)
        logs.append(row)
        print(json.dumps(row), flush=True)
        if not smoke:
            atomic_torch_save(dict(arm=arm, initialization_sha256=init_sha, target_manifest_sha256=targets_sha,
                live=model.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict(),
                cuda_rng=torch.cuda.get_rng_state(), heads=None if heads is None else heads.state_dict(),
                logs=logs, best=best, best_pass=best_pass), latest)
    result = dict(arm=arm, initialization_sha256=init_sha, target_manifest_sha256=targets_sha,
                  best_pass=best_pass, best_mae_eV=best, peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  passes=logs, finite_gradients_all_updates=smoke, head_free_reload_bit_identical=smoke,
                  device=torch.cuda.get_device_name(), torch_version=torch.__version__)
    temp = output / "train_log.tmp"
    temp.write_text("".join(json.dumps(row) + "\n" for row in logs), encoding="utf-8")
    temp.replace(output / "train_log.jsonl")
    atomic_json_write(result, output / "summary.json")
    return result


def paired_decision(output, truth):
    definitions = [(ARMS[2], reference) for reference in (ARMS[0], ARMS[1], ARMS[3])]
    definitions.append((ARMS[1], ARMS[0]))
    errors = {}
    for arm in ARMS:
        prediction = np.load(output / arm / f"dev_preds_pass{PASSES}.npy")
        if prediction.shape != truth.shape or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid final development predictions for {arm}")
        errors[arm] = np.abs(prediction.astype(np.float64) - truth)
    deltas = np.array([errors[candidate] - errors[reference] for candidate, reference in definitions])
    rng = np.random.default_rng(SEED)
    means = np.empty((len(definitions), 10_000))
    for i in range(0, means.shape[1], 50):
        indices = rng.integers(0, len(truth), size=(50, len(truth)), dtype=np.int32)
        for j, delta in enumerate(deltas):
            means[j, i:i + 50] = delta[indices].mean(1)
    comparisons = []
    for j, (candidate, reference) in enumerate(definitions):
        low, high = np.quantile(means[j], (0.025, 0.975))
        comparisons.append(dict(candidate=candidate, reference=reference, delta_mae_eV=float(deltas[j].mean()),
                                lower_95_eV=float(low), upper_95_eV=float(high)))
    atomic_json_write(dict(comparisons=comparisons, seed=SEED, samples=means.shape[1],
                           dev_rows=[DEV_START, DEV_STOP], pass_index=PASSES,
                           q1_supported=all(row["upper_95_eV"] < 0 for row in comparisons[:3])),
                      output / "decision.json")


def finalize(output, dev_path, smoke):
    results = {arm: json.loads((output / arm / "summary.json").read_bytes()) for arm in ARMS}
    if (len({r["initialization_sha256"] for r in results.values()}) != 1 or
            len({r["target_manifest_sha256"] for r in results.values()}) != 1 or
            any(len(r["passes"]) != (2 if smoke else PASSES) for r in results.values())):
        raise ValueError("Workers disagree on initialization, targets or pass count")
    if not smoke:
        development = load_graphs(dev_path, DEV, DEV_START, DEV_STOP)
        truth = np.array([float(g.y) for g in development], dtype=np.float64)
        paired_decision(output, truth)
    atomic_json_write(results, output / "summary.json")
    return results


def selected(value):
    arms = tuple(name for name in value.split(",") if name)
    if not arms or len(set(arms)) != len(arms) or any(name not in ARMS for name in arms):
        raise ValueError(f"Unknown or repeated arm selection: {value}")
    return arms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--dev", required=True, type=Path)
    parser.add_argument("--targets", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--finalize-only", action="store_true")
    args = parser.parse_args()
    arms = selected(args.arms)
    torch.set_num_threads(int(os.environ.get("MOLGAP_TORCH_THREADS", "4")))
    if args.finalize_only:
        finalize(args.output, args.dev, args.smoke)
        return
    if args.train is None or args.targets is None:
        parser.error("training requires --train and --targets")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.cuda.get_device_name()
    if args.smoke:
        if "RTX 5060" not in device:
            raise ValueError(f"Expected RTX 5060, found {device}")
    else:
        visibility = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visibility not in ("0", "1") or arms != GPU_GROUPS[int(visibility)] or (
                torch.cuda.device_count() != 1 or device != "Tesla T4"):
            raise ValueError(f"Worker allocation mismatch: GPU {visibility}, device {device}, arms {arms}")
        torch.cuda.set_per_process_memory_fraction(T4_MEMORY_LIMIT / torch.cuda.get_device_properties(0).total_memory)
    print(f"GPU {os.environ.get('CUDA_VISIBLE_DEVICES', 'local')} ({device}) preparing {arms}", flush=True)
    training = load_graphs(args.train, TRAIN, 0, ROWS)
    values = np.array([float(graph.y) for graph in training], dtype=np.float64)
    mean, std = float(values.mean()), float(values.std())
    targets, targets_sha = load_targets(args.targets, training)
    train = resident_batches(training)
    del training
    development = load_graphs(args.dev, DEV, DEV_START, DEV_STOP)
    truth = np.array([float(graph.y) for graph in development], dtype=np.float64)
    dev = resident_batches(development)
    del development
    print(f"{device} resident batches train={len(train)} dev={len(dev)}", flush=True)
    for arm in arms:
        torch.cuda.empty_cache()
        run_arm(arm, train, targets, targets_sha, dev, truth, mean, std, args.output / arm,
                2 if args.smoke else PASSES, args.smoke, args.resume)


if __name__ == "__main__":
    main()
