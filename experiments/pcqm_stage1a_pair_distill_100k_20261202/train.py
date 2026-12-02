"""Four-arm Stage 1A experiment using the existing FP32 GPTrans model and update."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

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

ARMS = ("scratch", "teacher_2d_cos", "shuffled_3d_cos", "real_3d_cos")
TRAIN = (
    ("train/train_shard_0000.pt", "8cc4c6373c22c8f72ac302f514bb657c5b40a9a1c620c6228b760380ebec705e"),
    ("train/train_shard_0001.pt", "c8cb535c1da6e0f3f851aee530c7903ba6dae9e0856b0bcb695564103b8bd8bd"),
)
DEV = (
    ("train/train_shard_0010.pt", "1a37dc5d458396b590044d978526822e6d1cb35df223de913a837dc7277d64c1"),
)
WEIGHT = 0.2
BATCH_SIZE = 256
SEED = 42
SCHEDULE = ScheduleSpec("warmup_cosine_epoch", 60, warmup_units=4)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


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


def load_targets(root):
    path = root / "pairs.npz"
    manifest = json.loads((root / "pair_manifest.json").read_text(encoding="utf-8"))
    if sha(path) != manifest["sha256"] or manifest["rows"] != [0, 100_000]:
        raise ValueError("Pair target digest or row binding mismatch")
    if manifest["teacher_checkpoint_sha256"] != "1a4ee0c38f1a1892211549826cbf9e13f8fba50009f1a95ee6f83ed48c59d068":
        raise ValueError("Pair targets did not come from the frozen P1 teacher")
    with np.load(path) as f:
        rows, ptr, hop1, uv, cos2, cos3 = (f[k] for k in
            ("source_idx", "ptr", "hop1", "endpoints", "cos_2d", "cos_3d"))
    if not np.array_equal(rows, np.arange(100_000)) or ptr[0] or ptr[-1] != len(uv):
        raise ValueError("Malformed row mapping for pair targets")
    shuffled = cos3.copy()
    rng = np.random.default_rng(SEED)
    for begin, end, count in zip(ptr[:-1], ptr[1:], hop1):
        mid = begin + count
        shuffled[begin:mid] = rng.permutation(cos3[begin:mid])
        shuffled[mid:end] = rng.permutation(cos3[mid:end])
    return ptr, uv, np.stack((cos2, shuffled, cos3), axis=1)


def resident_batches(graphs, targets=None):
    sizes = np.array([g.num_nodes for g in graphs])
    # Fixed size-sorted membership, seed-shuffled ties and independently shuffled batches per pass.
    randomized = np.random.default_rng(SEED).permutation(len(graphs))
    order = randomized[np.argsort(sizes[randomized], kind="stable")]
    ptr, uv, values = targets if targets is not None else (None, None, None)
    batches = []
    for offset in range(0, len(order), BATCH_SIZE):
        indexes = order[offset:offset + BATCH_SIZE]
        batch = prepare_layout(Batch.from_data_list([graphs[i] for i in indexes]))
        auxiliary = None
        if targets is not None:
            packed = []
            for j, i in enumerate(indexes):
                a, b = ptr[i:i + 2]
                if np.any(uv[a:b] >= sizes[i]):
                    raise ValueError(f"Pair endpoint outside molecule {i}")
                packed.append(uv[a:b].astype(np.int64) + j * (batch.execution_layout["max_nodes"] + 1) + 1)
            endpoints = torch.from_numpy(np.concatenate(packed)).cuda()
            scores = torch.from_numpy(np.concatenate([values[ptr[i]:ptr[i + 1]] for i in indexes])).cuda()
            auxiliary = (endpoints, scores)
        batches.append((batch.to("cuda", *MODEL_FIELDS, "y"), indexes, auxiliary))
    return batches


@torch.inference_mode()
def evaluate(model, dev, mean, std):
    predictions = torch.empty(50_000, device="cuda")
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


def run_arm(arm, train, dev, truth, mean, std, output, passes, smoke, resume=False):
    output.mkdir(parents=True, exist_ok=resume)
    if resume and (output / "summary.json").is_file():
        return json.loads((output / "summary.json").read_bytes())
    torch.manual_seed(SEED)
    model = bare_model().cuda()
    state_id = hashlib.sha256()
    for tensor in model.state_dict().values():
        state_id.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    nn_init = torch.Generator().manual_seed(SEED)
    if arm != "scratch":
        with torch.random.fork_rng(devices=[]):
            torch.random.set_rng_state(nn_init.get_state())
            head = nn.Linear(256, 32, bias=False).cuda()
        column = ARMS.index(arm) - 1
    else:
        head = None
    parameters = tuple(model.parameters()) + (() if head is None else tuple(head.parameters()))
    optimizer = torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.05, fused=True)
    ema = BoundForeachEMA(model, 0.999)
    view = ReusedWeightView()
    logs = []
    best, start = float("inf"), 0
    latest = output / "latest_training.pt"
    if resume and latest.is_file():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["arm"] != arm or state["initialization_sha256"] != state_id.hexdigest():
            raise ValueError("Resume checkpoint arm or initialization differs")
        model.load_state_dict(state["live"], strict=True)
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        if head is not None:
            head.load_state_dict(state["head"], strict=True)
        torch.cuda.set_rng_state(state["cuda_rng"])
        logs = state["logs"]
        best, best_pass, start = state["best"], state["best_pass"], len(logs)
        del state
    torch.cuda.reset_peak_memory_stats()
    first_batch, _, _ = dev[0]
    if head is not None:
        captured = []
        hook = model.blocks[-1].register_forward_hook(lambda _, args, out: captured.append(out[0]))
    for epoch in range(start, passes):
        started = time.monotonic()
        model.train()
        lr = SCHEDULE.pre_update_lr(epoch, 0.001)
        optimizer.param_groups[0]["lr"] = lr
        totals = torch.zeros(4, device="cuda", dtype=torch.float64)
        for step, index in enumerate(np.random.default_rng(SEED + epoch).permutation(len(train))):
            batch, _, auxiliary = train[index]
            target = (batch.y.view(-1) - mean) / std

            def objective():
                prediction = prepared_forward(model, batch)
                gap = F.l1_loss(prediction, target)
                if head is None:
                    return gap, (gap.detach() * len(target), 0, 0, gap.detach() * len(target))
                endpoints, values = auxiliary
                nodes = captured.pop()
                z = F.normalize(head(nodes.flatten(0, 1)), dim=-1)
                u, v = endpoints.unbind(1)
                errors = ((z[u] * z[v]).sum(-1) - values[:, column].float()).square()
                pair = errors.sum() / max(1, len(u))
                loss = gap + WEIGHT * pair
                return loss, (gap.detach() * len(target), errors.detach().sum(), len(u), loss.detach() * len(target))

            _, (gap, pair, count, loss) = optimizer_update(
                model, optimizer, objective, clip_norm=1.0, check_finite=smoke or step % 50 == 0,
                clip_parameters=parameters, ema=ema)
            totals[0].add_(gap)
            totals[1].add_(pair)
            totals[2].add_(count)
            totals[3].add_(loss)
        torch.cuda.synchronize()
        training_seconds = time.monotonic() - started
        model.eval()
        torch.use_deterministic_algorithms(True)
        if head is not None:
            hook.remove()
        with view.use(model, ema, "ema"):
            predictions = evaluate(model, dev, mean, std)
            mae = float(np.mean(np.abs(predictions.astype(np.float64) - truth)))
            if not np.isfinite(mae):
                raise ValueError("Non-finite development MAE")
            checkpoint = dict(model=ema.state_dict(), mean_eV=mean, std_eV=std, pass_index=epoch + 1,
                              architecture="degree_bond_local_pair_update_norm_ema999")
            if smoke and epoch == 0:
                clean = bare_model().cuda().eval()
                attached = model.blocks[-1].register_forward_hook(lambda _, args, out: captured.append(out[0])) if head is not None else None
                try:
                    with torch.inference_mode():
                        reference = prepared_forward(model, first_batch)
                        clean.load_state_dict(checkpoint["model"], strict=True)
                        observed = prepared_forward(clean, first_batch)
                    if not torch.equal(reference, observed):
                        raise ValueError("Head-free reload changed pure-2D inference")
                finally:
                    if attached is not None:
                        attached.remove()
                        captured.clear()
                del clean
            if mae < best:
                best, best_pass = mae, epoch + 1
                atomic_torch_save(checkpoint, output / "best_model.pt")
                save_array(output / "dev_preds_best.npy", predictions)
            if epoch + 1 == passes:
                atomic_torch_save(checkpoint, output / "final_ema.pt")
                save_array(output / f"dev_preds_pass{passes}.npy", predictions)
        torch.use_deterministic_algorithms(False)
        if head is not None and epoch + 1 < passes:
            hook = model.blocks[-1].register_forward_hook(lambda _, args, out: captured.append(out[0]))
        gap, pair, count, loss = totals.tolist()
        row = dict(arm=arm, pass_index=epoch + 1, lr=lr, train_rows=100_000,
                   normalized_gap_l1=gap / 100_000, pair_mse=pair / count if count else None,
                   total_loss=loss / 100_000, dev_mae_eV=mae, train_seconds=training_seconds,
                   train_rows_per_second=100_000 / training_seconds,
                   wall_seconds=time.monotonic() - started)
        logs.append(row)
        print(json.dumps(row), flush=True)
        if not smoke:
            atomic_torch_save(dict(arm=arm, initialization_sha256=state_id.hexdigest(), live=model.state_dict(),
                ema=ema.state_dict(), optimizer=optimizer.state_dict(), cuda_rng=torch.cuda.get_rng_state(),
                head=None if head is None else head.state_dict(), logs=logs, best=best, best_pass=best_pass), latest)
    peak = torch.cuda.max_memory_reserved()
    result = dict(arm=arm, initialization_sha256=state_id.hexdigest(), best_pass=best_pass, best_mae_eV=best,
                  peak_reserved_bytes=peak, passes=logs, finite_gradients_all_updates=smoke)
    temp = output / "train_log.tmp"
    temp.write_text("".join(json.dumps(row) + "\n" for row in logs), encoding="utf-8")
    temp.replace(output / "train_log.jsonl")
    atomic_json_write(result, output / "summary.json")
    return result


def paired_decision(output, truth):
    error = {}
    for arm in ARMS:
        prediction = np.load(output / arm / "dev_preds_pass60.npy")
        error[arm] = np.abs(prediction.astype(np.float64) - truth)
    decisions = {}
    for arm in ARMS[:-1]:
        delta = error["real_3d_cos"] - error[arm]
        rng = np.random.default_rng(SEED)
        means = np.concatenate([delta[rng.integers(0, len(delta), size=(50, len(delta)))].mean(1)
                                for _ in range(200)])
        low, high = np.quantile(means, (0.025, 0.975))
        decisions[arm] = dict(delta_mae_eV=float(delta.mean()), lower_95_eV=float(low), upper_95_eV=float(high))
    atomic_json_write(dict(against=decisions, supported=all(d["upper_95_eV"] < 0 and d["delta_mae_eV"] < 0
                      for d in decisions.values())), output / "decision.json")


def dev_truth(path):
    development = load_graphs(path, DEV, 500_000, 550_000)
    truth = np.array([float(g.y) for g in development], dtype=np.float64)
    del development
    return truth


def finalize(output, dev_path, truth=None):
    """Merge the per-arm summaries written by independent GPU workers."""
    results = {}
    for arm in ARMS:
        path = output / arm / "summary.json"
        if not path.is_file():
            raise ValueError(f"Missing arm summary: {path}")
        results[arm] = json.loads(path.read_bytes())
    if len({r["initialization_sha256"] for r in results.values()}) != 1:
        raise ValueError("Backbone initialization differs across arms")
    atomic_json_write(results, output / "summary.json")
    if all((output / arm / "dev_preds_pass60.npy").is_file() for arm in ARMS):
        paired_decision(output, truth if truth is not None else dev_truth(dev_path))
    return results


def selected(value):
    arms = tuple(name for name in value.split(",") if name)
    if not arms or len(set(arms)) != len(arms) or any(name not in ARMS for name in arms):
        raise ValueError(f"Unknown or repeated arm selection: {value}")
    return arms


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path)
    parser.add_argument("--dev", required=True, type=Path)
    parser.add_argument("--targets", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--arms", default=",".join(ARMS), help="comma-separated subset of " + ",".join(ARMS))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--finalize-only", dest="finalize_only", action="store_true")
    args = parser.parse_args(argv)
    arms = selected(args.arms)
    torch.set_num_threads(int(os.environ.get("MOLGAP_TORCH_THREADS", "4")))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(f"Arms {list(arms)} torch_threads {torch.get_num_threads()}", flush=True)
    if args.finalize_only:
        print(json.dumps(finalize(args.output, args.dev)), flush=True)
        return
    if args.train is None or args.targets is None:
        raise ValueError("Training requires --train and --targets")
    training = load_graphs(args.train, TRAIN, 0, 100_000)
    train_target = np.array([float(g.y) for g in training], dtype=np.float64)
    mean, std = float(train_target.mean()), float(train_target.std())
    train = resident_batches(training, load_targets(args.targets))
    del training
    development = load_graphs(args.dev, DEV, 500_000, 550_000)
    truth = np.array([float(g.y) for g in development], dtype=np.float64)
    dev = resident_batches(development)
    del development
    print(f"{torch.cuda.get_device_name()} resident batches train={len(train)} dev={len(dev)}", flush=True)
    results = {}
    for arm in arms:
        torch.cuda.empty_cache()
        results[arm] = run_arm(arm, train, dev, truth, mean, std, args.output / arm,
                               2 if args.smoke else 60, args.smoke, resume=args.resume)
    if set(arms) == set(ARMS):
        finalize(args.output, args.dev, truth)


if __name__ == "__main__":
    main(sys.argv[1:])
