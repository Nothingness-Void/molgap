"""Standalone Stage 1C worker using the accelerated FP32 GPTrans trainer primitives."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.data import Batch

from molgap.distillation import atomic_json_write, atomic_torch_save
from molgap.family_training_recipe import ScheduleSpec
from molgap.gptrans_execution_backend import prepare_layout, prepared_forward
from molgap.gptrans_execution_hotpath import BoundForeachEMA, MODEL_FIELDS, ReusedWeightView
from molgap.router import paired_bootstrap_mean
from molgap.training.core import optimizer_update

from cohorts import DEV, DEV_START, DEV_STOP, TRAIN, TRAIN_ROWS, load_coordinates, load_graphs
from model import ARCHITECTURE, SEED, SIGMA, WEIGHT, JointModel, PositionHead, backbone, digest

ARMS = ("p1_joint_control", "coord_pos_denoise_joint")
BATCH_SIZE = 256
PASSES = 60
SCHEDULE = ScheduleSpec("warmup_cosine_epoch", PASSES, warmup_units=4)


def resident_batches(graphs, coordinates=None):
    sizes = np.array([g.num_nodes for g in graphs])
    shuffled = np.random.default_rng(SEED).permutation(len(graphs))
    order = shuffled[np.argsort(sizes[shuffled], kind="stable")]
    batches = []
    for start in range(0, len(order), BATCH_SIZE):
        index = order[start:start + BATCH_SIZE]
        batch = prepare_layout(Batch.from_data_list([graphs[i] for i in index]))
        geometry = None
        if coordinates is not None:
            ptr, pos = coordinates
            layout = batch.execution_layout
            real = layout["mask"]
            dense = torch.zeros((*real.shape, 3), dtype=torch.float32)
            dense[real] = torch.cat([pos[ptr[i]:ptr[i + 1]] for i in index])
            pairs = (real[:, :, None] & real[:, None, :]).nonzero(as_tuple=True)
            geometry = dense.cuda(), tuple(t.cuda() for t in pairs)
        indices = torch.from_numpy(index).cuda()
        batches.append((batch.to("cuda", *MODEL_FIELDS, "y"), indices, geometry))
    return batches, hashlib.sha256(order.astype("<i8").tobytes()).hexdigest()


def schedule(epoch, batch_count):
    order_rng = np.random.default_rng(SEED + epoch)
    modality_rng = np.random.default_rng([SEED, epoch, 1])
    order = order_rng.permutation(batch_count)
    active = np.zeros(batch_count, dtype=bool)
    # The only partial batch is always pure 2D. Select exactly half the full batches.
    active[modality_rng.permutation(batch_count - 1)[:(batch_count - 1) // 2]] = True
    return order, active


def centered_noise(pos, real, generator):
    noise = torch.randn(pos.shape, device=pos.device, generator=generator) * real.unsqueeze(-1)
    center = noise.sum(dim=1, keepdim=True) / real.sum(dim=1)[:, None, None]
    return (noise - center) * real.unsqueeze(-1)


@torch.inference_mode()
def evaluate(model, dev, mean, std):
    predictions = torch.empty(DEV_STOP - DEV_START, device="cuda")
    for batch, index, _ in dev:
        predictions[index] = model(batch) * std + mean
    return predictions.cpu().numpy()


def save_predictions(path, values):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.save(stream, values, allow_pickle=False)
    tmp.replace(path)


def objective(model, head, batch, geometry, target, noise_rng):
    if geometry is None or head is None:
        gap = F.l1_loss(model(batch, geometry), target)
        zero = gap.new_zeros(())
        return gap, (gap.detach(), zero, zero, gap.detach())
    pos, pairs = geometry
    real = batch.execution_layout["mask"]
    noise = centered_noise(pos, real, noise_rng)
    prediction, correction = model(batch, (pos + SIGMA * noise, pairs), head)
    gap = F.l1_loss(prediction, target)
    squared = ((correction - noise).square() * real.unsqueeze(-1)).sum()
    count = real.sum() * 3
    coord = squared / count
    loss = gap + WEIGHT * coord
    return loss, (gap.detach(), squared.detach(), count, loss.detach())


def run_arm(args, train, dev, truth, mean, std, dataset_id):
    arm = args.arm
    output = args.output / arm
    output.mkdir(parents=True, exist_ok=args.resume)
    torch.manual_seed(SEED)
    model = JointModel()
    initial = digest(model)
    if args.initialization_sha256 is not None and initial != args.initialization_sha256:
        raise ValueError("Worker initialization differs from the paired launch")
    model.cuda()
    head = None
    if arm == ARMS[1]:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(SEED + 1)
            head = PositionHead(256, model.backbone.pair_channels).cuda()
    params = tuple(model.parameters()) + (() if head is None else tuple(head.parameters()))
    opt = torch.optim.AdamW(params, lr=0.001, weight_decay=0.05, fused=True)
    ema = BoundForeachEMA(model, 0.999)
    view = ReusedWeightView()
    best, best_pass, logs = float("inf"), None, []
    latest = output / "latest_training.pt"
    if args.resume and latest.is_file():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if (state["arm"], state["initialization_sha256"], state["dataset"]) != (arm, initial, dataset_id):
            raise ValueError("Resume arm, initialization or dataset identity differs")
        model.load_state_dict(state["live"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        if head is not None:
            head.load_state_dict(state["head"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        best, best_pass, logs = state["best"], state["best_pass"], state["logs"]
        del state
    passes = 2 if args.smoke else PASSES
    torch.cuda.reset_peak_memory_stats()
    reload_equal = False
    for epoch in range(len(logs), passes):
        started = time.monotonic()
        model.train()
        order, active = schedule(epoch, len(train))
        noise_rng = torch.Generator(device="cuda").manual_seed(SEED + 10_000 + epoch)
        lr = SCHEDULE.pre_update_lr(epoch, 0.001)
        opt.param_groups[0]["lr"] = lr
        totals = torch.zeros(4, device="cuda")
        active_rows = 0
        print(f"{arm} pass {epoch + 1}/{passes} starting on {torch.cuda.get_device_name()} "
              f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}, init={initial})", flush=True)
        for step, i in enumerate(order, 1):
            batch, _, geometry = train[i]
            geometry = geometry if active[i] else None
            count = batch.num_graphs
            active_rows += count if active[i] else 0
            target = (batch.y.view(-1) - mean) / std
            _, (gap, square, atoms3, loss) = optimizer_update(
                model, opt, lambda: objective(model, head, batch, geometry, target, noise_rng),
                clip_norm=1.0, check_finite=args.smoke or step % 50 == 1, ema=ema,
                clip_parameters=params, label=arm)
            totals[0].add_(gap * count)
            totals[1].add_(square)
            totals[2].add_(atoms3)
            totals[3].add_(loss * count)
            if step == 1 or step % 100 == 0:
                print(f"{arm} pass {epoch + 1}/{passes} update {step}/{len(train)}", flush=True)
        torch.cuda.synchronize()
        train_seconds = time.monotonic() - started
        model.eval()
        torch.use_deterministic_algorithms(True)
        with view.use(model, ema, "ema"):
            prediction = evaluate(model, dev, mean, std)
            mae = float(np.mean(np.abs(prediction.astype(np.float64) - truth)))
            if not np.isfinite(mae):
                raise ValueError("Non-finite pure-2D development MAE")
            checkpoint = dict(model=model.backbone.state_dict(), mean_eV=mean, std_eV=std,
                              pass_index=epoch + 1, architecture=ARCHITECTURE)
            if args.smoke and epoch == 0:
                clean = backbone().cuda().eval()
                clean.load_state_dict(checkpoint["model"], strict=True)
                with torch.inference_mode():
                    first = dev[0][0]
                    reload_equal = torch.equal(model(first, head=head), prepared_forward(clean, first))
                if not reload_equal:
                    raise ValueError("Discarding the head changed pure-2D predictions")
                del clean
            if mae < best:
                best, best_pass = mae, epoch + 1
                atomic_torch_save(checkpoint, output / "best_model.pt")
                save_predictions(output / "dev_preds_best.npy", prediction)
            if epoch + 1 == passes:
                atomic_torch_save(checkpoint, output / "final_ema.pt")
                save_predictions(output / f"dev_preds_pass{passes}.npy", prediction)
        torch.use_deterministic_algorithms(False)
        gap, square, atoms3, loss = totals.tolist()
        row = dict(arm=arm, pass_index=epoch + 1, lr=lr, train_rows=TRAIN_ROWS,
                   pure_2d_rows=TRAIN_ROWS - active_rows, joint_rows=active_rows, joint_batches=int(active.sum()),
                   batch_modality_sha256=hashlib.sha256(order.astype("<i8").tobytes() + active.tobytes()).hexdigest(),
                   normalized_gap_l1=gap / TRAIN_ROWS, coordinate_mse=square / atoms3 if atoms3 else None,
                   total_loss=loss / TRAIN_ROWS, dev_mae_eV=mae, train_seconds=train_seconds,
                   wall_seconds=time.monotonic() - started)
        logs.append(row)
        print(json.dumps(row), flush=True)
        if not args.smoke:
            atomic_torch_save(dict(arm=arm, initialization_sha256=initial, dataset=dataset_id,
                live=model.state_dict(), ema=ema.state_dict(), optimizer=opt.state_dict(),
                cuda_rng=torch.cuda.get_rng_state(), head=None if head is None else head.state_dict(),
                best=best, best_pass=best_pass, logs=logs), latest)
    result = dict(arm=arm, initialization_sha256=initial, dataset=dataset_id, best_pass=best_pass,
                  best_mae_eV=best, passes=logs, peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  finite_gradients_all_updates=args.smoke, pure_2d_reload_bitwise=args.smoke and reload_equal,
                  device=torch.cuda.get_device_name(), precision="FP32")
    atomic_json_write(result, output / "summary.json")


def finalize(output, truth):
    runs = {arm: json.loads((output / arm / "summary.json").read_bytes()) for arm in ARMS}
    control, denoise = (runs[arm] for arm in ARMS)
    order_keys = ("pass_index", "batch_modality_sha256", "train_rows", "joint_rows", "pure_2d_rows")
    for key in ("initialization_sha256", "dataset"):
        if control[key] != denoise[key]:
            raise ValueError(f"Paired worker identity differs: {key}")
    identity = lambda rows: [tuple(row[k] for k in order_keys) for row in rows]
    if identity(control["passes"]) != identity(denoise["passes"]):
        raise ValueError("Paired batch order, coverage or modality differs")
    endpoint = len(control["passes"])
    errors = []
    for arm in ARMS:
        pred = np.load(output / arm / f"dev_preds_pass{endpoint}.npy", allow_pickle=False)
        if pred.shape != truth.shape or not np.isfinite(pred).all():
            raise ValueError(f"Invalid pure-2D prediction array for {arm}")
        errors.append(np.abs(pred.astype(np.float64) - truth))
    bootstrap = paired_bootstrap_mean(errors[1] - errors[0], n_bootstrap=10_000, seed=SEED)
    atomic_json_write(dict(pass_index=endpoint, dev_rows=[DEV_START, DEV_STOP],
        control_mae_eV=float(errors[0].mean()), denoise_mae_eV=float(errors[1].mean()),
        delta_mae_eV=bootstrap["delta"], ci95_eV=bootstrap["ci95"], bootstrap_draws=bootstrap["n_bootstrap"],
        supported=bootstrap["ci95"][1] < 0), output / "decision.json")
    atomic_json_write(runs, output / "summary.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "dev", "coords", "output"):
        parser.add_argument("--" + name, required=name in {"dev", "output"}, type=Path)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--coord-sha256")
    parser.add_argument("--initialization-sha256")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--finalize-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("MOLGAP_TORCH_THREADS", "4")))
    development = load_graphs(args.dev, DEV, DEV_START, DEV_STOP)
    truth = np.array([float(g.y) for g in development], dtype=np.float64)
    if args.finalize_only:
        finalize(args.output, truth)
        return
    if not (args.train and args.coords and args.arm):
        parser.error("Workers require --train, --coords and --arm")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.smoke and torch.cuda.get_device_name() != "NVIDIA GeForce RTX 5060":
        raise ValueError("The FP32 smoke requires the RTX 5060")
    if not args.smoke and (torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "Tesla T4"
                           or os.environ.get("CUDA_VISIBLE_DEVICES") != str(ARMS.index(args.arm))):
        raise ValueError(f"{args.arm} is missing its assigned T4 device")
    training = load_graphs(args.train, TRAIN, 0, TRAIN_ROWS)
    labels = np.array([float(g.y) for g in training], dtype=np.float64)
    ptr, pos, coord_sha = load_coordinates(args.coords, training, args.coord_sha256)
    train, order_sha = resident_batches(training, (ptr, pos))
    del training, ptr, pos
    dev, _ = resident_batches(development)
    del development
    print(f"{args.arm} resident batches train={len(train)} dev={len(dev)}", flush=True)
    run_arm(args, train, dev, truth, float(labels.mean()), float(labels.std()), dict(
        coordinate_sha256=coord_sha, batch_membership_sha256=order_sha))


if __name__ == "__main__":
    main()
