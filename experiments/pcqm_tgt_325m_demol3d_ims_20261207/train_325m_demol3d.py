"""Train DeMol3D D3_full on the aligned PCQM training prefix."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import signal
import time

import numpy as np
import torch
from torch.nn import functional as F

from demol3d import DeMol3D
from m1_models import TGTNet, weight_hash
from molgap import demol_cin, gptrans, gptrans_execution_backend
from molgap.gptrans_execution_hotpath import BoundForeachEMA
from molgap.training_reproducibility import assert_finite_state_dict, atomic_json, atomic_torch_save, sha256_file
from noise import noisy_distances
from packed_cells import Packed325MCells, TrainingStore
from packed_store import Packed325MStore, ROWS
from run_support import ims_path, lock_output, peak_host_bytes
from sidecar import BIN_CENTERS, dense_positions, true_bins

HERE = Path(__file__).resolve().parent
ARM = "D3_full"
STAGES = ("stage2", "stage3")
ARTIFACTS = ("final_ema.pt", "selected_model.pt", "run_provenance.json", "in_sample_sanity.json")


def configure_precision(tf32):
    torch.set_float32_matmul_precision("high" if tf32 else "highest")
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.backends.cudnn.benchmark = False


def lr_at(cfg, epoch):
    warmup = cfg["warmup_passes"]
    if epoch < warmup:
        return cfg["lr"] * (epoch + 1) / warmup
    progress = (epoch - warmup) / max(1, cfg["passes"] - warmup - 1)
    return cfg["min_lr"] + 0.5 * (cfg["lr"] - cfg["min_lr"]) * (1 + math.cos(math.pi * progress))


def rng_digests(cpu, cuda):
    return {name: hashlib.sha256(state.numpy().tobytes()).hexdigest()
            for name, state in (("cpu", cpu), ("cuda", cuda))}


def symmetric_distances(values, mask, indices):
    graph, i, j = indices
    distance = values.new_zeros((*mask.shape, mask.shape[1]))
    distance[graph, i, j] = values
    distance[graph, j, i] = values
    return distance


@torch.no_grad()
def m1_distances(m1, batch, centers, *, sample):
    m1.train(sample)
    _, pair = m1(batch)
    logits = m1.logits(pair, *batch.pairs)
    if sample and logits.shape[0]:
        bins = torch.distributions.Categorical(logits=logits, validate_args=False).sample()
    else:
        bins = logits.argmax(-1)
    return symmetric_distances(centers[bins], batch.execution_layout["mask"], batch.pairs)


def loss_terms(model, m1, batch, cfg, noise_rng, step, centers):
    mask = batch.execution_layout["mask"]
    valid = batch.valid_mol
    dense = dense_positions(batch).masked_fill(~valid[:, None, None], 0)
    if m1 is None:
        noise_rng.manual_seed(cfg["seed"] * 1_000_003 + step)
        distance = noisy_distances(dense, mask.float(), cfg["noise_sigma"], noise_rng,
                                   nu=cfg["noise_nu"], normalize=cfg["noise_normalize"])
        distance = distance.masked_fill(~valid[:, None, None], 0)
    else:
        distance = m1_distances(m1, batch, centers, sample=cfg["train_dist_mode"] == "sample")
    gap, atoms = model(batch, distance)
    mean, std = cfg["norm"]
    err = (gap - (batch.y - mean) / std).abs()
    gap_l1 = err.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)

    graph, i, j = batch.pairs
    _, bins = true_bins(batch, graph, i, j, dense=dense)
    ce = F.cross_entropy(model.logits(atoms, graph, i, j), bins, reduction="none")
    per_molecule = ce.new_zeros(batch.num_graphs).index_add_(0, graph, ce)
    scored = valid & (batch.pair_counts > 0)
    denoise = (per_molecule / batch.pair_counts.clamp_min(1)).masked_fill(~scored, 0).sum()
    return gap_l1, denoise / scored.sum().clamp_min(1)


def assert_frozen(m1, initial_hash):
    if weight_hash(m1) != initial_hash or any(p.requires_grad or p.grad is not None for p in m1.parameters()):
        raise RuntimeError("Frozen M1 weights or gradients changed")
    return True


@torch.no_grad()
def sanity(model, m1, store, cfg, centers, stop):
    configure_precision(False)
    model.eval()
    count = cfg["sanity_rows"]
    rows = np.random.default_rng(0).choice(store.num_graphs, count, replace=False)
    sizes = np.diff(store.node_ptr_cpu.numpy())
    rows = torch.from_numpy(rows[np.argsort(sizes[rows], kind="stable")])
    rows_gpu = rows.to(store.device)
    batch_size = min(cfg["batch_size"], 128)
    arange = torch.arange(batch_size, device=store.device)
    generator = torch.Generator(device=store.device).manual_seed(0)
    totals = torch.zeros(6, dtype=torch.float64, device=store.device)
    mean, std = cfg["norm"]
    for start in range(0, count, batch_size):
        if stop():
            return None
        part = slice(start, start + batch_size)
        batch = store.build_batch(rows[part], rows_gpu[part], arange)
        valid = batch.valid_mol
        dense = dense_positions(batch).masked_fill(~valid[:, None, None], 0)
        clean = torch.cdist(dense, dense)
        graph = batch.pairs[0]
        values = clean[batch.pairs]
        order = (graph.double() + torch.rand(graph.shape, dtype=torch.float64, device=store.device,
                                            generator=generator)).argsort()
        shuffled = symmetric_distances(values[order], batch.execution_layout["mask"], batch.pairs)
        for index, distance in enumerate((clean, torch.zeros_like(clean), shuffled)):
            gap, _ = model(batch, distance)
            totals[index] += (gap * std + mean - batch.y).abs().masked_fill(~valid, 0).sum(dtype=torch.float64)
        totals[3] += valid.sum()
        if m1 is not None:
            gap, _ = model(batch, m1_distances(m1, batch, centers, sample=False))
            totals[4] += (gap * std + mean - batch.y).abs().sum(dtype=torch.float64)
            totals[5] += batch.num_graphs
    clean, zero, shuffled, scored, k1, k1_rows = totals.tolist()
    if not scored or not all(map(math.isfinite, (clean, zero, shuffled, k1))):
        raise ValueError("Strict FP32 sanity has no valid DFT rows or produced non-finite metrics")
    clean, zero, shuffled = (1000 * value / scored for value in (clean, zero, shuffled))
    result = dict(scope="in_sample_train_sanity_only", rows=count, scored_rows=int(scored), tf32=False,
                  clean_dft_mae_meV=clean, zero_distance_mae_meV=zero, shuffled_distance_mae_meV=shuffled,
                  usage_margin_meV=min(zero, shuffled) - clean)
    if m1 is not None:
        result["m1_argmax_mae_meV"] = 1000 * k1 / k1_rows
    return result


def stage2_parent(path, expected_sha, identity):
    accepted = json.loads(ims_path(path.with_name("completion_manifest.json")).read_bytes())
    trial = accepted["identity"]
    if (accepted["status"] != "COMPLETE" or trial["stage"] != "stage2" or trial["arm"] != ARM
            or accepted["artifacts"]["final_ema.pt"] != expected_sha
            or any(trial[k] != identity[k] for k in ("store_sha256", "cells_sha256", "rehearsal"))
            or any(trial["config"][k] != identity["config"][k] for k in ("norm", "rows"))):
        raise ValueError("Stage 3 requires accepted Stage 2 EMA for the same training prefix")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["identity"] != trial or saved["weights"] != "ema":
        raise ValueError("Stage 2 EMA does not match its completion manifest")
    return saved["model"]


def memory_metrics(device):
    return dict(peak_vram_allocated_bytes=torch.cuda.max_memory_allocated(device),
                peak_vram_reserved_bytes=torch.cuda.max_memory_reserved(device),
                peak_host_bytes=peak_host_bytes())


def train(args, cfg, store, stop):
    stage, output = args.stage, args.output

    def artifact(name):
        return ims_path(output / name, output=True)

    m1_digest = sha256_file(args.m1) if args.m1 else None
    if args.m1 and m1_digest != store.topology.manifest["m1_final_ema_sha256"]:
        raise ValueError("Frozen M1 file SHA-256 mismatch")
    code = [HERE / name for name in ("train_325m_demol3d.py", "train_config.json", "packed_cells.py",
                                   "packed_store.py", "demol3d.py", "m1_models.py", "noise.py",
                                   "sidecar.py", "run_support.py")]
    code += [Path(module.__file__) for module in (demol_cin, gptrans, gptrans_execution_backend)]
    identity = dict(stage=stage, arm=ARM, config=cfg, rehearsal=args.rehearsal,
                    store_sha256=store.topology.store_sha256, cells_sha256=store.cells.sha256,
                    m1_checkpoint_sha256=m1_digest, m2_checkpoint_sha256=sha256_file(args.m2) if args.m2 else None,
                    source_sha256={path.name: sha256_file(ims_path(path)) for path in code})
    marker, last, progress = map(artifact, ("completion_manifest.json", "last_checkpoint.pt", "training_progress.json"))
    if marker.is_file():
        completed = json.loads(marker.read_bytes())
        if (completed["status"] != "COMPLETE" or completed["identity"] != identity
                or completed["last_checkpoint_sha256"] != sha256_file(last)
                or completed["artifacts"] != {name: sha256_file(artifact(name)) for name in ARTIFACTS}):
            raise ValueError("Completed training identity or artifact digest changed")
        print(json.dumps(dict(status="already_complete", completed_passes=completed["completed_passes"])), flush=True)
        return 0

    configure_precision(cfg["tf32"])
    torch.manual_seed(cfg["seed"])
    model = DeMol3D(use_through_space=True).to(store.device)
    m1 = initial_hash = None
    if args.m1:
        m1 = TGTNet("m1").to(store.device).requires_grad_(False)
        m1.load_state_dict(torch.load(args.m1, map_location="cpu", weights_only=True)["model"], strict=True)
        initial_hash = weight_hash(m1)
        model.load_state_dict(stage2_parent(args.m2, identity["m2_checkpoint_sha256"], identity), strict=True)

    centers = BIN_CENTERS.to(store.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], fused=True)
    ema = BoundForeachEMA(model, 0.999)
    ema.decay = cfg["ema_decay"]
    noise_rng = torch.Generator(device=store.device)
    completed, records = 0, []
    if last.is_file():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if saved["identity"] != identity or saved["m1_weight_sha256"] != initial_hash:
            raise ValueError("Checkpoint training identity changed")
        completed, records = saved["completed_passes"], saved["pass_records"]
        if not 1 <= completed <= cfg["passes"] or len(records) != completed:
            raise ValueError("Checkpoint is missing a completed pass")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        ema.load_state_dict(saved["ema"])
        torch.set_rng_state(saved["rng_cpu"])
        torch.cuda.set_rng_state(saved["rng_cuda"], store.device)
        if rng_digests(torch.get_rng_state(), torch.cuda.get_rng_state(store.device)) != records[-1]["rng_sha256"]:
            raise ValueError("Checkpoint RNG restore mismatch")
        del saved
        resumed = dict(status="resumed", **records[-1])
        atomic_json(progress, resumed)
        print(json.dumps(resumed, allow_nan=False), flush=True)

    def pause():
        boundary = records[-1] if records else dict(completed_passes=0, optimizer_steps=0)
        paused = dict(status="paused", **boundary)
        paused.update(memory_metrics(store.device))
        atomic_json(progress, paused)
        print(json.dumps(paused, allow_nan=False), flush=True)
        return 2

    if stop() or (args.stop_after_pass is not None and completed >= args.stop_after_pass):
        return pause()
    sizes = np.diff(store.node_ptr_cpu.numpy())
    shape_order = np.random.default_rng(cfg["seed"]).permutation(store.num_graphs)
    shape_order = torch.from_numpy(shape_order[np.argsort(sizes[shape_order], kind="stable")])
    shape_order_gpu = shape_order.to(store.device)
    batch_size = cfg["batch_size"]
    steps = math.ceil(store.num_graphs / batch_size)
    arange = torch.arange(batch_size, device=store.device)
    for epoch in range(completed, cfg["passes"]):
        started = time.perf_counter()
        lr = lr_at(cfg, epoch)
        optimizer.param_groups[0]["lr"] = lr
        totals = torch.zeros(4, device=store.device, dtype=torch.float64)
        model.train()
        order = np.random.default_rng(cfg["seed"] + epoch).permutation(steps)
        for index, part in enumerate(order):
            if stop():
                return pause()
            sl = slice(part * batch_size, (part + 1) * batch_size)
            batch = store.build_batch(shape_order[sl], shape_order_gpu[sl], arange)
            optimizer.zero_grad(set_to_none=True)
            gap, denoise = loss_terms(model, m1, batch, cfg, noise_rng, epoch * steps + index, centers)
            loss = gap + cfg["lambda_denoise"] * denoise
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(tuple(model.parameters()), cfg["clip"], foreach=True)
            torch._assert_async(torch.isfinite(torch.stack((loss.detach(), grad))).all(),
                                f"Non-finite loss/gradient at pass {epoch + 1}, step {index + 1}")
            optimizer.step()
            ema.update(model)
            totals += torch.stack((loss.detach(), gap.detach(), denoise.detach(), grad)) * batch.num_graphs
            del batch, loss, gap, denoise, grad
            if (index + 1) % 500 == 0:
                print(json.dumps(dict(status="step", pass_number=epoch + 1, step=index + 1,
                                      steps_per_pass=steps, optimizer_steps=epoch * steps + index + 1)), flush=True)

        completed = epoch + 1
        train_loss, gap_l1, denoise_ce, grad_norm = (totals / store.num_graphs).tolist()
        assert_finite_state_dict(model.state_dict(), label="model")
        assert_finite_state_dict(ema.state_dict(), label="EMA")
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state(store.device)
        record = dict(completed_passes=completed, optimizer_steps=completed * steps, rows=store.num_graphs, lr=lr,
                      train_loss=train_loss, gap_l1=gap_l1, denoise_ce=denoise_ce, grad_norm=grad_norm,
                      pass_wall_seconds=time.perf_counter() - started, rng_sha256=rng_digests(cpu_rng, cuda_rng),
                      **memory_metrics(store.device))
        if m1 is not None:
            record["m1_unchanged"] = assert_frozen(m1, initial_hash)
        records.append(record)
        atomic_torch_save(last, dict(identity=identity, completed_passes=completed, model=model.state_dict(),
                                     ema=ema.state_dict(), optimizer=optimizer.state_dict(), pass_records=records,
                                     rng_cpu=cpu_rng, rng_cuda=cuda_rng, m1_weight_sha256=initial_hash))
        atomic_json(progress, dict(status="pass_complete", **record))
        print(json.dumps(dict(status="pass_complete", **record), allow_nan=False), flush=True)
        if stop() or completed == args.stop_after_pass:
            return pause()

    weights = ema.state_dict()
    model.load_state_dict(weights, strict=True)
    metrics = sanity(model, m1, store, cfg, centers, stop)
    if metrics is None or stop():
        return pause()
    if m1 is not None:
        metrics["m1_unchanged"] = assert_frozen(m1, initial_hash)
    if stage == "stage2":
        metrics["usage_gate_passed"] = metrics["usage_margin_meV"] >= 5.0
    atomic_json(artifact("in_sample_sanity.json"), metrics)
    export = dict(model=weights, weights="ema", stage=stage, arm=ARM, norm=cfg["norm"], passes=completed,
                  identity=identity)
    for name in ("final_ema.pt", "selected_model.pt"):
        atomic_torch_save(artifact(name), export)
    peaks = memory_metrics(store.device)
    peaks = {key: max([value, *(record[key] for record in records)]) for key, value in peaks.items()}
    atomic_json(artifact("run_provenance.json"),
                dict(identity=identity, source_idx_start=0, source_idx_stop=store.num_graphs,
                     training_passes=records, m1_weight_sha256=initial_hash, torch_version=str(torch.__version__),
                     cuda_version=torch.version.cuda, device=torch.cuda.get_device_name(store.device),
                     resident_topology_bytes=store.topology.device_bytes, resident_cells_bytes=store.cells.device_bytes,
                     **peaks))
    if stage == "stage2" and not metrics["usage_gate_passed"] and not args.rehearsal:
        atomic_json(progress, {**records[-1], **metrics, "status": "usage_gate_failed"})
        raise RuntimeError(f"Stage 2 usage margin {metrics['usage_margin_meV']:.3f} meV is below 5.0 meV")
    manifest = dict(status="COMPLETE", completed_passes=completed, identity=identity,
                    artifacts={name: sha256_file(artifact(name)) for name in ARTIFACTS},
                    last_checkpoint_sha256=sha256_file(last))
    atomic_json(progress, dict(status="complete", **records[-1]))
    atomic_json(marker, manifest)
    print(json.dumps(dict(status="complete", completed_passes=completed, **metrics), allow_nan=False), flush=True)
    return 0


def main(argv=None):
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=STAGES)
    for name in ("store", "manifest", "cells", "cells-manifest", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("m1", "m2"):
        parser.add_argument(f"--{name}", type=Path)
    for name in ("rows", "batch-size", "passes", "stop-after-pass"):
        parser.add_argument(f"--{name}", type=int)
    parser.add_argument("--wall-seconds", type=float)
    parser.add_argument("--rehearsal", action="store_true",
                        help="Run exactly 512 rows for two passes and report the Stage 2 gate without enforcing it")
    args = parser.parse_args(argv)
    if (args.stage == "stage2" and (args.m1 or args.m2)) or (args.stage == "stage3" and not (args.m1 and args.m2)):
        parser.error("Stage 2 uses seeded initialization. Stage 3 requires both --m1 and --m2.")
    cfg = json.loads((HERE / "train_config.json").read_bytes())
    arm = cfg[args.stage]
    for stage in STAGES:
        del cfg[stage]
    cfg.update(arm)
    if args.stage == "stage3" and cfg["train_dist_mode"] != "sample":
        parser.error("Stage 3 requires categorical distance sampling")
    overrides = (args.rows, args.batch_size, args.passes)
    if args.rehearsal:
        if overrides != (512, 64, 2):
            parser.error("--rehearsal requires --rows 512 --batch-size 64 --passes 2")
        cfg.update(rows=512, batch_size=64, passes=2)
    elif any(value is not None for value in overrides) or cfg["rows"] != ROWS:
        parser.error("Production uses the full training configuration")
    cfg["sanity_rows"] = min(10_000, cfg["rows"])
    if args.stop_after_pass is not None and not 1 <= args.stop_after_pass <= cfg["passes"]:
        parser.error("--stop-after-pass must be within the configured pass count")
    if args.wall_seconds is not None and (not math.isfinite(args.wall_seconds) or args.wall_seconds <= 0):
        parser.error("--wall-seconds must be finite and positive")

    stopping = False

    def request_stop(_signal, _frame):
        nonlocal stopping
        stopping = True

    def stop():
        return stopping or (args.wall_seconds is not None and time.perf_counter() - started >= args.wall_seconds)

    signal.signal(signal.SIGTERM, request_stop)
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    for name in ("store", "manifest", "cells", "cells_manifest", "m1", "m2"):
        if value := getattr(args, name):
            setattr(args, name, ims_path(value))
    with lock_output(args.output):
        topology = Packed325MStore(args.store, args.manifest, max_rows=cfg["rows"])
        if topology.manifest["norm_all_ddof1"] != cfg["norm"]:
            raise ValueError("Packed normalization differs from training configuration")
        cells = Packed325MCells(args.cells, args.cells_manifest, topology, rehearsal=args.rehearsal)
        return train(args, cfg, TrainingStore(topology, cells), stop)


if __name__ == "__main__":
    raise SystemExit(main())
