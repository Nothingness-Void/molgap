"""Run the frozen S1 recipe with a VRAM topology store and a train-only DFT sidecar."""
import argparse
import hashlib
import json
import signal
import time
from dataclasses import replace
from pathlib import Path

import torch

from molgap.family_training_kernel import load_family_model, make_family_optimizer
from molgap.family_training_runner import build_screen_recipe
from molgap.gptrans_execution_backend import prepared_forward
from molgap.gptrans_execution_hotpath import BoundForeachEMA
from molgap.training_reproducibility import atomic_json, atomic_torch_save
from platforms.colab.pcqm_k1_b1024_production.train_full_b1024 import (
    GPTRANS_INIT_SHA, MANIFEST_SHA, MINUS_TAIL_STATS, SHARD_ROWS, VRAMGraphStore,
    configure_a100_fast_mode, make_recipe,
)
from platforms.local.pcqm_dft_geometry_sidecar import (
    SHARD_FORMAT, SIDECAR_FORMAT, sha256_file,
)

from experiments.pcqm_gptrans_p1_full_20261201 import p1

ROWS, BATCH, PASSES, SEED = 3_250_000, 1024, 60, 42
SDF_SHA = "8690db7b573405e3dbd617482fe10092e18be2b86e4d8500c3892d301dd5817c"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def topology_records(path, count):
    records = read_json(path)["assets"]["topology"]
    if len(records) != count:
        raise ValueError("Expected only the authorized topology shards")
    for k, record in enumerate(records):
        start = k * SHARD_ROWS
        if (record["role"], record["file"], record["source_idx_min"], record["source_idx_max"],
                record["rows"]) != ("train", f"store/topology/train/train_shard_{k:04d}.pt",
                                    start, start + SHARD_ROWS - 1, SHARD_ROWS):
            raise ValueError(f"Topology shard {k} is outside the ordered train role")
    return records


def prepare_topology(parent_manifest, output):
    if sha256_file(parent_manifest) != MANIFEST_SHA:
        raise ValueError("Topology parent manifest must match the full minus-tail GPT-T source")
    records = [r for r in read_json(parent_manifest)["assets"]["topology"] if r["role"] == "train"]
    atomic_json(output, {"assets": {"topology": records[:ROWS // SHARD_ROWS]}})
    topology_records(output, ROWS // SHARD_ROWS)


class DFTStore(VRAMGraphStore):
    def __init__(self, data, sidecar, device, count):
        topology = data / "ogb-train-full/manifest.json"
        records = topology_records(topology, count)
        rows = count * SHARD_ROWS
        manifest_path = sidecar / "manifest.json"
        manifest = read_json(manifest_path)
        if (manifest["format"] != SIDECAR_FORMAT or manifest["status"] != "complete"
                or manifest["source"]["archive_sha256"] != SDF_SHA
                or manifest["rows"] != {"source_idx_start": 0, "source_idx_stop": rows, "rows": rows}
                or len(manifest["shards"]) != count
                or [(x["file"], x["sha256"]) for x in manifest["topology"]]
                != [(x["file"], x["sha256"]) for x in records]):
            raise ValueError("DFT sidecar does not bind the authorized topology and SDF")
        # Validate shard row identities before using the parent's preallocated device layout.
        for k, record in enumerate(records):
            path = topology.parent / record["file"]
            graph, _ = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            start = k * SHARD_ROWS
            if not torch.equal(graph.source_idx.view(-1), torch.arange(start, start + SHARD_ROWS)):
                raise ValueError(f"Invalid training row order at {path}")
        super().__init__(data, need_rwse=False, device=device)
        self.positions = torch.empty((self.num_nodes, 3), device=self.device, dtype=torch.float32)
        self.valid = torch.empty(rows, device=self.device, dtype=torch.bool)
        for k, record in enumerate(manifest["shards"]):
            start, stop = k * SHARD_ROWS, (k + 1) * SHARD_ROWS
            if (record["file"], record["source_idx_start"], record["source_idx_stop"]) != (
                f"shard_{k:04d}.pt", start, stop
            ):
                raise ValueError(f"Invalid DFT sidecar coverage at shard {k}")
            path = sidecar / record["file"]
            if sha256_file(path) != record["sha256"]:
                raise ValueError(f"DFT shard digest mismatch at {path}")
            shard = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            first, last = int(self.node_ptr_cpu[start]), int(self.node_ptr_cpu[stop])
            if (shard["format"] != SHARD_FORMAT
                    or not torch.equal(shard["source_idx"].view(-1), torch.arange(start, stop))
                    or not torch.equal(shard["atom_offsets"], self.node_ptr_cpu[start:stop + 1] - first)
                    or shard["pos"].shape != (last - first, 3)
                    or shard["valid"].shape != (SHARD_ROWS,)
                    or not torch.isfinite(shard["pos"]).all()):
                raise ValueError(f"DFT shard atom order or shape mismatch at {path}")
            self.positions[first:last].copy_(shard["pos"])
            self.valid[start:stop].copy_(shard["valid"])
        self.identity = {"sidecar_sha256": sha256_file(manifest_path), "topology_sha256": sha256_file(topology)}

    def training_batch(self, rows, device_rows, arange):
        batch = self.build_batch(rows, device_rows, arange, "gptrans_t")
        layout = batch.execution_layout
        local = layout["flat_index"] % layout["max_nodes"]
        flat = self.node_ptr_gpu[device_rows][batch.batch] + local
        return batch, self.positions[flat], self.valid[device_rows]


def train(store, initial_state, output, *, batch_size=BATCH, passes=PASSES, wall_seconds=0, stop=lambda: False):
    configure_a100_fast_mode(SEED)
    steps_per_pass = store.num_graphs // batch_size
    base, _ = make_recipe("gptrans_pairnorm", total_rows=store.num_graphs,
                          gptrans_stats=MINUS_TAIL_STATS, gptrans_lr_mult=(BATCH / 128) ** 0.5)
    # The stock reader accepts B128. This companion recipe only reconstructs the 2D model.
    base = replace(base, torch_version=torch.__version__.split("+")[0])
    readout = build_screen_recipe(base.mode, configuration=base, family=("gptrans_t", "2"),
                                  train_role_identity=store.identity["topology_sha256"])
    model, _ = load_family_model(base, initial_state)
    backbone_keys = tuple(model.state_dict())
    addon = p1.mount(model, SEED)
    model.to(store.device).train()
    optimizer = make_family_optimizer(base, model.parameters())
    decay = 0.999 ** (BATCH // 128)
    ema = BoundForeachEMA(model, base.ema_decay)
    ema.decay = decay  # same per-update rescaling as the full B1024 reference
    output.mkdir(parents=True, exist_ok=True)
    identity = dict(store.identity, seed=SEED, rows=store.num_graphs, batch_size=batch_size,
                    passes=passes, device=store.device.type, precision="tf32",
                    initialization_sha256=GPTRANS_INIT_SHA, ema_decay=decay,
                    torch_version=str(torch.__version__),
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes() + Path(p1.__file__).read_bytes()).hexdigest())
    atomic_json(output / "readout_recipe.json", readout)
    last = output / "last_checkpoint.pt"
    start = 0
    if last.is_file():
        saved = torch.load(last, weights_only=True, map_location="cpu")
        if saved["identity"] != identity:
            raise ValueError("Checkpoint training identity changed")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        ema.load_state_dict(saved["ema"])
        torch.set_rng_state(saved["rng_cpu"])
        if store.device.type == "cuda":
            torch.cuda.set_rng_state(saved["rng_cuda"], store.device)
        start = saved["completed_passes"]
        del saved
    arange = torch.arange(batch_size, device=store.device)
    parameters = tuple(model.parameters())
    t0 = time.perf_counter()
    for pass_idx in range(start, passes):
        if stop() or (wall_seconds and time.perf_counter() - t0 >= wall_seconds):
            return False
        pass_start = time.perf_counter()
        order = torch.randperm(store.num_graphs, generator=torch.Generator().manual_seed(SEED + pass_idx))
        device_order = order.to(store.device)
        lr = base.schedule.pre_update_lr(pass_idx, base.learning_rate)
        for group in optimizer.param_groups:
            group["lr"] = lr
        absolute = torch.zeros((), device=store.device)
        for step in range(steps_per_pass):
            if stop() or (wall_seconds and time.perf_counter() - t0 >= wall_seconds):
                return False  # last complete pass owns the resume point
            part = slice(step * batch_size, (step + 1) * batch_size)
            rows = order[part]
            batch, positions, valid = store.training_batch(rows, device_order[part], arange)
            optimizer.zero_grad(set_to_none=True)
            loss, (gap, _) = p1.objective(model, addon, batch, rows, positions, valid,
                                          prepared_forward, base)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, base.gradient_clip, foreach=True,
                                           error_if_nonfinite=step < 5 or step % base.finite_check_every == 0)
            optimizer.step()
            ema.update(model)
            absolute += gap
        mae = float(absolute) * base.target_std_eV / (steps_per_pass * batch_size)
        if not torch.isfinite(torch.tensor(mae)):
            raise ValueError("Nonfinite training Gap MAE")
        completed = pass_idx + 1
        step = completed * steps_per_pass
        atomic_torch_save(last, {"identity": identity, "completed_passes": completed,
                                 "model": model.state_dict(), "ema": ema.state_dict(),
                                 "optimizer": optimizer.state_dict(), "rng_cpu": torch.get_rng_state(),
                                 "rng_cuda": torch.cuda.get_rng_state(store.device)
                                 if store.device.type == "cuda" else None})
        elapsed = time.perf_counter() - pass_start
        record = {"epoch": completed, "step": step, "lr": lr, "train_mae_eV": mae,
                  "elapsed_s": time.perf_counter() - t0, "pass_wall_seconds": elapsed,
                  "eta_seconds": elapsed * (passes - completed)}
        with (output / "train_log.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
    weights = ema.state_dict()
    atomic_torch_save(output / "selected_model.pt",
                      {"model": {k: weights[k] for k in backbone_keys}, "weights": "ema",
                       "epoch": passes, "optimizer_step": passes * steps_per_pass})
    atomic_json(output / "completion_manifest.json",
                {"status": "COMPLETE", "completed_passes": passes, "identity": identity,
                 "selected_sha256": sha256_file(output / "selected_model.pt")})
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare-topology")
    prep.add_argument("manifest", type=Path)
    prep.add_argument("output", type=Path)
    run = sub.add_parser("train")
    for field in ("data", "sidecar", "initial-state", "output"):
        run.add_argument(f"--{field}", type=Path, required=True)
    run.add_argument("--wall-seconds", type=float, required=True)
    args = parser.parse_args()
    if args.command == "prepare-topology":
        prepare_topology(args.manifest, args.output)
        return 0
    if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name():
        raise SystemExit("S1 requires the scheduled NVIDIA A100")
    stopping = False

    def request_stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    store = DFTStore(args.data, args.sidecar, "cuda", ROWS // SHARD_ROWS)
    return 0 if train(store, args.initial_state, args.output, wall_seconds=args.wall_seconds,
                      stop=lambda: stopping) else 2


if __name__ == "__main__":
    raise SystemExit(main())
