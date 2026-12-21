"""Train the three full-scale GPTrans-T distance arms on the packed training prefix."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "pcqm_tgt_neural_dist_500k_20261204"
sys.path[:0] = [str(HERE), str(REFERENCE)]

from models import DistanceInput, RBF_CENTERS, RBF_MAX, TGTNet, molecule_mean_ce, weight_hash
from noise import noisy_distances
from sidecar import BIN_CENTERS, NBINS, centers_to_distance, dense_positions, pair_index, true_bins

from molgap.gptrans_execution_hotpath import BoundForeachEMA
from molgap.training_reproducibility import (
    assert_finite_state_dict,
    atomic_json,
    atomic_torch_save,
    sha256_file,
)
from packed_store import Packed325MStore, ROWS

ARMS = {"stage2": "M2_sigma015", "stage3_m3": "M3_molmean_s015_sample", "stage3_c1": "C1_exrbf_frozen"}
ARTIFACTS = ("final_ema.pt", "selected_model.pt", "run_provenance.json", "in_sample_sanity.json")
SANITY_SCOPE = "in_sample_train_sanity_only"


class ExpectedRBFDistanceInput(DistanceInput):
    def __init__(self, channels, *, device=None):
        super().__init__(channels)
        self.mlp[0] = nn.Linear(RBF_CENTERS + 2, channels)
        with torch.no_grad():
            self.mlp[0].weight[:, RBF_CENTERS:].zero_()
        self.to(device)
        bins = BIN_CENTERS.to(self.centers.device)
        difference = (bins.clamp(0.0, RBF_MAX)[:, None] - self.centers) / (RBF_MAX / (RBF_CENTERS - 1))
        self.register_buffer("rbf_table", torch.exp(-0.5 * difference.square()), persistent=False)
        self.register_buffer("bin_centers", bins, persistent=False)

    @classmethod
    @torch.no_grad()
    def from_pretrained(cls, original):
        linear = original.mlp[0]
        result = cls(linear.out_features, device=linear.weight.device)
        result.mlp[0].weight[:, :RBF_CENTERS].copy_(linear.weight)
        result.mlp[0].bias.copy_(linear.bias)
        result.mlp[2].load_state_dict(original.mlp[2].state_dict())
        return result

    def features(self, probs):
        with torch.autocast(probs.device.type, enabled=False):
            expected_rbf = probs @ self.rbf_table
            entropy = -(probs * probs.clamp_min(1e-12).log()).sum(-1, keepdim=True) / math.log(NBINS)
            mean = (probs * self.bin_centers).sum(-1, keepdim=True)
            variance = (probs * (self.bin_centers - mean).square()).sum(-1, keepdim=True)
            std = variance.clamp_min(1e-12).sqrt() / 2.0
        return torch.cat((expected_rbf, entropy, std), dim=-1)

    def forward(self, probs, mask, indices):
        graph, i, j = indices
        encoded = self.mlp(self.features(probs))
        delta = encoded.new_zeros((*mask.shape, mask.shape[1], encoded.shape[-1]))
        delta[graph, i, j] = delta[graph, j, i] = encoded
        return delta.permute(0, 3, 1, 2)


def configure_precision(tf32):
    torch.set_float32_matmul_precision("high" if tf32 else "highest")
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.backends.cudnn.benchmark = tf32


def lr_at(cfg, epoch):
    warmup = cfg["warmup_passes"]
    if epoch < warmup:
        return cfg["lr"] * (epoch + 1) / warmup
    progress = (epoch - warmup) / max(1, cfg["passes"] - warmup - 1)
    return cfg["min_lr"] + 0.5 * (cfg["lr"] - cfg["min_lr"]) * (1 + math.cos(math.pi * progress))


def rng_digests(cpu, cuda):
    return {key: hashlib.sha256(value.numpy().tobytes()).hexdigest()
            for key, value in (("cpu", cpu), ("cuda", cuda))}


def make_batch(store, rows, arange, *, include_geometry=True):
    ids = torch.from_numpy(rows)
    return store.build_batch(ids, ids.to(store.device, non_blocking=True), arange,
                             include_geometry=include_geometry)


@torch.no_grad()
def m1_logits(m1, batch, indices):
    _, pair = m1(batch)
    return m1.logits(pair, *indices)


def symmetric_distances(values, mask, indices):
    graph, i, j = indices
    distances = values.new_zeros((*mask.shape, mask.shape[1]))
    distances[graph, i, j] = distances[graph, j, i] = values
    return distances


def distribution_delta(model, stage, logits, mask, indices, *, deterministic=False, quantile=None):
    if stage == "stage3_c1":
        return model.dist_in(logits.softmax(-1), mask, indices)
    if deterministic or logits.shape[0] == 0:
        bins = logits.argmax(-1)
    elif quantile is None:
        # Match FrozenSampler's categorical draw without a GPU-side validation sync.
        bins = torch.distributions.Categorical(logits=logits, validate_args=False).sample()
    else:
        cdf = logits.softmax(-1).cumsum(-1)
        cdf[:, -1] = 1.0
        bins = torch.searchsorted(cdf, quantile.contiguous(), right=True).squeeze(-1).clamp_max(NBINS - 1)
    distances = symmetric_distances(centers_to_distance(bins), mask, indices)
    return model.dist_in(distances, mask)


def loss_terms(model, m1, batch, stage, cfg, generator, global_step):
    mask = batch.execution_layout["mask"]
    dense = dense_positions(batch)
    if stage == "stage2":
        generator.manual_seed(cfg["seed"] * 1_000_003 + global_step)
        noisy = noisy_distances(dense, mask.float(), cfg["noise_sigma"], generator,
                                nu=cfg["noise_nu"], normalize=cfg["noise_normalize"])
        delta = model.dist_in(noisy.masked_fill(~batch.valid_mol[:, None, None], 0.0), mask)
    else:
        indices = pair_index(batch, only_valid=False)
        delta = distribution_delta(model, stage, m1_logits(m1, batch, indices), mask, indices)
    gap, pair = model(batch, delta=delta)
    mean, std = cfg["norm"]
    valid = batch.valid_mol
    error = (gap.float() - (batch.y - mean) / std).abs()
    gap_l1 = error.masked_fill(~valid, 0.0).sum() / valid.sum().clamp_min(1)
    graph, i, j = pair_index(batch)
    _, bins = true_bins(batch, graph, i, j, dense=dense)
    denoise, _ = molecule_mean_ce(model.logits(pair, graph, i, j), bins, graph, batch.num_graphs)
    return gap_l1, denoise


def check_step_finite(loss, grad_norm, pass_number, step):
    if not torch.isfinite(torch.stack((loss.detach(), grad_norm))).all().item():
        raise FloatingPointError(f"Non-finite loss or gradient at pass {pass_number}, step {step}")


def assert_frozen(m1, initial_hash):
    if weight_hash(m1) != initial_hash or any(p.requires_grad or p.grad is not None for p in m1.parameters()):
        raise RuntimeError("Frozen M1 weights or gradients changed")
    return True


def stratified_quantiles(pairs, draws, generator):
    device = generator.device
    permutation = torch.rand((pairs, draws), generator=generator, device=device).argsort(dim=-1)
    jitter = torch.rand((pairs, draws), generator=generator, device=device)
    upper = (permutation + 1).to(jitter.dtype) / draws
    return torch.minimum((permutation + jitter) / draws, torch.nextafter(upper, torch.zeros_like(upper)))


@torch.no_grad()
def sanity(model, m1, stage, cfg, store, count, stop):
    configure_precision(False)
    model.eval()
    torch.manual_seed(0)
    generator = torch.Generator(device=store.device).manual_seed(0)
    rows = np.random.default_rng(0).choice(store.num_graphs, count, replace=False)
    sizes = np.diff(store.node_ptr_cpu.numpy())
    rows = rows[np.argsort(sizes[rows], kind="stable")]
    batch_size = min(cfg["batch_size"], 128)
    arange = torch.arange(batch_size, device=store.device)
    mean, std = cfg["norm"]
    geometry = stage == "stage2"
    totals = torch.zeros(4 if geometry else 2, dtype=torch.float64, device=store.device)
    for start in range(0, count, batch_size):
        if stop():
            return None
        batch = make_batch(store, rows[start:start + batch_size], arange, include_geometry=geometry)
        mask = batch.execution_layout["mask"]
        if geometry:
            dense = dense_positions(batch)
            clean = torch.cdist(dense, dense)
            indices = pair_index(batch)
            graph = indices[0]
            values = clean[indices]
            order = (graph.double() + torch.rand(len(graph), dtype=torch.float64, device=graph.device,
                                                generator=generator)).argsort()
            shuffled = symmetric_distances(values[order], mask, indices)
            for index, distance in enumerate((clean, torch.zeros_like(clean), shuffled)):
                gap, _ = model(batch, delta=model.dist_in(distance, mask))
                error = (gap * std + mean - batch.y).abs()
                totals[index] += error.masked_fill(~batch.valid_mol, 0.0).sum(dtype=torch.float64)
            totals[3] += batch.valid_mol.sum()
        else:
            indices = pair_index(batch, only_valid=False)
            m1.eval()
            delta = distribution_delta(model, stage, m1_logits(m1, batch, indices), mask, indices,
                                       deterministic=True)
            gap, _ = model(batch, delta=delta)
            totals[0] += (gap * std + mean - batch.y).abs().sum(dtype=torch.float64)

            m1.train()
            draws = 8
            quantiles = stratified_quantiles(len(indices[0]), draws, generator) if stage == "stage3_m3" else None
            ensemble = torch.zeros_like(batch.y, dtype=torch.float64)
            for draw in range(draws):
                quantile = None if quantiles is None else quantiles[:, draw:draw + 1]
                delta = distribution_delta(model, stage, m1_logits(m1, batch, indices), mask, indices,
                                           quantile=quantile)
                gap, _ = model(batch, delta=delta)
                ensemble += gap * std + mean
            totals[1] += (ensemble / draws - batch.y).abs().sum()
    values = totals.tolist()
    if not all(map(math.isfinite, values)):
        raise FloatingPointError("In-sample sanity produced a non-finite result")
    metrics = {"scope": SANITY_SCOPE, "rows": count, "tf32": False}
    if geometry:
        scored = int(values[3])
        if not scored:
            raise ValueError("Stage 2 sanity sample has no molecules with DFT coordinates")
        clean, zero, shuffled = (value * 1000 / scored for value in values[:3])
        metrics.update(scored_rows=scored, clean_dft_mae_meV=clean, zero_distance_mae_meV=zero,
                       shuffled_distance_mae_meV=shuffled, usage_margin_meV=min(zero, shuffled) - clean)
    else:
        metrics.update(k1_mae_meV=values[0] * 1000 / count, k8_mae_meV=values[1] * 1000 / count,
                       k8_method="lhs" if stage == "stage3_m3" else "m1_dropout_expected_rbf")
    return metrics



def completed_run(marker, identity, passes):
    output = marker.parent
    record = json.loads(marker.read_bytes())
    if (record["identity"] != identity or record["status"] != "COMPLETE"
            or record["completed_passes"] != passes
            or record["last_checkpoint_sha256"] != sha256_file(output / "last_checkpoint.pt")
            or record["artifacts"] != {name: sha256_file(output / name) for name in ARTIFACTS}):
        raise ValueError("Completed run identity or artifact digest changed")
    print(json.dumps({"status": "already_complete", "completed_passes": passes}), flush=True)
    return 0


def train(args, cfg, store, stop):
    stage, output = args.stage, args.output
    m1_file_hash = sha256_file(args.m1) if args.m1 else None
    if args.m1 and not args.no_verify_sha and m1_file_hash != store.manifest["m1_final_ema_sha256"]:
        raise ValueError("M1 checkpoint SHA-256 mismatch")
    code = (HERE / "train_325m_tgt.py", HERE / "packed_store.py", HERE / "train_config.json",
            *(REFERENCE / name for name in ("models.py", "noise.py", "sidecar.py")))
    identity = dict(stage=stage, arm=ARMS[stage], config=cfg, store_sha256=store.store_sha256,
                    inputs_verified=not args.no_verify_sha, m1_checkpoint_sha256=m1_file_hash,
                    m2_checkpoint_sha256=sha256_file(args.m2) if args.m2 else None,
                    source_sha256={path.name: sha256_file(path) for path in code})
    marker = output / "completion_manifest.json"
    if marker.is_file():
        return completed_run(marker, identity, cfg["passes"])

    configure_precision(cfg["tf32"])
    torch.manual_seed(cfg["seed"])
    model = TGTNet("m2").to(store.device)
    m1, initial_hash = None, None
    if stage != "stage2":
        m1 = TGTNet("m1").to(store.device).requires_grad_(False)
        m1.load_state_dict(torch.load(args.m1, map_location="cpu", weights_only=True)["model"], strict=True)
        initial_hash = weight_hash(m1)
        parent = torch.load(args.m2, map_location="cpu", weights_only=True)
        if parent["stage"] != "stage2" or parent["weights"] != "ema" or parent["norm"] != cfg["norm"]:
            raise ValueError("Stage 3 requires Stage 2 EMA weights with matching normalization")
        model.load_state_dict(parent["model"], strict=True)
        del parent
        if stage == "stage3_c1":
            model.dist_in = ExpectedRBFDistanceInput.from_pretrained(model.dist_in)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], fused=True)
    ema = BoundForeachEMA(model, 0.999)
    ema.decay = cfg["ema_decay"]
    generator = torch.Generator(device=store.device)
    last = output / "last_checkpoint.pt"
    progress = output / "training_progress.json"
    completed, records = 0, []
    if last.is_file():
        saved = torch.load(last, weights_only=True, map_location="cpu")
        if saved["identity"] != identity or saved["m1_weight_sha256"] != initial_hash:
            raise ValueError("Checkpoint training identity changed")
        completed, records = saved["completed_passes"], saved["pass_records"]
        if not 1 <= completed <= cfg["passes"] or len(records) != completed:
            raise ValueError("Invalid checkpoint pass boundary")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        ema.load_state_dict(saved["ema"])
        torch.set_rng_state(saved["rng_cpu"])
        torch.cuda.set_rng_state(saved["rng_cuda"], store.device)
        actual_rng = rng_digests(torch.get_rng_state(), torch.cuda.get_rng_state(store.device))
        if actual_rng != records[-1]["rng_sha256"]:
            raise ValueError("Checkpoint RNG restore mismatch")
        del saved
        atomic_json(progress, dict(status="resumed", **records[-1]))
        print(json.dumps(dict(status="resumed", **records[-1]), allow_nan=False), flush=True)

    def pause():
        boundary = records[-1] if records else {"completed_passes": 0, "optimizer_steps": 0}
        paused = dict(status="paused", **boundary)
        atomic_json(progress, paused)
        print(json.dumps(paused, allow_nan=False), flush=True)
        return 2

    if stop() or (args.stop_after_pass is not None and completed >= args.stop_after_pass):
        return pause()

    shape_order = np.random.default_rng(cfg["seed"]).permutation(store.num_graphs)
    sizes = np.diff(store.node_ptr_cpu.numpy())
    shape_order = shape_order[np.argsort(sizes[shape_order], kind="stable")]
    batch_size = cfg["batch_size"]
    steps = math.ceil(store.num_graphs / batch_size)
    arange = torch.arange(batch_size, device=store.device)
    for epoch in range(completed, cfg["passes"]):
        start = time.perf_counter()
        lr = lr_at(cfg, epoch)
        optimizer.param_groups[0]["lr"] = lr
        totals = torch.zeros(4, device=store.device, dtype=torch.float64)
        model.train()
        if m1 is not None:
            m1.train()
        step_order = np.random.default_rng(cfg["seed"] + epoch).permutation(steps)
        for index, part in enumerate(step_order, 1):
            if stop():
                if m1 is not None:
                    assert_frozen(m1, initial_hash)
                return pause()
            rows = shape_order[part * batch_size:(part + 1) * batch_size]
            batch = make_batch(store, rows, arange)
            global_step = epoch * steps + index - 1
            optimizer.zero_grad(set_to_none=True)
            gap_l1, denoise = loss_terms(model, m1, batch, stage, cfg, generator, global_step)
            loss = gap_l1 + cfg["lambda_denoise"] * denoise
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(tuple(model.parameters()), cfg["clip"], foreach=True)
            check_step_finite(loss, grad_norm, epoch + 1, index)
            optimizer.step()
            ema.update(model)
            totals += torch.stack((loss.detach(), gap_l1.detach(), denoise.detach(), grad_norm)) * len(rows)
            del batch, loss, gap_l1, denoise
            if index % 500 == 0:
                print(json.dumps(dict(status="step", pass_number=epoch + 1, step=index,
                                      steps_per_pass=steps, optimizer_steps=global_step + 1)), flush=True)

        completed = epoch + 1
        train_loss, gap_l1, denoise, grad_norm = (totals / store.num_graphs).tolist()
        record = dict(completed_passes=completed, optimizer_steps=completed * steps, rows=store.num_graphs,
                      lr=lr, train_loss=train_loss, gap_l1=gap_l1, denoise_ce=denoise, grad_norm=grad_norm,
                      pass_wall_seconds=time.perf_counter() - start)
        if m1 is not None:
            record["m1_unchanged"] = assert_frozen(m1, initial_hash)
        assert_finite_state_dict(model.state_dict(), label="model")
        assert_finite_state_dict(ema.state_dict(), label="EMA")
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state(store.device)
        record["rng_sha256"] = rng_digests(cpu_rng, cuda_rng)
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
    metrics = sanity(model, m1, stage, cfg, store, cfg["sanity_rows"], stop)
    if metrics is None or stop():
        return pause()
    if m1 is not None:
        metrics["m1_unchanged"] = assert_frozen(m1, initial_hash)
    atomic_json(output / "in_sample_sanity.json", metrics)
    export = dict(model=weights, weights="ema", stage=stage, norm=cfg["norm"], passes=completed, identity=identity)
    for name in ("final_ema.pt", "selected_model.pt"):
        atomic_torch_save(output / name, export)
    if stage == "stage2" and completed >= 10 and metrics["usage_margin_meV"] < 5.0:
        raise RuntimeError(f"Stage 2 usage margin {metrics['usage_margin_meV']:.3f} meV is below 5.0 meV")
    atomic_json(output / "run_provenance.json",
                dict(identity=identity, source_idx_start=0, source_idx_stop=store.num_graphs,
                     training_passes=records, m1_weight_sha256=initial_hash, torch_version=str(torch.__version__),
                     cuda_version=torch.version.cuda, device=torch.cuda.get_device_name(store.device),
                     peak_allocated_bytes=torch.cuda.max_memory_allocated(store.device)))
    manifest = dict(status="COMPLETE", completed_passes=completed, identity=identity,
                    artifacts={name: sha256_file(output / name) for name in ARTIFACTS},
                    last_checkpoint_sha256=sha256_file(last))
    if stop():
        return pause()
    atomic_json(progress, dict(status="complete", **records[-1]))
    atomic_json(marker, manifest)
    print(json.dumps(dict(status="complete", completed_passes=completed, **metrics), allow_nan=False), flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=ARMS)
    for name in ("store", "manifest", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--m1", type=Path)
    parser.add_argument("--m2", type=Path, help="Stage 2 final_ema.pt for Stage 3")
    parser.add_argument("--rows", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--passes", type=int)
    parser.add_argument("--wall-seconds", type=float)
    parser.add_argument("--stop-after-pass", type=int)
    parser.add_argument("--sanity-rows", type=int, default=10_000)
    parser.add_argument("--no-verify-sha", action="store_true")
    args = parser.parse_args(argv)

    if args.stage == "stage2" and (args.m1 or args.m2):
        parser.error("Stage 2 starts from seeded initialization")
    if args.stage != "stage2" and not (args.m1 and args.m2):
        parser.error("Stage 3 requires both --m1 and --m2")
    cfg = json.loads((HERE / "train_config.json").read_bytes())
    arm_cfg = cfg[args.stage]
    for stage in ARMS:
        del cfg[stage]
    cfg.update(arm_cfg)
    for name in ("rows", "batch_size", "passes"):
        if getattr(args, name) is not None:
            cfg[name] = getattr(args, name)
    if not 1 <= cfg["rows"] <= ROWS or min(cfg["batch_size"], cfg["passes"], args.sanity_rows) < 1:
        parser.error("Rows must be within the packed prefix and counts must be positive")
    if args.stop_after_pass is not None and not 1 <= args.stop_after_pass <= cfg["passes"]:
        parser.error("--stop-after-pass must be between 1 and the configured pass count")
    if args.wall_seconds is not None and (not math.isfinite(args.wall_seconds) or args.wall_seconds <= 0):
        parser.error("--wall-seconds must be finite and positive")
    cfg["sanity_rows"] = min(args.sanity_rows, cfg["rows"])
    if not torch.cuda.is_available():
        parser.error("CUDA is required")

    started = time.perf_counter()
    stop_requested = False

    def request_stop(_signal, _frame):
        nonlocal stop_requested
        stop_requested = True

    def stop():
        return stop_requested or (args.wall_seconds is not None and time.perf_counter() - started >= args.wall_seconds)

    signal.signal(signal.SIGTERM, request_stop)
    store = Packed325MStore(args.store, args.manifest, max_rows=cfg["rows"], verify_sha=not args.no_verify_sha)
    if store.manifest["norm_all_ddof1"] != cfg["norm"]:
        raise ValueError("Packed manifest normalization differs from training configuration")
    return train(args, cfg, store, stop)


if __name__ == "__main__":
    raise SystemExit(main())
