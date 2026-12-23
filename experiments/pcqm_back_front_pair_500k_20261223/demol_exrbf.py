"""Arm 1: the 500K DeMol3D Stage-3 finetune with C1's Expected-RBF distance input in place of sampled distances.

Everything else is the DeMol3D Stage-3 recipe (same stage-2 start, seed 42, batch 256, 20 passes, lr 2.75e-4,
denoise weight 0.125, frozen M1 with its dropout on during training and off for K=1). The five 32-centre RBF inputs
get two extra zero-initialised columns (entropy, std / 2), as C1 does; the through-space cutoff uses E[w(d)].

  demol_exrbf.py --m1 M1.pt --m2 D3/final_ema.pt --cells DIR|auto --out DIR [--ready-file F] [data flags]
gate2.json must sit beside --m2. Writes <out>/D3_exrbf/. Exit: 0 done, 2 paused.
"""
import argparse
import hashlib
import json
import math
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEMOL = HERE.with_name("pcqm_tgt_demol_3d_500k_20261205")
sys.path[:0] = [str(DEMOL), str(ROOT / "src")]
sys.dont_write_bytecode = True

from engine import (Engine, add_data_args, atomic_json_write, finish, install_stop, load_config,  # noqa: E402
                    load_data, merge_args, preflight)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

import m1_models  # noqa: E402
from cells import build_cache  # noqa: E402
from demol3d import CUTOFF, RBF_COUNT, DeMol3D  # noqa: E402
from eval_gates import load_sampler  # noqa: E402
from sidecar import (BIN_CENTERS, DEV_START, NBINS, alignment_audit, fixed_items, pair_index,  # noqa: E402
                     sha256_file, to_device_pure2d, true_bins)
from stage2_train import Stage2Task  # noqa: E402

ARM = "D3_exrbf"
WIDTH = RBF_COUNT + 2  # expected 32-centre RBF, entropy, std / 2
EVAL_SEED = 0  # exrbf_train GATE3_SEED


def bare_backbone():
    """The accepted seed-42 M1 backbone. construct_family_model now needs a recipe, so build it directly."""
    from molgap.gptrans_bond_local import make_bond_local_model
    from molgap.gptrans_execution_backend import bind_model_layout
    from molgap.gptrans_variants import normalized_pair_block

    model = make_bond_local_model(42)
    for block in model.blocks:
        block.core = normalized_pair_block(block.core, "pair_update_norm")
    model = bind_model_layout(model)
    m1_models.assert_no_batchnorm(model)
    return model


m1_models.bare_backbone = bare_backbone


def widen(layer):
    wide = nn.Linear(WIDTH, layer.out_features).to(layer.weight.device)
    with torch.no_grad():
        wide.weight.zero_()
        wide.weight[:, :RBF_COUNT].copy_(layer.weight)
        wide.bias.copy_(layer.bias)
    return wide


class ExpectedDeMol3D(DeMol3D):
    """DeMol3D whose distance argument is (B, L, L, 35): 34 RBF-side features and the expected cutoff weight."""

    @classmethod
    def convert(cls, model):
        model.__class__ = cls
        model.initial_bond_length = widen(model.initial_bond_length)
        for block in model.blocks:
            block.bond_length = widen(block.bond_length)
            block.angle_gate = widen(block.angle_gate)
            block.angle_message = widen(block.angle_message)
            if block.use_through_space:
                block.spatial_bias = widen(block.spatial_bias)
        device = model.centers.device
        bins = BIN_CENTERS.to(device)
        weight = 0.5 * ((bins.clamp(0, CUTOFF) * (math.pi / CUTOFF)).cos() + 1)
        model.register_buffer("table", torch.cat((model.rbf(bins), weight[:, None]), 1), persistent=False)
        model.register_buffer("bin_values", bins, persistent=False)
        return model

    def dense(self, probs, mask, indices):
        """probs (P, 64) over the pairs i < j of `indices`. Padding and diagonal are the features of d = 0."""
        graph, i, j = indices
        with torch.autocast(probs.device.type, enabled=False):
            expected = probs @ self.table  # (P, 33): RBF, then cutoff weight
            entropy = -(probs * probs.clamp_min(1e-12).log()).sum(-1, keepdim=True) / math.log(NBINS)
            mean = (probs * self.bin_values).sum(-1, keepdim=True)
            variance = (probs * (self.bin_values - mean).square()).sum(-1, keepdim=True)
            std = variance.clamp_min(1e-12).sqrt() / 2.0
        value = torch.cat((expected[:, :RBF_COUNT], entropy, std, expected[:, RBF_COUNT:]), 1)
        zero = torch.cat((self.rbf(value.new_zeros(())), value.new_tensor([0.0, 0.0, 1.0])))
        out = zero.repeat(*mask.shape, mask.shape[1], 1)
        out[graph, i, j] = value
        out[graph, j, i] = value
        return out

    def forward(self, batch, D):
        from molgap.demol_cin import MAX_RING_SIZE, _scatter_add, _scatter_mean

        layout = batch.execution_layout
        bsz, width = layout["mask"].shape
        h_a = self.atom_emb(batch.x.long()) + self.atom_spse_proj(batch.atom_spse)
        ctx = batch.cell_ctx
        features = D[..., :WIDTH]
        graph = batch.batch
        local = layout["flat_index"] - graph * layout["max_nodes"]
        rbf_bond = (features[graph[ctx.u], local[ctx.u], local[ctx.v]] if batch.bond_attr.numel()
                    else features.new_empty((0, WIDTH)))
        rbf_angle = (features[graph[ctx.c], local[ctx.other_src], local[ctx.other_dst]] if ctx.has_lg
                     else features.new_empty((0, WIDTH)))
        if batch.bond_attr.numel():
            h_b = self.bond_emb(batch.bond_attr.long()) + self.bond_spse_proj(batch.bond_spse)
            h_b = h_b + self.initial_bond_length(rbf_bond)
        else:
            h_b = h_a.new_zeros((0, self.bond_spse_proj.out_features))
        h_r = self.ring_emb(batch.ring_size.long().clamp(0, MAX_RING_SIZE))
        h_v = self.virt_init.expand(bsz, -1)
        rbf_dense = log_cutoff = None
        if self.use_through_space:
            rbf_dense = features
            log_cutoff = D[..., WIDTH].clamp_min(1e-6).log()
        for block in self.blocks:
            incoming = h_a, h_b, h_r, h_v
            outgoing = block(*incoming, batch, bsz, ctx, rbf_bond, rbf_angle, rbf_dense, log_cutoff)
            if self.training:
                keep = (torch.rand((bsz, 1), device=h_a.device) >= self.drop_path).to(h_a.dtype)
                scales = keep[batch.batch], keep[batch.bond_batch], keep[batch.ring_batch], keep
                outgoing = tuple(old + (new - old) * (scale / (1 - self.drop_path))
                                 for old, new, scale in zip(incoming, outgoing, scales))
            h_a, h_b, h_r, h_v = outgoing
        ha, hb, hr, hv = self.norm_a(h_a), self.norm_b(h_b), self.norm_r(h_r), self.norm_v(h_v)
        gap = self.readout(torch.cat((
            _scatter_mean(ha, batch.batch, bsz, ctx.cnt_atom_graph),
            _scatter_add(ha, batch.batch, bsz) * 0.1,
            _scatter_mean(hb, batch.bond_batch, bsz, ctx.cnt_bond_graph),
            _scatter_mean(hr, batch.ring_batch, bsz, ctx.cnt_ring_graph),
            hv,
        ), dim=-1)).squeeze(-1)
        dense_ha = ha.new_zeros((bsz * width, ha.shape[-1]))
        dense_ha[layout["flat_index"]] = ha
        return gap, dense_ha.view(bsz, width, -1)


@torch.no_grad()
def distance_input(model, m1, batch, dropout):
    """M1 probabilities (pure-2D batch) -> the back end's dense input."""
    m1.train(dropout)
    pure = to_device_pure2d(batch)
    mask = pure.execution_layout["mask"]
    indices = pair_index(pure, only_valid=False)
    _, pair = m1(pure)
    probs = m1.logits(pair, *indices).log_softmax(-1).exp()
    return model.dense(probs, mask, indices)


@torch.no_grad()
def predictions(model, m1, batches, norm, draws):
    torch.manual_seed(EVAL_SEED)
    model.eval()
    raw = np.empty((draws, sum(len(rows) for _, rows in batches)), dtype=np.float32)
    for cpu, rows in batches:
        batch = to_device_pure2d(cpu)
        for draw in range(draws):
            gap, _ = model(batch, distance_input(model, m1, batch, draws > 1))
            raw[draw, rows] = (gap.float() * norm[1] + norm[0]).cpu().numpy()
    return raw


class ExpectedTask(Stage2Task):
    def __init__(self, cfg, norm, dev_batches, truth, *, model, sampler, stage2_sha):
        self.cfg, self.norm, self.dev, self.arm = cfg, norm, dev_batches, ARM
        self.model, self.m1, self.m1_sha, self.truth = model, sampler.m1, sampler.sha, truth
        self.sampler, self.stage2_sha = sampler, stage2_sha

    def identity(self):
        source = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        return dict(stage="stage3_expected_rbf", arm=self.arm, m1_sha256=self.m1_sha,
                    stage2_checkpoint_sha256=self.stage2_sha, norm=list(self.norm), source=source)

    def terms(self, batch, step):
        gap, atoms = self.model(batch, distance_input(self.model, self.m1, batch, True))
        mean, std = self.norm
        valid = batch.valid_mol.float()
        errors = (gap.float() - (batch.y - mean) / std).abs()
        gap_l1 = (errors * valid).sum() / valid.sum().clamp_min(1)
        g, i, j = pair_index(batch)
        _, bins = true_bins(batch, g, i, j)
        denoise, _ = m1_models.molecule_mean_ce(self.model.logits(atoms, g, i, j), bins, g, batch.num_graphs)
        return gap_l1, denoise

    def evaluate(self):
        pred = predictions(self.model, self.m1, self.dev, self.norm, 1)[0]
        return dict(dev_k1_mae_meV=float(np.abs(pred.astype(np.float64) - self.truth).mean() * 1000),
                    frozen_m1_unchanged=self.sampler.assert_unchanged())


def finalize(engine):
    task, out = engine.task, engine.out
    model = task.model
    model.load_state_dict(torch.load(out / "final_ema.pt", map_location="cpu", weights_only=True)["model"])
    k1 = predictions(model, task.m1, task.dev, task.norm, 1)
    k8 = predictions(model, task.m1, task.dev, task.norm, 8)
    truth = task.truth.astype(np.float64)
    mae = lambda p: float(np.abs(p.astype(np.float64) - truth).mean() * 1000)
    mean, median = k8.astype(np.float64).mean(0), np.median(k8.astype(np.float64), axis=0)
    record = dict(engine.identity, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  inference_dev_rows=len(truth), mae_k1_single_meV=mae(k1[0]), mae_k8_m1_dropout_mean_meV=mae(mean),
                  mae_k8_m1_dropout_median_meV=mae(median), frozen_m1_unchanged=task.sampler.assert_unchanged(),
                  m3_weight_sha256=m1_models.weight_hash(model), m3_checkpoint_sha256=sha256_file(out / "final_ema.pt"),
                  parameters=sum(p.numel() for p in model.parameters()))
    temp = out / ".dev_predictions.tmp.npz"
    np.savez_compressed(temp, source_idx=np.arange(DEV_START, DEV_START + len(truth)), truth_eV=task.truth,
                        k1_single=k1[0], k8_m1_dropout_mean=mean, k8_m1_dropout_median=median,
                        k1_draws_eV=k1, k8_m1_dropout_draws_eV=k8, metadata_json=json.dumps(record))
    temp.replace(out / "dev_predictions.npz")
    atomic_json_write(record, out / "gate3_cloud.json")
    (out / "PAUSED.json").unlink(missing_ok=True)
    print("GATE3_CLOUD " + json.dumps(record), flush=True)


def load_back(path):
    """The stage-2 DeMol3D, checked against its Gate 2 record, before conversion."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    identity = saved["identity"]
    if identity["task"]["stage"] != "stage2" or identity["task"]["arm"] != "D3_full":
        raise ValueError("--m2 is not the D3_full stage-2 checkpoint")
    gate = json.loads(path.with_name("gate2.json").read_bytes())
    model = DeMol3D(use_through_space=True).cuda()
    model.load_state_dict(saved["model"])
    if not gate["pass"] or m1_models.weight_hash(model) != gate["m2_weight_sha256"]:
        raise ValueError("Stage 2 weights differ from the passing Gate 2 record")
    return model, tuple(identity["task"]["norm"])


def main(argv=None):
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(parser)
    parser.add_argument("--m1", type=Path, required=True)
    parser.add_argument("--m2", type=Path, required=True, help="D3_full stage-2 final_ema.pt")
    parser.add_argument("--smoke", action="store_true", help="reduced rows: use the checkpoint norm")
    parser.add_argument("--ready-file", type=Path)
    args = parser.parse_args(argv)
    stop = install_stop()
    cfg = merge_args(load_config("stage3"), args)
    cfg["train_dist_mode"] = "expected_rbf"
    if (cfg["rows"] or cfg["dev_rows"]) and not args.smoke:
        parser.error("reduced rows need --smoke")
    if str(args.cells) == "auto":
        args.cells = Path(tempfile.gettempdir()) / "demol3d-cells"
        report = build_cache(args.fixed, args.cells, fixed_items(Path(args.fixed)), 1 if sys.platform == "win32" else 4)
        print("CELL_BUILD " + json.dumps(report), flush=True)
    print("PREFLIGHT " + json.dumps(preflight()), flush=True)
    model, checkpoint_norm = load_back(args.m2)
    train, dev, norm = load_data(args)
    if args.smoke:
        norm = checkpoint_norm
    if norm != checkpoint_norm:
        raise ValueError(f"Stage 2/3 target normalization differs: {norm} {checkpoint_norm}")
    torch.manual_seed(cfg["seed"])
    batches, development = train.batches(cfg["batch_size"], cfg["seed"]), dev.batches(cfg["batch_size"])
    report = alignment_audit(train, dev, batches, development, cfg["seed"])
    truth = dev.labels[:dev.num_rows].copy()
    del train, dev
    model = ExpectedDeMol3D.convert(model)
    sampler = load_sampler(args.m1)
    task = ExpectedTask(cfg, norm, development, truth, model=model, sampler=sampler, stage2_sha=sha256_file(args.m2))
    engine = Engine(task, cfg, args.out / ARM)
    engine.session_started = started
    engine.guard()
    atomic_json_write(report, engine.out / "alignment.json")
    if args.ready_file:
        args.ready_file.write_text("ready", encoding="utf-8")
    code = finish(engine, batches, args, stop)
    if code == 0:
        finalize(engine)
    return code


if __name__ == "__main__":
    sys.exit(main())
