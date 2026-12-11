"""Sub-20M pure-2D 500K fast-screen. One arm per process.

--mode stage1       front half (64-bin distance head, optional training-only bond-angle head)      -> gate1.json
--mode stage2       back half pretrained on noisy DFT distances (S2_bigB arms)                      -> gate2.json
--mode stage3_exrbf frozen front + back finetune on Expected-RBF probabilities (C1_exrbf_frozen)    -> gate3_exrbf.json
--mode unified      U1: one trunk, pass 0 pure 2D distances -> pass 1 gap, curriculum               -> gate3_exrbf.json
Exit code 0 = complete, 2 = paused at a pass boundary (PAUSED.json)."""
import sub20m_models as sm  # noqa: F401  (path bootstrap first)

import argparse
import json
import sys
import time
from copy import copy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from amp_engine import AmpEngine
from engine import LOCAL, finish, install_stop, load_data
from eval_gates import dev_truth, fit_lookup, gate1_verdict, m1_metrics
from models import TGTNet, molecule_mean_ce, weight_hash
from molgap.distillation import atomic_json_write, atomic_torch_save
from molgap.gptrans_execution_hotpath import development_cpu_view
from noise import noisy_distances
from sidecar import DEV_START, dense_positions, pair_index, sha256_file, to_device, to_device_pure2d, true_bins
from stage2_train import Stage2Task

C1_BASELINE_MEV = 91.676  # C1_exrbf_frozen K=1, 500K dev
PROMOTE_MEV = 89.5


def load_config(mode, arm):
    base = json.loads((sm.HERE / "train_config.json").read_text(encoding="utf-8"))
    cfg = {k: v for k, v in base.items() if k not in ("arms", "stage1", "stage2", "stage3", "unified")}
    cfg.update(base[mode if mode != "stage3_exrbf" else "stage3"])
    return cfg, base["arms"]


# ------------------------------------------------------------------ models from arm specs
def new_back(spec):
    return TGTNet("m2") if spec["kind"] == "pretrained_m2" else sm.build_net(spec)


def make_back(spec):
    """Random-init back half whose distance input is already Expected-RBF."""
    back = new_back(spec)
    back.dist_in = sm.ExpectedRBFDistanceInput(back.head[0].normalized_shape[0])
    return sm.make_fp16_safe(back).cuda()


def load_back(spec, path, converted=False):
    """`converted`: checkpoint already holds the Expected-RBF input (a finished Stage 3). Otherwise upgrade a Stage 2 model."""
    back = make_back(spec) if converted else new_back(spec)
    back.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"], strict=True)
    if not converted:
        back.dist_in = sm.ExpectedRBFDistanceInput.from_pretrained(back.dist_in)
    return sm.make_fp16_safe(back).cuda()


def load_front(spec, path):
    if spec["kind"] == "tgt_m1":
        front = sm.make_fp16_safe(TGTNet("m1"))
        front.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"], strict=True)
        return front.cuda()
    front = sm.build_net(dict(spec, angle_aux_weight=0), "m1")  # inference graph: no angle head
    state = sm.strip_aux_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
    front.load_state_dict(state, strict=True)
    return front.cuda()


# ------------------------------------------------------------------ shared dev helpers
@torch.no_grad()
def predict_dev(front, back, dev_batches, norm, mutate_pos=False):
    """Deterministic K=1 pure-2D dev predictions (eV) in the original row order. Dev inputs carry no pos."""
    for model in (front, back):
        if model is not None:
            model.eval()
    raw = np.empty(sum(len(rows) for _, rows in dev_batches), dtype=np.float32)
    for cpu, rows in dev_batches:
        batch = to_device_pure2d(development_cpu_view(cpu))
        raw[rows] = (sm.pipeline_gap(front, back, batch).float() * norm[1] + norm[0]).cpu().numpy()
    return raw


def mae_mev(prediction, truth):
    return float(np.abs(prediction.astype(np.float64) - truth).mean() * 1000.0)


@torch.no_grad()
def pure2d_audit(front, back, dev_batches, norm, repeats=5):
    """Mutating pos must not change any output; plus batch-256 FP32 ms/mol on a mid-size real dev batch (pre-built graph)."""
    for model in (front, back):
        if model is not None:
            model.eval()
    worst = 0.0
    for cpu, _ in (dev_batches[0], dev_batches[len(dev_batches) // 2], dev_batches[-1]):
        batch = to_device(cpu)
        clean = sm.pipeline_gap(front, back, batch).float() * norm[1]
        mutated = copy(batch)
        mutated.pos = torch.randn_like(batch.pos) * 7.0
        shifted = sm.pipeline_gap(front, back, mutated).float() * norm[1]
        stripped = sm.pipeline_gap(front, back, to_device_pure2d(development_cpu_view(cpu))).float() * norm[1]
        worst = max(worst, float((clean - shifted).abs().max()), float((clean - stripped).abs().max()))
    cpu = dev_batches[len(dev_batches) // 2][0]
    batch = to_device_pure2d(development_cpu_view(cpu))
    times = []
    for _ in range(repeats + 1):
        torch.cuda.synchronize()
        began = time.perf_counter()
        sm.pipeline_gap(front, back, batch)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - began)
    return dict(max_abs_diff_mutated_pos_ev=worst, ms_per_mol_prebuilt_fp32=1000 * float(np.median(times[1:])) / cpu.num_graphs,
                latency_batch_molecules=cpu.num_graphs, latency_max_nodes=cpu.execution_layout["max_nodes"],
                gpu=torch.cuda.get_device_name())


def write_gate3(eng, task, front, back, dev_batches, norm, truth, params, extra):
    """gate3_exrbf.json + dev_predictions.npz, identical schema for stage3_exrbf and unified."""
    prediction = predict_dev(front, back, dev_batches, norm)
    final = eng.out / "final_ema.pt"
    record = dict(arm=task.arm, mode=task.mode, passes=eng.completed, headline="k1_single", norm=list(norm),
                  inference_dev_rows=len(truth), mae_k1_single_meV=mae_mev(prediction, truth),
                  baseline_c1_exrbf_frozen_k1_meV=C1_BASELINE_MEV, promote_threshold_meV=PROMOTE_MEV,
                  **params, **pure2d_audit(front, back, dev_batches, norm), **extra,
                  final_ema_sha256=sha256_file(final), source_sha256=eng.identity["source_sha256"])
    record["delta_vs_c1_meV"] = record["mae_k1_single_meV"] - C1_BASELINE_MEV
    record["checks"] = dict(
        params_ok=record["total_with_angle_head"] <= sm.LIMIT, pure2d_ok=record["max_abs_diff_mutated_pos_ev"] < 1e-4,
        latency_ok=record["ms_per_mol_prebuilt_fp32"] < 1.0, promote=record["mae_k1_single_meV"] <= PROMOTE_MEV)
    temporary = eng.out / ".dev_predictions.tmp.npz"
    np.savez_compressed(temporary, source_idx=np.arange(DEV_START, DEV_START + len(truth)), truth_eV=truth,
                        pred_k1_eV=prediction, metadata_json=json.dumps(record))
    temporary.replace(eng.out / "dev_predictions.npz")
    atomic_json_write(record, eng.out / "gate3_exrbf.json")
    print("GATE3_EXRBF " + json.dumps(record), flush=True)


# ------------------------------------------------------------------ tasks
class Stage1Task:
    """Front half: 64-bin distance CE (per-molecule mean) + optional training-only cos(angle) head."""
    select_key, mode = "dev_mae_ge4", "stage1"

    def __init__(self, arm, spec, cfg, dev_batches, lookup):
        self.arm, self.spec, self.cfg, self.dev, self.lookup = arm, spec, cfg, dev_batches, lookup
        self.angle_weight = spec.get("angle_aux_weight", 0.0)
        self.model = sm.build_net(spec, "m1", cfg["seed"]).cuda()

    def identity(self):
        return dict(stage="stage1", arm=self.arm, spec=self.spec)

    def extra_state(self):
        return {}

    def load_extra_state(self, state):
        pass

    def loss(self, batch, rows, step):
        _, pair = self.model(batch)
        g, i, j = pair_index(batch)
        _, bins = true_bins(batch, g, i, j)
        molmean, pairmean = molecule_mean_ce(self.model.logits(pair, g, i, j), bins, g, batch.num_graphs)
        angle = sm.bond_angle_aux_loss(self.model, pair, batch) if self.angle_weight else molmean.new_zeros(())
        return molmean + self.angle_weight * angle, dict(ce_molmean=molmean.detach(), ce_pairmean=pairmean.detach(),
                                                         angle=angle.detach())

    def evaluate(self):
        return {f"dev_{k}": v for k, v in m1_metrics(self.model, self.dev, self.lookup).items()}


class Stage3Task:
    """C1_exrbf_frozen recipe: frozen front (dropout on while training) -> probs -> Expected-RBF -> back finetune."""
    select_key, mode = "dev_k1_mae_meV", "stage3_exrbf"

    def __init__(self, arm, cfg, norm, dev_batches, front, back, truth):
        self.arm, self.cfg, self.norm, self.dev, self.truth = arm, cfg, norm, dev_batches, truth
        self.front, self.model = front, back
        self.front.requires_grad_(False)
        self.front_sha, self.back_init_sha = weight_hash(front), weight_hash(back)

    def identity(self):
        return dict(stage="stage3_exrbf", arm=self.arm, front_sha256=self.front_sha, back_init_sha256=self.back_init_sha,
                    norm=list(self.norm), lambda_denoise=self.cfg["lambda_denoise"], lr=self.cfg["lr"])

    def extra_state(self):
        return {}

    def load_extra_state(self, state):
        pass

    def assert_frozen(self):
        assert weight_hash(self.front) == self.front_sha and all(p.grad is None for p in self.front.parameters()), \
            "Frozen front changed"
        return True

    def loss(self, batch, rows, step):
        mask, indices = batch.execution_layout["mask"], pair_index(batch, only_valid=False)
        self.front.train()
        with torch.no_grad():
            _, pair0 = self.front(batch)
            probs = self.front.logits(pair0, *indices).softmax(-1)
        gap, pair = self.model(batch, delta=self.model.dist_in(probs, mask, indices))
        mean, std = self.norm
        valid = batch.valid_mol.float()
        gap_l1 = (F.l1_loss(gap.float(), (batch.y - mean) / std, reduction="none") * valid).sum() / valid.sum().clamp_min(1.0)
        g, i, j = pair_index(batch)
        _, bins = true_bins(batch, g, i, j)
        denoise, _ = molecule_mean_ce(self.model.logits(pair, g, i, j), bins, g, batch.num_graphs)
        return gap_l1 + self.cfg["lambda_denoise"] * denoise, dict(gap_l1=gap_l1.detach(), denoise_ce=denoise.detach())

    def evaluate(self):
        return dict(dev_k1_mae_meV=mae_mev(predict_dev(self.front, self.model, self.dev, self.norm), self.truth),
                    m1_unchanged=self.assert_frozen())


class UnifiedTask:
    """U1: pass 0 learns pure-2D distances; pass 1 gets either noisy DFT distances (same Expected-RBF input space,
    entropy = std = 0) or the detached pass-0 distribution, mixed per molecule on a curriculum."""
    select_key, mode = "dev_k1_mae_meV", "unified"

    def __init__(self, arm, spec, cfg, norm, dev_batches, lookup, truth):
        self.arm, self.spec, self.cfg, self.norm, self.dev, self.lookup, self.truth = arm, spec, cfg, norm, dev_batches, lookup, truth
        self.angle_weight = spec.get("angle_aux_weight", 0.0)
        self.model = sm.build_net(spec, seed=cfg["seed"]).cuda()
        self.generator = torch.Generator(device="cuda")

    def identity(self):
        keys = ("lambda_dist", "lambda_denoise", "noise_sigma", "noise_nu", "noise_normalize", "p_dft", "flat_frac", "anneal_frac")
        return dict(stage="unified", arm=self.arm, spec=self.spec, norm=list(self.norm), **{k: self.cfg[k] for k in keys})

    def extra_state(self):
        return {}

    def load_extra_state(self, state):
        pass

    def p_dft(self, epoch):
        """Probability that pass 1 sees noisy DFT distances: flat, linear anneal to 0, then 0 (pure self-adaptation)."""
        passes, p0 = self.cfg["passes"], self.cfg["p_dft"]
        flat, end = round(self.cfg["flat_frac"] * passes), round(self.cfg["anneal_frac"] * passes)
        if epoch < flat:
            return p0
        return p0 * max(0.0, 1.0 - (epoch - flat) / max(1, end - flat)) if epoch < end else 0.0

    def loss(self, batch, rows, step):
        net, cfg = self.model, self.cfg
        mask, size, indices = batch.execution_layout["mask"], batch.num_graphs, pair_index(batch, only_valid=False)
        g, i, j = indices
        node, pair, context = net.encode(batch)
        pair0 = net.pass0(node, pair, context)
        logits0 = net.logits(pair0, *indices)
        features = net.dist_in.features(logits0.detach().softmax(-1))
        p_dft = self.p_dft(step // 1_000_000)
        if p_dft > 0:
            self.generator.manual_seed(cfg["seed"] * 1_000_003 + step)
            with torch.autocast("cuda", enabled=False):
                noisy = noisy_distances(dense_positions(batch), mask.float(), cfg["noise_sigma"], self.generator,
                                        nu=cfg["noise_nu"], normalize=cfg["noise_normalize"])
            use = (torch.rand(size, device=mask.device, generator=self.generator) < p_dft) & batch.valid_mol
            features = torch.where(use[g][:, None], net.dist_in.features_from_distance(noisy[g, i, j]), features)
        gap, pair1 = net.pass1(node, pair, context, net.dist_in(None, mask, indices, features=features))
        keep = batch.valid_mol[g]
        gv, iv, jv = g[keep], i[keep], j[keep]
        _, bins = true_bins(batch, gv, iv, jv)
        dist_ce, _ = molecule_mean_ce(logits0[keep], bins, gv, size)
        denoise_ce, _ = molecule_mean_ce(net.logits(pair1, gv, iv, jv), bins, gv, size)
        angle = sm.bond_angle_aux_loss(net, pair0, batch) if self.angle_weight else dist_ce.new_zeros(())
        mean, std = self.norm
        valid = batch.valid_mol.float()
        gap_l1 = (F.l1_loss(gap.float(), (batch.y - mean) / std, reduction="none") * valid).sum() / valid.sum().clamp_min(1.0)
        loss = gap_l1 + cfg["lambda_dist"] * dist_ce + cfg["lambda_denoise"] * denoise_ce + self.angle_weight * angle
        return loss, dict(gap_l1=gap_l1.detach(), dist_ce_pass0=dist_ce.detach(), denoise_ce_pass1=denoise_ce.detach(),
                          angle=angle.detach(), p_dft=gap_l1.new_tensor(p_dft))

    def evaluate(self):
        distance = m1_metrics(self.model.distance_view(), self.dev, self.lookup)
        out = {f"dev_{k}": distance[k] for k in ("mae_all", "mae_ge4", "ce_pair", "ce_molmean", "reduction_ge4", "reduction_all")}
        out["dev_k1_mae_meV"] = mae_mev(predict_dev(self.model, None, self.dev, self.norm), self.truth)
        return out


# ------------------------------------------------------------------ CLI
def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("stage1", "stage2", "stage3_exrbf", "unified"), required=True)
    parser.add_argument("--arm", required=True, help="key of train_config.json arms")
    parser.add_argument("--front-ckpt", type=Path, help="stage3_exrbf: front final_ema.pt (training or inference format)")
    parser.add_argument("--back-ckpt", type=Path, default=sm.M2_500K, help="stage3_exrbf: Stage 2 final_ema.pt")
    for key, value in LOCAL.items():
        parser.add_argument("--" + key.replace("_", "-"), default=value)
    parser.add_argument("--rows", type=int)
    parser.add_argument("--dev-rows", type=int)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--passes", type=int)
    parser.add_argument("--precision", choices=("fp16", "fp32"))
    parser.add_argument("--grad-accum", type=int, help="split each 256-graph step into this many micro-batches")
    parser.add_argument("--wall-seconds", type=float, default=0)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--ready-file", type=Path)
    return parser.parse_args(argv)


def main(argv=None, data=None):
    """`data=(train, dev, norm)` injects cohorts (local mechanics checks); otherwise the fixed 500K cohorts are loaded."""
    args = parse(sys.argv[1:] if argv is None else argv)
    cfg, arms = load_config(args.mode, args.arm)
    spec = arms[args.arm]
    expected = {"stage1": ("m1",), "stage2": ("m2",), "unified": ("unified",), "stage3_exrbf": ("stage3",)}[args.mode]
    if spec["kind"] not in expected:
        raise SystemExit(f"--arm {args.arm} (kind {spec['kind']}) does not fit --mode {args.mode}")
    cfg.update({k: getattr(args, k) for k in ("passes", "precision") if getattr(args, k) is not None})
    cfg["grad_accum"] = args.grad_accum or spec.get("grad_accum") or cfg.get("grad_accum", 1)
    cfg["rows"], cfg["dev_rows"] = args.rows, args.dev_rows
    if args.mode == "stage3_exrbf":
        front_spec, back_spec = arms[spec["front"]], arms[spec["back"]]
        if args.front_ckpt is None:
            raise SystemExit("--front-ckpt is required for stage3_exrbf")
        cfg["lr"] = back_spec.get("lr", cfg["lr"]) * cfg["lr_multiplier"]
    else:
        cfg["lr"] = spec.get("lr", cfg["lr"])
        if "noise_sigma" in spec:
            cfg["noise_sigma"] = spec["noise_sigma"]
    if cfg["warmup"] >= cfg["passes"]:
        cfg["warmup"] = max(cfg["passes"] // 2, 1)
    train, dev, norm = data or load_data(args)
    torch.manual_seed(cfg["seed"])
    physical = cfg["batch_size"] // cfg["grad_accum"]
    dev_batches = dev.batches(cfg["batch_size"])
    truth = dev_truth(dev_batches)
    lookup = fit_lookup(train, rows=min(cfg.get("lookup_rows", 0), train.num_rows)) if args.mode in ("stage1", "unified") else None
    front = back = None
    if args.mode == "stage1":
        task = Stage1Task(args.arm, spec, cfg, dev_batches, lookup)
    elif args.mode == "stage2":
        task = Stage2Task(cfg, norm, dev_batches, model=sm.build_net(spec).cuda(), arm=args.arm)
        task.select_key, task.mode = "dev_clean_dft_mae_meV", "stage2"
    elif args.mode == "unified":
        task = UnifiedTask(args.arm, spec, cfg, norm, dev_batches, lookup, truth)
    else:
        front = load_front(front_spec, args.front_ckpt)
        back = load_back(back_spec, args.back_ckpt)
        task = Stage3Task(args.arm, cfg, norm, dev_batches, front, back, truth)
    eng = AmpEngine(task, cfg, args.out / args.arm)
    batches = train.batches(physical, cfg["seed"])
    if args.ready_file:
        args.ready_file.write_text("ready")
    code = finish(eng, task, batches, args, install_stop())
    if code:
        return code
    model = task.model
    model.load_state_dict(torch.load(eng.out / "final_ema.pt", weights_only=False)["model"], strict=True)
    if args.mode == "stage1":
        metrics = m1_metrics(model, dev_batches, lookup)
        inference = sm.strip_aux_state_dict(model.state_dict())
        atomic_torch_save(dict(model=inference, weights="ema", passes=eng.completed, arm=args.arm), eng.out / "final_ema_inference.pt")
        atomic_json_write(dict(arm=args.arm, passes=eng.completed, metrics=metrics, verdict=gate1_verdict(metrics), norm=list(norm),
                               m1_weight_sha256=weight_hash(model), params=sm.inference_params(model)), eng.out / "gate1.json")
        print("GATE1 " + json.dumps(dict(arm=args.arm, mae_ge4=metrics["mae_ge4"], reduction_ge4=metrics["reduction_ge4"],
                                         ce_pair=metrics["ce_pair"])), flush=True)
    elif args.mode == "stage2":
        from eval_gates import gate2
        metrics = gate2(model, dev_batches, norm, controls=True)
        atomic_json_write(dict(arm=args.arm, passes=eng.completed, sigma=cfg["noise_sigma"], m2_weight_sha256=weight_hash(model),
                               norm=list(norm), params=sm.count_params(model), **metrics), eng.out / "gate2.json")
        print("GATE2 " + json.dumps(dict(arm=args.arm, **metrics)), flush=True)
    elif args.mode == "unified":
        params = sm.inference_params(model)
        params = dict(m1_params=params["front"], m2_params=0, **{k: params[k] for k in ("angle_head", "total_inference", "total_with_angle_head")},
                      total_inference_params=params["total_inference"], unified=True)
        distance = m1_metrics(model.distance_view(), dev_batches, lookup)
        write_gate3(eng, task, model, None, dev_batches, norm, truth, params, dict(pass0_distance_metrics=distance))
    else:
        task.assert_frozen()
        counts = sm.inference_params(front, back)
        params = dict(m1_params=counts["front"], angle_head_params=counts["angle_head"], m2_params=counts["back"],
                      total_inference_params=counts["total_inference"], total_with_angle_head=counts["total_with_angle_head"],
                      total_inference=counts["total_inference"], m1_unchanged=True, front_sha256=task.front_sha,
                      front_ckpt_sha256=sha256_file(args.front_ckpt), back_init_ckpt_sha256=sha256_file(args.back_ckpt))
        write_gate3(eng, task, front, back, dev_batches, norm, truth, params, {})
    return 0


if __name__ == "__main__":
    sys.exit(main())
