"""Cure Alpha trainer entry (platforms/local adapter contract: --config <path>).

Trains SpectralPath-GramNet v2 (~1.435M params, strict FP32, TF32 off) on train rows [0, 500000) with O(3)/reflection-invariant
losses (twin-automorphism-aligned on the refined coordinates), then evaluates the last EMA once on the 50K dev rows [500000, 550000) (gate2a_v2_cure_alpha.json). Per-pass dev numbers are a 20%
size-stratified subset, logged only. Smoke/overrides: --out, --rows, --dev-rows, --passes. Without --out outputs go to <experiment>/<arm_id>/.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spectralpath as sp  # noqa: E402  (sets CUBLAS env before torch loads, adds the sibling TGT experiment to sys.path)
import geometry as geo  # noqa: E402
import losses  # noqa: E402

import torch  # noqa: E402

import data  # noqa: E402
import engine  # noqa: E402  (sibling TGT experiment: size-sorted batches, EMA, atomic checkpoints, telemetry)

SOURCE = ("topo_prep.py", "spectral.py", "spectralpath.py", "losses.py", "geometry.py", "data.py", "train_spectralpath.py", "eval_v2.py")


def own_source_sha():
    digest = hashlib.sha256()
    for name in SOURCE:
        digest.update((HERE / name).read_bytes())
    return digest.hexdigest()


class GramTask:
    log_live = False

    def __init__(self, cfg, model, dev_subset):
        self.cfg, self.model, self.dev = cfg, model, dev_subset

    def identity(self):
        return dict(stage="gate2a_v2_cure_alpha", model_cfg=self.model.cfg, loss_weights=losses.WEIGHTS, own_source_sha256=own_source_sha())

    def extra_state(self):
        return {}

    def load_extra_state(self, state):
        pass

    def loss(self, batch, rows, step):
        epoch = step // 1_000_000
        return losses.training_loss(self.model, batch, losses.unproj_weight_at(epoch, self.cfg["passes"]))

    @torch.no_grad()
    def evaluate(self):
        """Dev 20% size-stratified subset (logged only): refined X metrics (served geometry) + K_+ d_+ overlap/SPD4 as secondary columns."""
        self.model.eval()
        accs, plus = [], []
        for cpu, _ in self.dev:
            batch = engine.to_device(cpu)
            out = self.model(batch)
            aut = batch.execution_layout["topo"]["n_aut"] > 1
            accs.append(geo.accumulate(geo.pair_dist(out["x"]), out["x"], batch, aut))
            plus.append(geo.accumulate(out["d_plus"], out["x"], batch, aut))
        m, p = geo.merge(accs)["all"], geo.merge(plus)["all"]
        keep = ("mae_spd1", "mae_spd2", "mae_spd3", "mae_spd4", "mae_spd5plus", "mae_all_near", "clash_lt1.2_rate", "overlap_lt0.3_mol_rate", "rmsd_o3_mean")
        return {**{"dev20_" + k: m[k] for k in keep}, "dev20_plus_mae_spd4": p["mae_spd4"], "dev20_plus_overlap_lt0.3_mol_rate": p["overlap_lt0.3_mol_rate"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--rows", type=int, default=None, help="smoke: first N train molecules")
    ap.add_argument("--dev-rows", type=int, default=None, help="smoke: first N dev molecules")
    ap.add_argument("--passes", type=int, default=None)
    ap.add_argument("--wall-seconds", type=float, default=0)
    ap.add_argument("--no-final-eval", action="store_true")
    ap.add_argument("--no-latency", action="store_true")
    args = ap.parse_args(argv)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    out = args.out or (HERE / cfg["arm_id"])
    if args.passes:
        cfg["passes"] = args.passes
    ecfg = dict(seed=cfg["seed"], batch_size=cfg["batch_size"], lr=cfg["lr"], weight_decay=cfg["weight_decay"], ema=cfg["ema"],
                clip=cfg["clip"], warmup=cfg["warmup"], min_lr=cfg["min_lr"], passes=cfg["passes"], precision="fp32",
                rows=args.rows, dev_rows=args.dev_rows)
    if ecfg["warmup"] >= ecfg["passes"]:
        ecfg["warmup"] = max(ecfg["passes"] // 2, 1)
    sp.strict_fp32()
    import molgap
    print("PREFLIGHT " + json.dumps(dict(molgap_file=molgap.__file__, **engine.preflight(),
                                         tf32=[torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32])), flush=True)
    train, dev = data.load("train", rows=args.rows), data.load("development", rows=args.dev_rows)
    torch.manual_seed(cfg["seed"])
    model = sp.SpectralPathGramNet(**cfg["model"]).cuda()
    print(f"PARAMETERS {sp.parameter_count(model)}", flush=True)
    dev_batches = dev.batches(cfg["batch_size"])
    task = GramTask(cfg, model, dev_batches[::cfg["dev_subset_stride"]])
    eng = engine.Engine(task, {**ecfg, "model_cfg": model.cfg}, out)
    batches = train.batches(cfg["batch_size"], cfg["seed"])
    code = engine.finish(eng, task, batches, argparse.Namespace(deterministic=False, wall_seconds=args.wall_seconds), engine.install_stop())
    if code == 0 and not args.no_final_eval:
        import eval_v2
        del dev_batches, batches, train
        eval_v2.run(eng.out / "final_ema.pt", eng.out, args.dev_rows, latency=not args.no_latency)
    return code


if __name__ == "__main__":
    sys.exit(main())
