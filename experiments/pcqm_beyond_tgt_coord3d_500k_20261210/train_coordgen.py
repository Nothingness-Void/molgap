"""Gate 2A trainer entry (platforms/local adapter contract: --config <path>).

Trains CoordGen on train rows [0, 500000) with O(3)-invariant geometry losses, evaluates the last EMA on the 50K dev rows
[500000, 550000) once at the end (gate2a.json). Per-pass dev numbers are a 20% size-stratified subset, logged only.
Smoke/overrides: --out, --rows, --dev-rows, --passes. Without --out, outputs go to <experiment>/<arm_id>/.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import coordgen as cg  # noqa: E402  (sets CUBLAS env, adds the sibling TGT experiment to sys.path)

import torch  # noqa: E402

import engine  # noqa: E402  (sibling TGT experiment: size-sorted batches, EMA, atomic checkpoints, telemetry)
from sidecar import Cohort, sidecar_shards  # noqa: E402

SOURCE = ("coordgen.py", "train_coordgen.py", "eval_gate2a.py")


def own_source_sha():
    digest = hashlib.sha256()
    for name in SOURCE:
        digest.update((HERE / name).read_bytes())
    return digest.hexdigest()


class AmpEngine(engine.Engine):
    """Baseline Engine with fp16 autocast + GradScaler around the encoder (decoder/loss are fp32 inside the loss).
    Scaler-skipped steps touch neither EMA nor the optimizer; dev evaluation stays strict FP32."""

    def __init__(self, task, cfg, out):
        self.amp = bool(cfg.get("amp", True))
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.skipped = 0
        super().__init__(task, cfg, out)

    def state(self):
        return dict(super().state(), scaler=self.scaler.state_dict(), skipped=self.skipped)

    def resume(self):
        super().resume()
        saved = torch.load(self.last, map_location="cpu", weights_only=False)
        self.scaler.load_state_dict(saved["scaler"])
        self.skipped = saved["skipped"]

    def step(self, batch, rows, epoch, index, global_step):
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            loss, metrics = self.task.loss(batch, rows, epoch * 1_000_000 + index)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(self.params, self.cfg["clip"])
        before = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        if self.amp and self.scaler.get_scale() < before:  # overflow: step skipped by the scaler
            self.skipped += 1
            norm = torch.zeros_like(norm)
        else:
            with torch.no_grad():
                self.ema.decay = min(self.cfg["ema"], (1.0 + global_step) / (10.0 + global_step))
                self.ema.update(self.model)
        return loss.detach(), norm, metrics


class CoordTask:
    log_live = False

    def __init__(self, cfg, model, dev_subset):
        self.cfg, self.model, self.dev = cfg, model, dev_subset

    def identity(self):
        return dict(stage="gate2a_coordgen", model_cfg=self.model.cfg, best_of=self.cfg["best_of"], loss_weights=cg.LOSS_WEIGHTS,
                    own_source_sha256=own_source_sha())

    def extra_state(self):
        return {}

    def load_extra_state(self, state):
        pass

    def loss(self, batch, rows, step):
        loss, terms = cg.training_loss(self.model, batch, best_of=self.cfg["best_of"])
        return loss, terms

    @torch.no_grad()
    def evaluate(self):
        self.model.eval()
        accs = [cg.batch_geometry(self.model, engine.to_device(cpu))[0] for cpu, _ in self.dev]
        m = cg.merge_geometry(accs)
        keep = ("mae_spd1", "mae_spd2", "mae_spd3", "mae_spd4", "mae_spd5plus", "mae_all_near", "clash_lt1.2_rate", "overlap_lt0.3_mol_rate", "rmsd_o3_mean")
        return {"dev20_" + k: m[k] for k in keep}


def build_model(cfg):
    return cg.CoordGen(**cfg["model"]).cuda()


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
                clip=cfg["clip"], warmup=cfg["warmup"], min_lr=cfg["min_lr"], passes=cfg["passes"], precision="fp32", amp=cfg.get("amp", True),
                rows=args.rows, dev_rows=args.dev_rows)
    if ecfg["warmup"] >= ecfg["passes"]:
        ecfg["warmup"] = max(ecfg["passes"] // 2, 1)
    cg.strict_fp32()
    import molgap
    print("PREFLIGHT " + json.dumps(dict(molgap_file=molgap.__file__, **engine.preflight(),
                                         tf32=[torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32])), flush=True)
    shards = sidecar_shards(engine.LOCAL["sidecar_dir"], engine.LOCAL["train_manifest"], engine.LOCAL["dev_manifest"], engine.LOCAL["dev_dir"])
    train = Cohort(engine.LOCAL["fixed"], shards, "train", rows=args.rows)
    dev = Cohort(engine.LOCAL["fixed"], shards, "development", rows=args.dev_rows)
    torch.manual_seed(cfg["seed"])
    model = build_model(cfg)
    print(f"PARAMETERS {cg.parameter_count(model)}", flush=True)
    dev_batches = dev.batches(cfg["batch_size"])
    task = CoordTask(cfg, model, dev_batches[::cfg["dev_subset_stride"]])
    eng = AmpEngine(task, {**ecfg, "model_cfg": model.cfg}, out)
    batches = train.batches(cfg["batch_size"], cfg["seed"])
    code = engine.finish(eng, task, batches, argparse.Namespace(deterministic=False, wall_seconds=args.wall_seconds), engine.install_stop())
    if code == 0 and not args.no_final_eval:
        import eval_gate2a
        del dev_batches, batches, train
        eval_gate2a.run(eng.out / "final_ema.pt", eng.out, args.dev_rows, latency=not args.no_latency)
    return code


if __name__ == "__main__":
    sys.exit(main())
