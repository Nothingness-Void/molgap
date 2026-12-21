"""C1 back-end run on a frozen front with interpolated training distances (the only change against the matched control).

  interp_train.py --m1 F1 --m2 F2 --out DIR [--init-seed 42] [--smoke-rows N] <exrbf_train data flags>

Runs experiments/pcqm_c1_passes40_500k_20261216/back_passes.py (20 passes, batch-order seed 42, as the controls) with one hook:
at each training step every molecule draws q (0 with p 0.8, 1 with p 0.1, U[0.4, 0.6] with p 0.1; molecules without DFT
coordinates keep q = 0) and C1 reads x = (1-q)*x_pred + q*x_true, the 66-number row of exrbf_train.ExpectedRBFDistanceInput
(x_true = [RBF(true DFT distance), entropy 0, std 0], as in pcqm_interp_dist_diag_20261220/qsweep.py). Dev scoring and
inference never see coordinates and use q = 0. --init-seed only builds the backbone shapes: both checkpoints overwrite it.
--smoke-rows N cuts train to N rows and dev to 512 (crash check only). Exit: 0 done, 2 paused.
"""
import argparse
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
P_ONE, P_MID, Q_SEED = 0.1, 0.1, 20261221
FREE_RAM_MIN_GB, VRAM_LIMIT_GB = 3.0, "7.2"


def owner(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def draw_q(count, step, device):
    """q per molecule, reproducible from the step number so a resumed pass draws what an uninterrupted one would."""
    import torch

    gen = torch.Generator().manual_seed(Q_SEED + int(step))
    u, v = torch.rand(count, generator=gen), torch.rand(count, generator=gen)
    q = torch.where(u < 1 - P_ONE - P_MID, 0.0, torch.where(u < 1 - P_MID, 1.0, 0.4 + 0.2 * v))
    return q.to(device)


def install_mix():
    import exrbf_train as ex
    import sidecar
    import torch
    from models import RBF_CENTERS, RBF_MAX

    live, features, loss = {}, ex.ExpectedRBFDistanceInput.features, ex.ExpectedTask.loss

    def mixed_features(self, probs):
        x = features(self, probs)
        batch = live.get("batch")
        if batch is None or not self.training:  # dev scoring and inference: predicted row only
            return x
        graph, i, j = sidecar.pair_index(batch, only_valid=False)
        pos = sidecar.dense_positions(batch)
        distance = (pos[graph, i] - pos[graph, j]).norm(dim=-1)
        scale = RBF_MAX / (RBF_CENTERS - 1)
        rbf = torch.exp(-0.5 * ((distance.clamp(0.0, RBF_MAX)[:, None] - self.centers) / scale).square())
        true = torch.cat((rbf, x.new_zeros(len(distance), 2)), -1)
        q = live["q"][graph][:, None]
        return (1.0 - q) * x + q * true

    def mixed_loss(self, batch, rows, step):
        q = draw_q(batch.num_graphs, step, batch.y.device) * batch.valid_mol.float()
        live.update(batch=batch, q=q)
        try:
            total, metrics = loss(self, batch, rows, step)
        finally:
            live.clear()
        return total, dict(metrics, q_mean=q.mean(), q_one_frac=(q == 1).float().mean(),
                           q_mid_frac=((q > 0) & (q < 1)).float().mean())

    ex.ExpectedRBFDistanceInput.features, ex.ExpectedTask.loss = mixed_features, mixed_loss
    identity = ex.ExpectedTask.identity  # a resume under another mix recipe must fail
    mix = dict(p_one=P_ONE, p_mid=P_MID, mid_range=[0.4, 0.6], q_seed=Q_SEED, level="feature_row_66")
    ex.ExpectedTask.identity = lambda self: dict(identity(self), interp_train=mix)


def install_watchdog():
    """Host RAM floor and whole-card VRAM limit on the engine's own guard hook (every 100 steps)."""
    import engine
    import psutil

    os.environ.setdefault("TGT_VRAM_LIMIT_GB", VRAM_LIMIT_GB)
    parent = engine.Engine.guard

    def guard(self):
        free = psutil.virtual_memory().available / 1e9
        if free < FREE_RAM_MIN_GB:
            raise MemoryError(f"Watchdog: host RAM free {free:.1f} GB < {FREE_RAM_MIN_GB} GB")
        parent(self)

    engine.Engine.guard = guard


def install_smoke_cut(rows):
    import sidecar

    load = sidecar.Cohort.__init__

    def cut(self, *args, **kwargs):
        load(self, *args, rows=rows if args[2] == "train" else 512, **kwargs)
        if args[2] != "train":
            self.labels = self.labels[:self.num_rows]  # the trainer scores against dev.labels

    sidecar.Cohort.__init__ = cut


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m1", type=Path, required=True)
    parser.add_argument("--m2", type=Path, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--init-seed", type=int, default=42)
    parser.add_argument("--passes", type=int, default=20, help="smoke only")
    parser.add_argument("--smoke-rows", type=int)
    args, rest = parser.parse_known_args(argv)
    chain = owner(EXPERIMENTS / "pcqm_polar_h_replicate_500k_20261216" / "polar_chain.py", "polar_chain")
    chain.INIT_SEED = args.init_seed
    chain.patch(None)  # models.bare_backbone() needs a recipe since U6; weights are overwritten by both checkpoints
    install_mix()
    install_watchdog()
    if args.smoke_rows:
        install_smoke_cut(args.smoke_rows)
    back = owner(EXPERIMENTS / "pcqm_c1_passes40_500k_20261216" / "back_passes.py", "back_passes")
    return back.main(["--passes", str(args.passes), "--seed", "42", "--m1", str(args.m1), "--m2", str(args.m2),
                      "--out", args.out, *rest])


if __name__ == "__main__":
    raise SystemExit(main())
