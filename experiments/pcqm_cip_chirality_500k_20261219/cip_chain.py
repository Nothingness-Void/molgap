"""CIP-chirality chain: the 35-pass front M1 and the 20-pass frozen-front C1 of the short35 control, with ONE change:
OGB atom feature column 1 (the RDKit CW/CCW tag, which depends on SMILES atom order) is replaced by the CIP R/S label.

  python cip_chain.py [--out DIR] [--step front|c1|all]      queued as one local_sched job; every step resumes from its own checkpoint
  python cip_chain.py --stage front|c1 --out DIR [--smoke-rows N] [--passes P] [--wall-seconds S] [--m1 F --m2 F]   (a single stage)

Slot map (embedding table unchanged): R/r -> 1 (the CW slot), S/s -> 2 (the CCW slot), none -> 0. The labels come from
cip_labels.py (cache outside git). The cohorts are patched where they load (sidecar.Cohort), so front and C1 read the same
column, and nothing else differs from the control: seed 42, batch order, dropout stream, 35 and 20 passes, init seed 42,
the accepted M2_sigma015 as the C1 start. The front init is the polar_chain seeded builder with seed 42 (bit-identical to the
control's backbone, see check_cip.py).
Watchdog: abort (MemoryError, "Watchdog: host RAM", so local_sched requeues and the stage resumes) when free host RAM < 3 GB;
abort when the whole card is above 7.2 GB (TGT_VRAM_LIMIT_GB). No tail row is read: cohorts are rows [0, 550000).
"""
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
POLAR = HERE.with_name("pcqm_polar_h_replicate_500k_20261216") / "polar_chain.py"
BACK = HERE.with_name("pcqm_c1_passes40_500k_20261216") / "back_passes.py"
FRONT_PASSES, C1_PASSES, SEED = 35, 20, 42
ARTIFACTS = Path("D:/molgap-artifacts")
DEFAULT_OUT = ARTIFACTS / "cip-chirality-20261219" / "run_s42"
FREE_RAM_MIN_GB, VRAM_LIMIT_GB = 3.0, "7.2"
CHIRAL_COLUMN = 1
M2 = ARTIFACTS / "tgt-neural-dist-500k-20261204/retrieved_stage2_v1/tgt_m2_500k/M2_sigma015/final_ema.pt"  # accepted, sha pinned by the owner


def owner(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # imports engine first, then torch
    return module


def labels_sha():
    import cip_labels

    return hashlib.sha256((cip_labels.OUT / "cip_labels_550k.npz").read_bytes()).hexdigest()


def install_cip(report=None):
    """Replace column 1 of every cohort's atom features by the CIP slot. Alignment is checked against the shard tags."""
    import numpy as np
    import sidecar

    import cip_labels

    cip, tag, ptr = cip_labels.load()
    load = sidecar.Cohort.__init__

    def patched(self, *args, **kwargs):
        load(self, *args, **kwargs)
        molecules, start = len(self.labels), self.start  # labels are the full shard rows here
        if not np.array_equal(np.diff(ptr[start:start + molecules + 1]), np.diff(self.xptr)):
            raise ValueError(f"CIP cache atom counts differ from the {self.role} shards")
        part = slice(int(ptr[start]), int(ptr[start + molecules]))
        shard = self.x[:, CHIRAL_COLUMN]
        differs = int((shard != tag[part]).sum())
        if differs:
            raise ValueError(f"{differs} shard chiral tags differ from the SMILES tags ({self.role}); labels are misaligned")
        new = self.x.copy()
        new[:, CHIRAL_COLUMN] = cip[part]
        changed = int((new[:, CHIRAL_COLUMN] != self.x[:, CHIRAL_COLUMN]).sum())
        self.x = new
        info = dict(role=self.role, rows=molecules, atoms=int(len(shard)), tagged=int((shard > 0).sum()),
                    cip_labelled=int((new[:, CHIRAL_COLUMN] > 0).sum()), changed=changed)
        print("CIP_FEATURE " + json.dumps(info), flush=True)
        if report is not None:
            report.append(info)

    sidecar.Cohort.__init__ = patched


def smoke_cohorts(rows):
    import sidecar

    load = sidecar.Cohort.__init__

    def cut(self, *args, rows=None, **kwargs):
        load(self, *args, rows=rows or smoke_rows, **kwargs)
        self.labels = self.labels[:self.num_rows]  # the owner trainers score against cohort.labels

    smoke_rows = rows
    sidecar.Cohort.__init__ = cut


def install_watchdog():
    """Local watchdog on the engine's own guard hook (every 100 steps): free host RAM and whole-card VRAM."""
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


def add_identity(cls, extra):
    original = cls.identity
    cls.identity = lambda self: dict(original(self), **extra)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--step", choices=("front", "c1", "all"), default="all")
    parser.add_argument("--stage", choices=("front", "c1"), help="run one stage in this process (smoke or resume)")
    parser.add_argument("--passes", type=int, help="smoke only; default 35 (front) or 20 (c1)")
    parser.add_argument("--smoke-rows", type=int)
    parser.add_argument("--m1", type=Path)
    parser.add_argument("--m2", type=Path)
    args, rest = parser.parse_known_args(argv)
    out = args.out
    if args.stage is None:
        return all_steps(out, args.step, rest)

    chain = owner(POLAR, "polar_chain")
    chain.INIT_SEED = SEED
    chain.patch(None)  # models.bare_backbone() needs a recipe since U6: seeded builder, seed 42
    install_cip()
    install_watchdog()
    if args.smoke_rows:
        smoke_cohorts(args.smoke_rows)
    extra = dict(chirality=dict(feature="cip_rs_v1", labels_sha256=labels_sha(), slot_map="R/r->1 S/s->2 none->0"))
    if args.stage == "front":
        import stage1_train

        add_identity(stage1_train.Stage1Task, extra)
        return stage1_train.main(["--arm", "M1_molmean", "--passes", str(args.passes or FRONT_PASSES),
                                  "--out", str(out / "front"), *rest])

    import exrbf_train
    import torch

    front = torch.load(args.m1, map_location="cpu", weights_only=False)
    if args.passes is None and front["passes"] != FRONT_PASSES:
        raise ValueError(f"Front has {front['passes']} passes, expected {FRONT_PASSES}")
    if front["identity"]["task"].get("chirality") != extra["chirality"]:
        raise ValueError("Front checkpoint was not trained on the CIP feature")
    add_identity(exrbf_train.ExpectedTask, extra)
    return owner(BACK, "back_passes").main(["--passes", str(args.passes or C1_PASSES), "--seed", str(SEED),
                                            "--m1", str(args.m1), "--m2", str(args.m2), "--out", str(out / "c1"), *rest])


def all_steps(out, step, rest):
    front = out / "front" / "M1_molmean" / "final_ema.pt"
    c1 = out / "c1" / "C1_exrbf_frozen" / "gate3_cloud.json"
    m2 = M2
    env = dict(os.environ, PYTHONUTF8="1", TGT_VRAM_LIMIT_GB=os.environ.get("TGT_VRAM_LIMIT_GB", VRAM_LIMIT_GB))
    plan = []
    if step in ("front", "all"):
        plan.append(("front", front.parent / "gate1.json", ["--stage", "front"]))
    if step in ("c1", "all"):
        plan.append(("c1", c1, ["--stage", "c1", "--m1", str(front), "--m2", str(m2)]))
    for name, marker, flags in plan:
        if marker.exists():
            print(f"skip {name}: {marker} exists", flush=True)
            continue
        code = subprocess.call([sys.executable, "-B", "-u", __file__, "--out", str(out), *flags, *rest], env=env)
        if code:
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
