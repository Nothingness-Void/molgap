"""Front arm `hreg`: the replicate's heavy M1 lane (M1_molmean, 35 passes) plus the full-scale H auxiliary heads.

  fast_run.py --compile -- hreg_front.py --init-seed S --h-sidecar DIR --out DIR [stage1_train data flags]

The run goes through polar_chain.py --stage m1 without --polar-h, i.e. the route of the replicate's heavy lane. Two
things are added: four heads (T1-T4) on the pair output and their loss terms, taken unchanged from
pcqm_tgt_m1_full_hreg_ims_20261205/train_m1_full_ims.py (weight H_WEIGHT). Writes <out>/M1_molmean/front_ema.pt, the
final EMA without the heads (pure 2D, loads strictly into TGTNet("m1")). Exit: 0 done, 2 paused.
"""
import argparse
import hashlib
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FULL_TOPOLOGY = Path("D:/molgap-data/pcqm_full_train_v1/manifest.json")  # the H builder's --topology
H_WEIGHT, ROWS, HEAD_TENSORS = 1.0, 500_000, 16

sys.path[:0] = [str(HERE.with_name("pcqm_polar_h_replicate_500k_20261216")), str(ROOT / "src")]
sys.dont_write_bytecode = True

import polar_chain  # noqa: E402  # engine before torch; top-level models and sidecar

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

import models  # noqa: E402

sys.path.append(str(ROOT))
# The full-scale trainer imports the IMS store module, whose own imports are no longer on this branch. Only its H
# store and objective are used here, and neither touches that module.
p1_stub = types.ModuleType("experiments.pcqm_gptrans_p1_full_20261201.run")
p1_stub.DFTStore, p1_stub.configure_a100_fast_mode = object, None
sys.modules[p1_stub.__name__] = p1_stub
from experiments.pcqm_tgt_m1_full_hreg_ims_20261205 import train_m1_full_ims as full  # noqa: E402

from molgap.training_reproducibility import atomic_torch_save, sha256_file  # noqa: E402


def add_heads(model):
    """The heads of full.M1WithH, added to the top-level TGTNet after its own (seeded) construction."""
    model.h_heads = nn.ModuleList(nn.Sequential(nn.LayerNorm(32), nn.Linear(32, width))
                                  for width in (32, 32, 1, 1)).to(next(model.parameters()).device)
    return model


def h_store(directory, ptr, valid, sidecar_manifest):
    """full.FullHStore bound to the loaded 500K heavy sidecar and the topology the H builder used."""
    shim = argparse.Namespace(
        num_graphs=ROWS, num_nodes=int(ptr[-1]), node_ptr_cpu=torch.from_numpy(np.asarray(ptr)),
        valid=torch.from_numpy(np.asarray(valid)),
        identity=dict(sidecar_sha256=sha256_file(sidecar_manifest), topology_sha256=sha256_file(FULL_TOPOLOGY)))
    return full.FullHStore(Path(directory), shim)


def check_alignment(store, x, ptr, valid):
    """Per heavy atom, the number of sidecar hydrogens equals the OGB H-count feature of the loaded topology."""
    atoms = int(ptr[-1])
    counts = np.diff(store.h)
    first_atom = np.repeat(np.asarray(ptr[:-1]), counts)
    found = np.bincount(first_atom + store.parent.astype(np.int64), minlength=atoms)
    molecule_valid = np.repeat(store.valid, np.diff(ptr))
    if not np.array_equal(store.valid, valid[: len(store.valid)]) or len(found) != atoms:
        raise ValueError("H sidecar validity or size differs from the loaded cohort")
    bad = int((found[molecule_valid] != np.asarray(x[:atoms, 4])[molecule_valid]).sum())
    if bad:
        raise ValueError(f"H counts differ from the topology on {bad} heavy atoms")
    print(f"H_CHECK rows {len(store.valid)} heavy atoms {atoms} H {len(store.parent)} mismatches 0", flush=True)


def export(folder):
    """final_ema.pt without the heads -> front_ema.pt; strict load into the plain inference network."""
    saved = torch.load(folder / "final_ema.pt", map_location="cpu", weights_only=False)
    stripped = {k: v for k, v in saved["model"].items() if not k.startswith("h_heads.")}
    if len(saved["model"]) - len(stripped) != HEAD_TENSORS:
        raise ValueError("The final EMA does not hold the four H heads")
    models.TGTNet("m1").load_state_dict(stripped, strict=True)
    atomic_torch_save(folder / "front_ema.pt", dict(
        model=stripped, weights="ema", passes=saved["passes"], identity=saved["identity"],
        stripped_from_sha256=sha256_file(folder / "final_ema.pt")))
    print(f"FRONT_EXPORT passes={saved['passes']} {folder / 'front_ema.pt'}", flush=True)


def patch(h_dir):
    """Patch the names stage1_train looks up at call time: its data load and its task."""
    import stage1_train

    load_data, task_class, loaded = stage1_train.load_data, stage1_train.Stage1Task, {}

    def load_with_h(args):
        train, dev, norm = load_data(args)
        store = h_store(h_dir, train.xptr, train.valid, Path(args.sidecar_dir) / "manifest.json")
        check_alignment(store, train.x, train.xptr, train.valid)
        loaded["h"] = store
        return train, dev, norm

    class HregTask(task_class):
        def __init__(self, arm, dev_batches, lookup):
            super().__init__(arm, dev_batches, lookup)
            add_heads(self.model)

        def identity(self):
            return dict(super().identity(), h_weight=H_WEIGHT, h_manifest_sha256=loaded["h"].sha,
                        h_source_sha256={name: hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                                         for name, path in (("hreg_front.py", Path(__file__)),
                                                            ("train_m1_full_ims.py", Path(full.__file__)))})

        def loss(self, batch, rows, step):
            total, ce = full.M1WithH.objective(self.model, batch, rows, loaded["h"], H_WEIGHT)
            return total, dict(ce_molmean=ce, h_aux=total.detach() - ce, loss_total=total.detach())

    stage1_train.load_data, stage1_train.Stage1Task = load_with_h, HregTask


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--init-seed", type=int, required=True, help="backbone init seed of the stored heavy lane")
    parser.add_argument("--h-sidecar", type=Path, required=True, help="h_manifest.json directory, rows [0, 500000)")
    parser.add_argument("--out", type=Path, required=True)
    args, rest = parser.parse_known_args(argv)
    patch(args.h_sidecar)
    code = polar_chain.main(["--stage", "m1", "--init-seed", str(args.init_seed), "--out", str(args.out), *rest])
    if code == 0:
        export(args.out / "M1_molmean")
    import fast_backbone

    print(f"COMPILE unique_graphs={fast_backbone.compile_count()}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
