"""Front arm `polar-hreg`: the stored polar-H M1 recipe plus the full-scale H auxiliary heads.

  fast_run.py --compile -- polar_hreg_front.py --init-seed S --h-sidecar DIR --out DIR [stage1_train data flags]

The run goes through polar_chain.py --stage m1 --polar-h OVERLAY, i.e. the route of the replicate's polar lane. Added,
as in pcqm_front_hreg_500k_20261224/hreg_front.py: heads T1-T4 on the pair output and their loss terms (weight 1.0).
The distance CE still covers every pair, H nodes included. The added H nodes get no T1-T4 target: the four targets are
built on the heavy atoms only, against all sidecar hydrogens, and are those of the heavy-topology front. Writes
<out>/M1_molmean/front_ema.pt, the final EMA without the heads. Exit: 0 done, 2 paused.
"""
import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.with_name("pcqm_front_hreg_500k_20261224")))
sys.path.append(str(HERE.with_name("pcqm_stack_polar_half_500k_20261223")))
sys.dont_write_bytecode = True

import hreg_front as hreg  # noqa: E402  # engine before torch; heads, H store, export, full-scale objective

import numpy as np  # noqa: E402
import torch  # noqa: E402

import sidecar  # noqa: E402
import stack_chain  # noqa: E402  # registered overlay hash and added-node counts

OVERLAY = Path("D:/molgap-artifacts/polar-h-replicate-20261216/dataset/polar_h_550k.pt")


def heavy_view(batch, counts):
    """(view, width): the heavy atoms of a polar-H batch. They come first in every molecule; `batch` is not changed."""
    layout = batch.execution_layout
    mask, flat = layout["mask"], layout["flat_index"]
    counts = torch.from_numpy(counts).to(mask.device)
    width = int(counts.max())
    graph, local = flat // mask.shape[1], flat % mask.shape[1]
    keep = local < counts[graph]
    view = argparse.Namespace(
        x=batch.x[keep], batch=graph[keep], valid_mol=batch.valid_mol,
        execution_layout=dict(mask=torch.arange(width, device=mask.device) < counts[:, None],
                              flat_index=graph[keep] * width + local[keep]))
    return view, width


class HeavyTargets:
    """FullHStore.targets for a polar-H batch: the unchanged code, run on the heavy atoms."""

    def __init__(self, store):
        self.store, self.sha = store, store.sha

    def targets(self, batch, rows, dense, far):
        ptr = self.store.heavy  # heavy-atom node pointer of the train cohort
        view, width = heavy_view(batch, ptr[rows + 1] - ptr[rows])
        return self.store.targets(view, rows, dense[:, :width], far[:, :width, :width])


def keep_heavy_topology():
    """Call before polar_chain patches the cohort loader: it then wraps this one, which keeps the heavy arrays."""
    load = sidecar.Cohort.__init__

    def load_keeping_heavy(self, *args, **kwargs):
        load(self, *args, **kwargs)
        self.heavy_x, self.heavy_xptr = self.x, self.xptr

    sidecar.Cohort.__init__ = load_keeping_heavy


def patch(h_dir):
    """Patch the cohort loader and the names stage1_train looks up at call time."""
    import stage1_train

    keep_heavy_topology()
    load_data, task_class, loaded = stage1_train.load_data, stage1_train.Stage1Task, {}

    def load_with_h(args):
        train, dev, norm = load_data(args)
        for cohort in (train, dev):
            added = int(cohort.xptr[-1] - cohort.heavy_xptr[-1])
            if added != stack_chain.H_ADDED[cohort.role]:
                raise RuntimeError(f"Polar-H nodes of {cohort.role}: added {added}")
            print(f"POLAR_H_CHECK {cohort.role} added={added}", flush=True)
        store = hreg.h_store(h_dir, train.heavy_xptr, train.valid, Path(args.sidecar_dir) / "manifest.json")
        hreg.check_alignment(store, train.heavy_x, train.heavy_xptr, train.valid)
        del train.heavy_x, dev.heavy_x
        loaded["h"] = HeavyTargets(store)
        return train, dev, norm

    class PolarHregTask(task_class):
        def __init__(self, arm, dev_batches, lookup):
            super().__init__(arm, dev_batches, lookup)
            hreg.add_heads(self.model)

        def identity(self):
            sources = dict(polar_hreg_front=Path(__file__), hreg_front=Path(hreg.__file__),
                           train_m1_full_ims=Path(hreg.full.__file__))
            return dict(super().identity(), h_weight=hreg.H_WEIGHT, h_manifest_sha256=loaded["h"].sha,
                        polar_h=stack_chain.OVERLAY_SHA, init_seed=hreg.polar_chain.INIT_SEED,
                        h_source_sha256={name: hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                                         for name, path in sources.items()})

        def loss(self, batch, rows, step):
            total, ce = hreg.full.M1WithH.objective(self.model, batch, rows, loaded["h"], hreg.H_WEIGHT)
            return total, dict(ce_molmean=ce, h_aux=total.detach() - ce, loss_total=total.detach())

    stage1_train.load_data, stage1_train.Stage1Task = load_with_h, PolarHregTask


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--init-seed", type=int, required=True, help="backbone init seed of the stored polar lane")
    parser.add_argument("--h-sidecar", type=Path, required=True, help="h_manifest.json directory, rows [0, 500000)")
    parser.add_argument("--out", type=Path, required=True)
    args, rest = parser.parse_known_args(argv)
    if sidecar.sha256_file(OVERLAY) != stack_chain.OVERLAY_SHA:
        raise ValueError(f"Not the registered polar-H overlay: {OVERLAY}")
    patch(args.h_sidecar)
    code = hreg.polar_chain.main(["--stage", "m1", "--init-seed", str(args.init_seed), "--polar-h", str(OVERLAY),
                                  "--out", str(args.out), *rest])
    if code == 0:
        hreg.export(args.out / "M1_molmean")
    import fast_backbone

    print(f"COMPILE unique_graphs={fast_backbone.compile_count()}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
