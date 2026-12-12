"""Stage-1 M1 front half with xtb auxiliary heads (training-time only). Same recipe as the accepted M1.

  aux_front.py --out DIR [--rows 250000] [--aux-weight 1.0] [--passes 60] [--labels aux_labels_250000.npz]
Heads read the final pair stream only, so inference stays pure 2D and the distance path is unchanged.
"""
import sys
from pathlib import Path

MAIN = Path("D:/文档/molgap/experiments/pcqm_tgt_neural_dist_500k_20261204")
sys.path.insert(0, str(MAIN))
sys.path.insert(0, "D:/文档/molgap/src")
import engine  # noqa: E402  (sets CUBLAS_WORKSPACE_CONFIG before torch)
import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from engine import Engine, add_data_args, finish, install_stop, load_config, load_data, merge_args, preflight  # noqa: E402
from eval_gates import fit_lookup, m1_metrics  # noqa: E402
from models import TGTNet, molecule_mean_ce  # noqa: E402
from sidecar import pair_index, packed_indices, true_bins  # noqa: E402
from stage1_train import Stage1Task  # noqa: E402

ART = "D:/molgap-artifacts/electronic-aux-20261212"


class AuxNet(TGTNet):
    def __init__(self):
        super().__init__("m1")
        c = self.backbone.pair_channels
        self.aux_node = nn.Sequential(nn.Linear(2 * c, 64), nn.GELU(), nn.Linear(64, 4))
        self.aux_bond = nn.Sequential(nn.Linear(c, 32), nn.GELU(), nn.Linear(32, 1))
        self.aux_graph = nn.Linear(c, 8)


class Labels:
    """Flat aligned xtb labels with the per-molecule offsets of the fixed topology shards."""

    def __init__(self, path, rows):
        z = np.load(path)
        assert len(z["n_heavy"]) >= rows
        self.usable = z["usable"][:rows]
        nh, nb = z["n_heavy"][:rows], z["n_bond"][:rows]
        self.aptr, self.bptr = np.r_[0, nh.cumsum()], np.r_[0, nb.cumsum()]
        na, nbond = self.aptr[-1], self.bptr[-1]
        node = np.column_stack([z["q_group"][:na], z["q_atom"][:na], np.sqrt(z["homo_w"][:na]), np.sqrt(z["lumo_w"][:na])])
        self.nmean, self.nstd = node.mean(0), node.std(0) + 1e-6
        self.node = ((node - self.nmean) / self.nstd).astype(np.float32)
        bond = z["bond"][:nbond]
        self.bmean, self.bstd = float(bond[:, 2].mean()), float(bond[:, 2].std()) + 1e-6
        self.bond_ij = bond[:, :2].astype(np.int64)
        self.bond_w = ((bond[:, 2] - self.bmean) / self.bstd).astype(np.float32)
        scal = z["scal"][:rows]
        self.smean, self.sstd = scal.mean(0), scal.std(0) + 1e-6
        self.scal = ((scal - self.smean) / self.sstd).astype(np.float32)

    def batch(self, rows, device):
        ai, aptr = packed_indices(self.aptr, rows)
        bi, bptr = packed_indices(self.bptr, rows)
        graph = np.repeat(np.arange(len(rows)), np.diff(bptr))
        t = lambda a: torch.from_numpy(a).to(device)  # noqa: E731
        return dict(node=t(self.node[ai]), bond_g=t(graph), bond_ij=t(self.bond_ij[bi]), bond_w=t(self.bond_w[bi]),
                    scal=t(self.scal[rows]), usable=t(self.usable[rows]))


class AuxTask(Stage1Task):
    def __init__(self, arm, dev_batches, lookup, labels, weight):
        super().__init__(arm, dev_batches, lookup)
        self.model = AuxNet().cuda()
        self.labels, self.weight = labels, weight

    def identity(self):
        return dict(arm=self.arm, weighting=self.weighting, aux_weight=self.weight)

    def loss(self, batch, rows, step):
        _, pair = self.model(batch)
        g, i, j = pair_index(batch)
        distance, bins = true_bins(batch, g, i, j)
        logits = self.model.logits(pair, g, i, j)
        molmean, pairmean = molecule_mean_ce(logits, bins, g, batch.num_graphs, None)
        lab = self.labels.batch(rows, pair.device)
        use = lab["usable"]
        layout = batch.execution_layout
        mask = layout["mask"]
        table = pair.permute(0, 2, 3, 1)                                   # (B, L+1, L+1, C)
        atoms = table[:, 1:, 1:]                                           # (B, L, L, C)
        diag = atoms.diagonal(dim1=1, dim2=2).permute(0, 2, 1)             # (B, L, C)
        rowmean = (atoms * mask[:, None, :, None]).sum(2) / mask.sum(1)[:, None, None]
        flat = layout["flat_index"]
        feat = torch.cat([diag, rowmean], -1).reshape(-1, 2 * diag.shape[-1])[flat]   # packed atom order
        atom_use = use[batch.batch]
        node_loss = F.smooth_l1_loss(self.model.aux_node(feat)[atom_use], lab["node"][atom_use], beta=0.5)
        sym = 0.5 * (atoms[lab["bond_g"], lab["bond_ij"][:, 0], lab["bond_ij"][:, 1]]
                     + atoms[lab["bond_g"], lab["bond_ij"][:, 1], lab["bond_ij"][:, 0]])
        bond_use = use[lab["bond_g"]]
        bond_loss = F.smooth_l1_loss(self.model.aux_bond(sym).squeeze(-1)[bond_use], lab["bond_w"][bond_use], beta=0.5)
        graph_loss = F.smooth_l1_loss(self.model.aux_graph(table[:, 0, 0])[use], lab["scal"][use], beta=0.5)
        aux = (node_loss + bond_loss + graph_loss) / 3
        total = molmean + self.weight * aux
        return total, dict(ce_molmean=molmean.detach(), ce_pairmean=pairmean.detach(), aux=aux.detach(),
                           aux_node=node_loss.detach(), aux_bond=bond_loss.detach(), aux_graph=graph_loss.detach())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument("--aux-weight", type=float, default=1.0)
    parser.add_argument("--labels", type=Path, default=None)
    args = parser.parse_args(argv)
    cfg = merge_args(load_config("stage1"), args)
    cfg["arm"] = "M1_molmean_aux"
    print("PREFLIGHT " + json.dumps(preflight()), flush=True)
    train, dev, norm = load_data(args)
    rows = train.num_rows
    labels = Labels(args.labels or f"{ART}/aux_labels_{rows}.npz", rows)
    print("LABELS usable", int(labels.usable.sum()), "of", rows, flush=True)
    torch.manual_seed(cfg["seed"])
    lookup = fit_lookup(train, rows=min(cfg["lookup_rows"], rows))
    dev_batches = dev.batches(cfg["batch_size"])
    task = AuxTask("M1_molmean", dev_batches, lookup, labels, args.aux_weight)
    eng = Engine(task, cfg, args.out / "aux")
    batches = train.batches(cfg["batch_size"], cfg["seed"])
    return finish(eng, task, batches, args, install_stop())


if __name__ == "__main__":
    sys.exit(main())
