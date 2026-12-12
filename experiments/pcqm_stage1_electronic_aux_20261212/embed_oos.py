"""Frozen M1 + frozen C1 on rows neither saw: gap prediction, 129 pooled pair-stream numbers, distribution summaries.

  embed_oos.py dev                 -> dev rows [500000,550000)  (reference; same as earlier dev files plus summaries)
  embed_oos.py train 11 12 13      -> topology shards 11..13 of the full training store = rows [550000,700000)
Rows >= 3,250,000 (tail holdout) are refused. Labels of non-tail training rows are used only to fit a probe/stacker.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "D:/文档/molgap/experiments/pcqm_tgt_stage3_exrbf_500k_20261206")
import runtime as rt  # noqa: E402
import torch  # noqa: E402
import exrbf_train as ex  # noqa: E402
from models import TGTNet  # noqa: E402
from sidecar import Cohort, PackedGraphDataset, pair_index, to_device_pure2d  # noqa: E402
from molgap.gptrans_execution_hotpath import development_cpu_view  # noqa: E402

C1 = ("D:/molgap-artifacts/tgt-stage3-exrbf-500k-20261206/kaggle_output/tgt_m3_exrbf_500k/"
      "C1_exrbf_frozen/final_ema.pt")
ART = "D:/molgap-artifacts/electronic-aux-20261212"
STORE = "D:/molgap-data/pcqm_full_train_v1/store/topology/train/train_shard_{:04d}.pt"


def topo_cohort(shard_ids):
    c = object.__new__(Cohort)
    nodes, edges, bonds, nsp, esp, labels = [], [], [], [], [], []
    for k in shard_ids:
        assert (k + 1) * 50000 <= 3_250_000, "tail holdout refused"
        p = PackedGraphDataset(STORE.format(k), mmap=True).topology_only()
        d, s = p._data, p.slices
        assert int(d.source_idx[0]) == k * 50000
        nodes.append(d.x.numpy().astype(np.int32)); edges.append(d.edge_index.numpy().astype(np.int32))
        bonds.append(d.edge_attr.numpy().astype(np.int32)); nsp.append(s["x"].numpy()); esp.append(s["edge_index"].numpy())
        labels.append(d.y.reshape(-1).float().numpy().copy())
    join = lambda spans: np.r_[0, np.concatenate([np.diff(s) for s in spans]).cumsum()]  # noqa: E731
    c.x, c.edge, c.bond = np.concatenate(nodes), np.concatenate(edges, axis=1), np.concatenate(bonds)
    c.xptr, c.eptr = join(nsp), join(esp)
    c.labels = np.concatenate(labels); c.num_rows = len(c.labels)
    c.pos = np.zeros((len(c.x), 3), np.float32); c.valid = np.ones(c.num_rows, bool)
    return c


@torch.no_grad()
def main():
    import argparse
    torch.cuda.set_per_process_memory_fraction(0.25)
    parser = argparse.ArgumentParser(); rt.add_inputs(parser, "m1"); args = parser.parse_args([])
    mode = sys.argv[1]
    if mode == "dev":
        cohort = Cohort(args.fixed, rt.load_shards(args), "development"); name = "dev"
    else:
        ids = [int(v) for v in sys.argv[2:]]; cohort = topo_cohort(ids); name = f"oos_{ids[0]}_{ids[-1]}"
    m1 = rt.accepted_model("m1", args.m1).eval()
    saved = torch.load(C1, map_location="cpu", weights_only=False)
    c1 = TGTNet("m2").cuda(); c1.dist_in = ex.ExpectedRBFDistanceInput.from_pretrained(c1.dist_in)
    c1.load_state_dict(saved["model"], strict=True); c1.eval()
    mean, std = saved["identity"]["task"]["norm"]
    n = cohort.num_rows
    yhat, emb, summ = np.zeros(n), None, np.zeros((n, 8), np.float32)
    for cpu, rows in rt.Batches(cohort, 128):
        batch = to_device_pure2d(development_cpu_view(cpu))
        mask = batch.execution_layout["mask"]; maskf = mask.float()
        idx = pair_index(batch, only_valid=False)
        _, pair = m1(batch); pair = pair.float()
        probs = m1.logits(pair, *idx).log_softmax(-1).exp()
        gap, _ = c1(batch, delta=c1.dist_in(probs, mask, idx))
        yhat[rows] = (gap.float() * std + mean).cpu().numpy()
        cnt = maskf.sum(1)
        pm = maskf[:, None, :, None] * maskf[:, None, None, :]
        e = torch.cat([pair[:, :, 0, 0], (pair[:, :, 0, 1:] * maskf[:, None]).sum(-1) / cnt[:, None],
                       (pair[:, :, 1:, 1:] * pm).sum((-1, -2)) / (cnt * cnt)[:, None],
                       (pair[:, :, 1:, 1:].diagonal(dim1=-2, dim2=-1) * maskf[:, None]).sum(-1) / cnt[:, None],
                       cnt[:, None]], 1).cpu().numpy()
        if emb is None:
            emb = np.zeros((n, e.shape[1]), np.float32)
        emb[rows] = e
        # distribution summaries per molecule from the 64-bin probabilities
        ent = -(probs * (probs + 1e-9).log()).sum(-1)
        top2 = probs.topk(2, -1)
        far = (top2.indices[:, 0] - top2.indices[:, 1]).abs() >= 4
        bimodal = (far & (top2.values[:, 1] > 0.2)).float()
        g = idx[0]; B = mask.shape[0]
        def per(v):
            s = torch.zeros(B, device=v.device).index_add_(0, g, v); c = torch.zeros(B, device=v.device).index_add_(0, g, torch.ones_like(v))
            return s / c.clamp(min=1)
        def pmax(v):
            m = torch.full((B,), -1e9, device=v.device); return m.scatter_reduce(0, g, v, "amax")
        summ[rows] = torch.stack([per(ent), pmax(ent), per(bimodal), per(top2.values[:, 0]), per((probs * torch.arange(64, device=probs.device)).sum(-1)),
                                  pmax(bimodal), per(ent ** 2), cnt], 1).cpu().numpy()
    np.savez(f"{ART}/{name}_front.npz", yhat=yhat, y=cohort.labels.astype(np.float64), emb=emb, summ=summ)
    print(name, n, "C1 MAE meV", float(np.abs(yhat - cohort.labels).mean() * 1000))


if __name__ == "__main__":
    main()
