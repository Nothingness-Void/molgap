"""Frozen accepted M1: molecule-level embeddings of dev rows (pair-stream summaries) -> dev_embed.npy."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "D:/文档/molgap/experiments/pcqm_tgt_stage3_exrbf_500k_20261206")
import runtime as rt  # noqa: E402
import torch  # noqa: E402
from sidecar import Cohort, to_device_pure2d  # noqa: E402
from molgap.gptrans_execution_hotpath import development_cpu_view  # noqa: E402


@torch.no_grad()
def main():
    import argparse
    torch.cuda.set_per_process_memory_fraction(0.3)
    parser = argparse.ArgumentParser(); rt.add_inputs(parser, "m1"); args = parser.parse_args([])
    dev = Cohort(args.fixed, rt.load_shards(args), "development")
    m1 = rt.accepted_model("m1", args.m1).eval()
    out = None
    for cpu, rows in rt.Batches(dev, 256):
        batch = to_device_pure2d(development_cpu_view(cpu))
        mask = batch.execution_layout["mask"].float()                 # (B, L)
        _, pair = m1(batch)                                           # (B, C, L+1, L+1), index 0 = virtual node
        pair = pair.float()
        pm = mask[:, None, :, None] * mask[:, None, None, :]
        n = mask.sum(1)
        graph = pair[:, :, 0, 0]
        row0 = (pair[:, :, 0, 1:] * mask[:, None]).sum(-1) / n[:, None]
        allp = (pair[:, :, 1:, 1:] * pm).sum((-1, -2)) / (n * n)[:, None]
        diag = (pair[:, :, 1:, 1:].diagonal(dim1=-2, dim2=-1) * mask[:, None]).sum(-1) / n[:, None]
        emb = torch.cat([graph, row0, allp, diag, n[:, None]], 1).cpu().numpy()
        if out is None:
            out = np.zeros((dev.num_rows, emb.shape[1]), np.float32)
        out[rows] = emb
    np.save("D:/molgap-artifacts/electronic-aux-20261212/dev_embed.npy", out)
    print(out.shape)


if __name__ == "__main__":
    main()
