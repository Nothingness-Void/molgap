"""D0' DeMol-CIN exact parameter count and strict-FP32 (TF32 off) batch-256 latency on the local GPU.

Construction follows the 500K droppath run (`DeMolCIN(drop_path=0.10)`); latency needs no trained weights.
Inference only, eval(), no_grad, workers=0, pre-built cellular-complex batch on device. N <= 19 uses real dev molecules
of that size; the fixed dev rows have no N > 19, so larger N uses synthetic chain+ring graphs (see bench.py).
A busy GPU (another workload above 25% utilisation) marks the result invalid_gpu_busy.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coordgen as cg  # noqa: E402
from bench import forward_time, gpu_state, sweep_batch  # noqa: E402
from eval_gate2a import load_dev  # noqa: E402
from molgap.demol_cin import DeMolCIN, EXTRA_BATCH_FIELDS, prepare_batch  # noqa: E402

SWEEP = (15, 19, 24, 30, 40, 50)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dev-rows", type=int, default=None)
    args = ap.parse_args(argv)
    cg.strict_fp32()
    model = DeMolCIN(drop_path=0.10).cuda().eval()
    params = sum(p.numel() for p in model.parameters())
    dev = load_dev(args.dev_rows)
    before = gpu_state()
    result = dict(model="DeMolCIN(drop_path=0.10, defaults d_a=144 d_b=112 d_r=112 d_v=144 layers=8)", parameters=params, gpu=torch.cuda.get_device_name(),
                  tf32=dict(matmul=bool(torch.backends.cuda.matmul.allow_tf32), cudnn=bool(torch.backends.cudnn.allow_tf32)), batch_size=256,
                  gpu_before=before, sweep_N={})

    def clean(cpu):
        """Batch.from_data_list copy (make_batch builds Batches by hand, which cannot be split back into graphs)."""
        from torch_geometric.data import Batch, Data
        ptr, eg = cpu.ptr, cpu.batch[cpu.edge_index[0]]
        graphs = []
        for g in range(cpu.num_graphs):
            sel = (eg == g).nonzero(as_tuple=True)[0]
            graphs.append(Data(x=cpu.x[ptr[g]:ptr[g + 1]], edge_index=cpu.edge_index[:, sel] - ptr[g], edge_attr=cpu.edge_attr[sel]))
        return Batch.from_data_list(graphs)

    def timed(cpu):
        prepared = prepare_batch(clean(cpu)).to("cuda")
        return 1000 * forward_time(lambda: model(prepared), repeats=10, warmup=3) / prepared.num_graphs

    with torch.no_grad():
        for n in SWEEP:
            cpu, source, unique = sweep_batch(dev, n)
            result["sweep_N"][str(n)] = dict(ms_per_mol=timed(cpu), source=source, dev_unique=unique, atoms=n)
        times = []
        batches = dev.batches(256)
        for cpu, rows in batches[::max(1, len(batches) // 12)]:
            times.append(timed(cpu))
        result["dev_median_ms_per_mol"] = float(np.median(times))
        result["dev_batches_timed"] = len(times)
    result["gpu_after"] = gpu_state()
    result["valid"] = bool(before.get("busy") is False and result["gpu_after"].get("busy") is False)
    if not result["valid"]:
        result["status"] = "invalid_gpu_busy"
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
