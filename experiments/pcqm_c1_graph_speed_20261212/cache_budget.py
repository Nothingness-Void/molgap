"""CPU-only memory budget: what fast_cache + the C1 pack keep resident on the GPU for the real C1 train fold (default 250K rows).

Builds no tensors and opens no GPU: batch shapes come from the cohort's row sizes, in the exact c1_cf2.fold_batches order, and bytes
come from the dtypes the real code uses (fast_cache.build_static, sidecar.make_batch, c1_padded.pack_bytes, whose dtypes the CPU
test checks against built arrays). Reads train rows [0, rows) only.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "pcqm_stage1_speedup_20261212")]
import fast_cache  # noqa: E402

fast_cache.setup_paths()
import c1_padded  # noqa: E402
import sidecar  # noqa: E402
from engine import LOCAL  # noqa: E402

GB = 1e9
GRAPH = np.arange(1).itemsize  # dtype of batch.batch / layout graph ids (int32 on Windows)


def batch_shapes(rows_total, batch_size, seed=42):
    shards = sidecar.sidecar_shards(LOCAL["sidecar_dir"], LOCAL["train_manifest"], LOCAL["dev_manifest"], LOCAL["dev_dir"])
    cohort = sidecar.Cohort(LOCAL["fixed"], shards, "train", rows=rows_total)
    rows = np.random.default_rng(seed).permutation(rows_total)  # rows_lo = 0
    assert rows.max() < 3_250_000
    order = rows[np.argsort(cohort.sizes()[rows], kind="stable")]
    nodes, edges, valid = cohort.sizes(), np.diff(cohort.eptr)[:rows_total], cohort.valid
    shapes = []
    for o in range(0, len(order), batch_size):
        ids = order[o:o + batch_size]
        n = nodes[ids].astype(np.int64)
        pairs = n * (n - 1) // 2
        shapes.append(dict(B=len(ids), L=int(n.max()), N=int(n.sum()), E=int(edges[ids].sum()), P=int(pairs.sum()),
                           Pv=int(pairs[valid[ids]].sum())))
    return shapes, cohort.x.shape[1], cohort.bond.shape[1]


def per_batch(s, caps, atom_cols, edge_cols):
    B, L, N, E = s["B"], s["L"], s["N"], s["E"]
    device = (N * atom_cols * 4 + 2 * E * 8 + E * edge_cols * 4 + N * GRAPH + B * 4 + N * 12 + B + B * L + N * 8 + E * (GRAPH + 16))
    static = B * L * 8 + B * L * L * 8 + B * (L + 1)
    pairs_orig = (s["P"] * 3 * 8) + (s["Pv"] * 3 * 8) + s["Pv"] * (4 + 8)  # pair_index False/True + distance, bins (valid)
    owned, _ = c1_padded.pack_bytes(B, L, caps, atom_cols, edge_cols, GRAPH)
    return dict(device=device, static=static, pairs_orig=pairs_orig, pack=owned)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=250_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--min-batches", type=int, default=c1_padded.C1GraphStep.MIN_BATCHES_PER_KEY)
    options = parser.parse_args()
    shapes, atom_cols, edge_cols = batch_shapes(options.rows, options.batch_size)
    caps, count = {}, {}
    for s in shapes:
        key = (s["B"], s["L"])
        cap = caps.setdefault(key, dict(E=0, P=0))
        cap["E"], cap["P"] = max(cap["E"], s["E"]), max(cap["P"], s["P"])
        count[key] = count.get(key, 0) + 1
    total = dict(device=0, static=0, pairs_orig=0, pack=0)
    for s in shapes:
        for name, value in per_batch(s, caps[(s["B"], s["L"])], atom_cols, edge_cols).items():
            total[name] += value
    graph_keys = {k for k, n in count.items() if k[0] == options.batch_size and n >= options.min_batches and k[1] >= 2}
    graph_copies = sum(c1_padded.pack_bytes(k[0], k[1], caps[k], atom_cols, edge_cols, GRAPH)[0] for k in graph_keys)
    spatial_i16 = sum(s["B"] * s["L"] * s["L"] * 6 for s in shapes)
    out = dict(rows=options.rows, batches=len(shapes),
               gb=dict(device_batches=total["device"] / GB, fast_cache_budget_estimate_2p8x=total["device"] * 2.8 / GB,
                       static_spd_degree_padding=total["static"] / GB,
                       orig_or_eager_nosync_pair_lists_bins=total["pairs_orig"] / GB, c1_pack_owned=total["pack"] / GB,
                       graph_static_copies=graph_copies / GB,
                       total_orig_fast_cache=(total["device"] + total["static"] + total["pairs_orig"]) / GB,
                       total_padded_eager=(total["device"] + total["static"] + total["pack"]) / GB,
                       total_graph=(total["device"] + total["static"] + total["pack"] + graph_copies) / GB,
                       saved_if_spatial_int16=spatial_i16 / GB),
               keys=[dict(B=k[0], L=k[1], batches=count[k], cap_E=caps[k]["E"], cap_P=caps[k]["P"],
                          step="graph" if k in graph_keys else "eager") for k in sorted(count, key=lambda k: -k[1])],
               eager_batches=sum(n for k, n in count.items() if k not in graph_keys))
    for key, value in out["gb"].items():
        print(f"{key:48s} {value:7.3f} GB")
    print(f"batches {out['batches']}  keys {len(count)}  graph keys {len(graph_keys)}  eager batches {out['eager_batches']}")
    for k in out["keys"]:
        print(f"  B={k['B']:3d} L={k['L']:2d} batches={k['batches']:4d} capE={k['cap_E']:6d} capP={k['cap_P']:7d} {k['step']}")
    Path(HERE / "cache_budget.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
