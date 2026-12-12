"""Compute GFN2-xTB labels for official training rows [start, stop), 10K-row shards, resumable.

  run_xtb.py --start 500000 --stop 550000 --out D:/molgap-artifacts/electronic-aux-20261212/xtb --workers 6

Rows >= 3,250,000 are the protected tail holdout and are refused.
"""
import argparse
import multiprocessing as mp
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xtbfeat  # noqa: E402
from sdf_head import molblocks  # noqa: E402

SHARD = 10000
TAIL_START = 3_250_000
_dir = None


def _init():
    global _dir
    _dir = tempfile.mkdtemp(prefix="xtbw_", dir=os.environ.get("XTB_TMP"))
    try:  # below-normal priority so the interactive machine and the other session stay responsive
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def _work(item):
    row, block = item
    try:
        return row, xtbfeat.run_molecule(block, _dir)
    except Exception as exc:  # recorded as a failure, never silently dropped
        return row, repr(exc)[:120]


def pack(results, start):
    n = len(results)
    ok = np.zeros(n, bool)
    n_heavy = np.zeros(n, np.int32)
    n_bond = np.zeros(n, np.int32)
    parts = {k: [] for k in ("q_group", "q_atom", "homo_w", "lumo_w", "xyz", "bond")}
    scal = np.zeros((n, 8), np.float32)
    for k, (row, r) in enumerate(results):
        assert row == start + k
        if isinstance(r, str):
            continue
        ok[k] = True
        n_heavy[k], n_bond[k] = len(r["q_group"]), len(r["bond"])
        for key in parts:
            parts[key].append(r[key])
        scal[k] = r["scal"]
    cat = {k: (np.concatenate(v) if v else np.zeros(0, np.float32)) for k, v in parts.items()}
    return dict(ok=ok, n_heavy=n_heavy, n_bond=n_bond, scal=scal, **cat)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    assert args.start % SHARD == 0 and args.stop % SHARD == 0 and args.start < args.stop <= TAIL_START
    os.makedirs(args.out, exist_ok=True)
    todo = [s for s in range(args.start, args.stop, SHARD) if not os.path.exists(f"{args.out}/xtb_{s:07d}.npz")]
    if not todo:
        print("all shards present")
        return
    t0 = time.time()
    done = 0
    with mp.Pool(args.workers, initializer=_init) as pool:
        buf = []
        for row, block in molblocks(todo[0], args.stop):
            if (row // SHARD) * SHARD not in todo:
                continue
            buf.append((row, block))
            if len(buf) == SHARD:
                start = buf[0][0]
                res = pool.map(_work, buf, chunksize=50)
                data = pack(res, start)
                tmp = f"{args.out}/xtb_{start:07d}.tmp.npz"
                np.savez(tmp, **data)
                os.replace(tmp, f"{args.out}/xtb_{start:07d}.npz")
                done += SHARD
                print(f"shard {start} ok={int(data['ok'].sum())}/{SHARD} {done / (time.time() - t0):.1f} mol/s", flush=True)
                buf = []


if __name__ == "__main__":
    main()
