"""Shared bits of the D1-D5 zero-training diagnostics. Only rows [0, 550000) are ever opened."""
import json
import os
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "experiments" / "pcqm_tgt_stage3_exrbf_500k_20261206")]

import runtime as rt  # noqa: E402  # adds the parent experiment and src/ to sys.path

import numpy as np  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402

OUT = HERE / "results"
ART = Path("D:/molgap-artifacts")
C1_PATH = ART / "tgt-stage3-exrbf-500k-20261206/kaggle_output/tgt_m3_exrbf_500k/C1_exrbf_frozen/final_ema.pt"
C1_FILE_SHA = "845b624a08285b79e43619a310c49c5bcaadaf360f653fbbf51344f3d4bcc263"
M1_WEIGHT_SHA = "39c5563bb4ea14b9c3f380e04ba595b3a5de2eade5af4fda55c46c4be8f95732"
BATCH = 256

# bond classes of an interior bond
CLASSES = ("aromatic_double", "ring_single", "amide", "rot_sp3_sp3", "rot_sp2_sp3", "single_sp2_sp2", "other")
ARO, RING, AMIDE, SP3SP3, SP2SP3, SP2SP2, OTHER = range(7)
# flexibility rank: a path takes its most flexible interior bond; a pair takes its most rigid shortest path
RANK = {RING: 0, ARO: 1, AMIDE: 2, OTHER: 3, SP2SP2: 4, SP2SP3: 5, SP3SP3: 6}
GROUPS = dict(rigid=(ARO, RING, AMIDE), rotatable=(SP3SP3, SP2SP3), rest=(SP2SP2, OTHER))


def watchdog(min_ram_gb=2.0, vram_fraction=0.80, min_vram_free_mb=250):
    """Hard-exit the process before it can freeze the desktop."""
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(vram_fraction)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    def loop():
        low_vram = 0
        while True:
            ram = psutil.virtual_memory().available / 2**30
            if ram < min_ram_gb:
                print(f"WATCHDOG: free RAM {ram:.2f} GB < {min_ram_gb} GB, abort", flush=True)
                os._exit(3)
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                low_vram = low_vram + 1 if torch.cuda.mem_get_info()[0] < min_vram_free_mb << 20 else 0
                if low_vram >= 5:
                    print("WATCHDOG: GPU memory exhausted, abort", flush=True)
                    os._exit(4)
            time.sleep(2)

    torch.set_num_threads(8)
    threading.Thread(target=loop, daemon=True).start()


def dev_cohort():
    args = type("A", (), {k: Path(v) for k, v in rt.engine.LOCAL.items()})
    shards = rt.load_shards(args)
    return rt.Cohort(args.fixed, shards, "development"), shards


def save(name, record):
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")


class Mol:
    """Graph of one molecule built from the OGB categorical features only (no SMILES, no RDKit)."""

    def __init__(self, x, edge_index, edge_attr):
        self.n = len(x)
        self.z = (x[:, 0] + 1).tolist()
        self.hyb = x[:, 6].tolist()  # 0 SP, 1 SP2, 2 SP3
        self.inring = x[:, 8].tolist()
        self.adj = [[] for _ in range(self.n)]
        self.btype = {}
        for a, b, t in zip(edge_index[0].tolist(), edge_index[1].tolist(), edge_attr[:, 0].tolist()):
            self.adj[a].append(b)
            self.btype[a, b] = t  # 0 single, 1 double, 2 triple, 3 aromatic
        self.bridges = self._bridges()
        self.carbonyl = [self.z[a] == 6 and any(self.btype[a, b] == 1 and self.z[b] == 8 for b in self.adj[a])
                         for a in range(self.n)]
        self._cls = {}

    def _bridges(self):
        order, low, out, clock = [-1] * self.n, [0] * self.n, set(), 0
        for root in range(self.n):
            if order[root] >= 0:
                continue
            order[root] = low[root] = clock
            clock += 1
            stack = [(root, -1, iter(self.adj[root]))]
            while stack:
                node, parent, it = stack[-1]
                child = next(it, None)
                if child is None:
                    stack.pop()
                    if parent >= 0:
                        low[parent] = min(low[parent], low[node])
                        if low[node] > order[parent]:
                            out.add((parent, node))
                            out.add((node, parent))
                elif order[child] < 0:
                    order[child] = low[child] = clock
                    clock += 1
                    stack.append((child, node, iter(self.adj[child])))
                elif child != parent:
                    low[node] = min(low[node], order[child])
        return out

    def bond_class(self, a, b):
        got = self._cls.get((a, b))
        if got is None:
            t, ha, hb = self.btype[a, b], self.hyb[a], self.hyb[b]
            if t in (1, 3):
                got = ARO
            elif (a, b) not in self.bridges:
                got = RING
            elif t == 0 and ((self.carbonyl[a] and self.z[b] == 7) or (self.carbonyl[b] and self.z[a] == 7)):
                got = AMIDE
            elif t == 0 and ha == 2 and hb == 2:
                got = SP3SP3
            elif t == 0 and {ha, hb} == {1, 2}:
                got = SP2SP3
            elif t == 0 and ha == 1 and hb == 1:
                got = SP2SP2
            else:
                got = OTHER
            self._cls[a, b] = got
        return got

    def distances_from(self, source):
        dist = [-1] * self.n
        dist[source] = 0
        frontier, step = [source], 0
        while frontier:
            step += 1
            nxt = []
            for a in frontier:
                for b in self.adj[a]:
                    if dist[b] < 0:
                        dist[b] = step
                        nxt.append(b)
            frontier = nxt
        return dist

    def spd34_codes(self):
        """(n, n) int8 symmetric: 0 = SPD not 3/4; else 1 + class + 7 * (not unique shortest path)."""
        code = np.zeros((self.n, self.n), dtype=np.int8)
        for i in range(self.n):
            dist = self.distances_from(i)
            for j in range(i + 1, self.n):
                if dist[j] not in (3, 4):
                    continue
                paths = [[j]]  # walk back from j along strictly decreasing distance
                for step in range(dist[j] - 1, -1, -1):
                    paths = [p + [a] for p in paths for a in self.adj[p[-1]] if dist[a] == step]
                best = None
                for p in paths:
                    inner = p[1:-1]  # interior atoms; interior bonds join consecutive ones
                    cls = max((self.bond_class(a, b) for a, b in zip(inner, inner[1:])), key=RANK.get)
                    if best is None or RANK[cls] < RANK[best]:
                        best = cls
                code[i, j] = code[j, i] = 1 + best + 7 * (len(paths) > 1)
        return code


def molecule(cohort, row):
    a, b = cohort.xptr[row], cohort.xptr[row + 1]
    c, d = cohort.eptr[row], cohort.eptr[row + 1]
    return Mol(cohort.x[a:b], cohort.edge[:, c:d], cohort.bond[c:d])
