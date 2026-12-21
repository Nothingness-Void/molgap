"""Inference-only four-scenario interaction I for the frozen C1 back on the frozen 500K M1 front. See protocol.md.

Per set (TRAIN_A, TRAIN_B, DEV_FULL) writes evidence/bound_<SET>.npz. No Gap label is read (cohort labels are zeros).
Run through platforms/local/local_sched.py (GPU job) and platforms/local/run.py --script. Scoring: analyze.py (CPU).
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sab_common import CACHE, SETS, shard_of, topology_cohort  # noqa: E402  (also puts the 500K parent source on sys.path)

import runtime as rt  # noqa: E402
import exrbf_train as ex  # noqa: E402
import numpy as np  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402
import models  # noqa: E402
from models import TGTNet  # noqa: E402
from sidecar import shortest_paths, sha256_file, pair_index, to_device  # noqa: E402

_construct = models.construct_family_model  # same seed-42 shape-donor patch as the oracle-bands harness
models.construct_family_model = lambda recipe, state: _construct(SimpleNamespace(seed=42), state)

C1_PATH = Path("D:/molgap-artifacts/tgt-stage3-exrbf-500k-20261206/kaggle_output/tgt_m3_exrbf_500k/C1_exrbf_frozen/final_ema.pt")
C1_SHA = "845b624a08285b79e43619a310c49c5bcaadaf360f653fbbf51344f3d4bcc263"
VRAM_LIMIT, RAM_FLOOR = 7.2e9, 3e9
EPS_MASS, TIE_TOL = 1e-6, 1e-5
VARIANTS = ("same", "strict", "wrong", "same_sym")  # primary | strict no-other-rotatable-bond | wrong-axis control | primary with graph-symmetric ties resolved (lowest index) instead of skipped
STATUS = {0: "covered", 1: "rdkit_mismatch", 2: "no_candidate_pairs", 3: "no_eligible_group", 4: "skipped_exact_tie"}


def watchdog():
    free, total = torch.cuda.mem_get_info()
    if total - free > VRAM_LIMIT or torch.cuda.max_memory_reserved() > VRAM_LIMIT:
        raise SystemExit(f"WATCHDOG: VRAM {(total - free) / 1e9:.2f} GB > {VRAM_LIMIT / 1e9:.1f} GB")
    if psutil.virtual_memory().available < RAM_FLOOR:
        raise SystemExit("WATCHDOG: free RAM < 3 GB")


def split_all_pairs(probs):
    """Near/far split of every pair distribution. Returns (near mask (P,64), p near (P,) float64, eligible (P,))."""
    left = torch.nn.functional.pad(probs[:, :-1], (1, 0), value=-1.0)
    right = torch.nn.functional.pad(probs[:, 1:], (0, 1), value=-1.0)
    peak = (probs >= left) & (probs > right)
    height = torch.where(peak, probs, torch.full_like(probs, -1.0))
    order = torch.sort(-height, dim=-1, stable=True).indices[:, :2]  # highest first, lower bin first on ties
    two = height.gather(1, order[:, 1:2]).squeeze(1) > -0.5
    lo, hi = order.min(1).values, order.max(1).values
    bins = torch.arange(probs.shape[1], device=probs.device)
    between = (bins[None] > lo[:, None]) & (bins[None] < hi[:, None])
    valley = torch.where(between, probs, torch.full_like(probs, float("inf"))).argmin(1)
    near = bins[None] <= valley[:, None]
    pd = probs.double()
    p_near = (pd * near).sum(1) / pd.sum(1)
    eligible = two & (p_near >= EPS_MASS) & (1.0 - p_near >= EPS_MASS)
    return near, p_near, eligible


def h2(p):
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def signature(ranks, cands, pair_ids, orientation_global):
    def oriented(c, flip):
        u, v, a, b = (int(x) for x in c[:4])
        return (ranks[b], ranks[a], ranks[v], ranks[u]) if flip else (ranks[a], ranks[b], ranks[u], ranks[v])
    if orientation_global:
        return min(tuple(sorted(oriented(cands[k], f) for k in pair_ids)) for f in (False, True))
    return tuple(sorted(min(oriented(cands[k], False), oriented(cands[k], True)) for k in pair_ids))


def choose_group(cands, ent, ranks, variant):
    """cands (m,6) with per-candidate binary entropy ent (nan = ineligible). Returns (i, j, status)."""
    keep = np.isfinite(ent)
    if variant == "strict":
        keep &= cands[:, 5] == 1
    idx = np.flatnonzero(keep)
    if len(idx) < 2:
        return None, None, 3
    c, e = cands[idx].astype(np.int32), ent[idx]
    u, v, a, b = c[:, 0], c[:, 1], c[:, 2], c[:, 3]
    axis = (u * 4096 + v)
    same_bridge = axis[:, None] == axis[None, :]
    if variant == "wrong":
        valid = ~same_bridge & (a[:, None] != a[None, :]) & (a[:, None] != b[None, :]) & (b[:, None] != a[None, :]) & (b[:, None] != b[None, :])
    else:
        valid = same_bridge & (a[:, None] != a[None, :]) & (b[:, None] != b[None, :])
    valid = np.triu(valid, 1)
    if not valid.any():
        return None, None, 3
    score = np.where(valid, e[:, None] + e[None, :], -np.inf)
    best = score.max()
    ti, tj = np.nonzero(score >= best - TIE_TOL)
    if len(ti) > 1:
        sigs = [signature(ranks, c, (x, y), variant != "wrong") for x, y in zip(ti, tj)]
        first = min(sigs)
        if sigs.count(first) > 1 and variant != "same_sym":
            return None, None, 4
        k = sigs.index(first)
    else:
        k = 0
    return int(idx[ti[k]]), int(idx[tj[k]]), 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    rt.add_inputs(parser, "m1")
    parser.add_argument("--sets", nargs="+", default=list(SETS))
    parser.add_argument("--limit", type=int, default=None, help="smoke: first N molecules of each set only")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--out", type=Path, default=HERE / "evidence")
    args = parser.parse_args()
    rt.configure_precision("fp32")
    torch.cuda.set_per_process_memory_fraction(min(0.95, 7.0e9 / torch.cuda.get_device_properties(0).total_memory))
    t0 = time.time()
    if sha256_file(C1_PATH) != C1_SHA:
        raise ValueError("C1 checkpoint differs")
    saved = torch.load(C1_PATH, map_location="cpu", weights_only=False)
    mean, std = saved["identity"]["task"]["norm"]
    m1 = rt.accepted_model("m1", args.m1).eval().requires_grad_(False)
    c1 = TGTNet("m2").cuda()
    c1.dist_in = ex.ExpectedRBFDistanceInput.from_pretrained(c1.dist_in)
    c1.load_state_dict(saved["model"], strict=True)
    c1.eval().requires_grad_(False)
    rbf_table = c1.dist_in.rbf_table
    shas = dict(c1=C1_SHA, m1=sha256_file(args.m1))
    args.out.mkdir(parents=True, exist_ok=True)

    for name in args.sets:
        lo, hi = SETS[name]
        with open(CACHE / f"prep_{name}.pkl", "rb") as f:
            prep = pickle.load(f)
        assert (prep["lo"], prep["hi"]) == (lo, hi)
        table = prep["table"]
        cohort = topology_cohort(shard_of(lo, hi))
        assert not cohort.labels.any()
        first_local = lo - cohort.start
        n = hi - lo if args.limit is None else min(args.limit, hi - lo)
        # DEV_FULL uses the oracle-bands batching (rows=None: seed-42 permutation of all 50,000 rows) so C1_P reproduces its stored predictions
        rows_sel = None if name == "DEV_FULL" and args.limit is None else np.arange(first_local, first_local + n)
        batches = rt.Batches(cohort, args.batch, rows=rows_sel)
        out = {v: dict(status=np.full(n, 1, np.int8), p=np.zeros(n), q=np.zeros(n), g=np.full((n, 4), np.nan), atoms=np.zeros((n, 6), np.int16),
                       hops=np.zeros((n, 2), np.int8), n_cand=np.zeros(n, np.int32), n_elig=np.zeros(n, np.int32)) for v in VARIANTS}
        base = np.full(n, np.nan, np.float64)
        rot = np.zeros(n, np.int16)
        natoms = np.zeros(n, np.int16)
        row_of = np.zeros(n, np.int64)
        checks = dict(split_recompose_max_abs=0.0, uncovered_vs_base_max_abs_eV=0.0, hop_mismatch=0, indep_minus_base_sum=0.0, indep_minus_base_n=0, c1_rebuild_checked=False)
        with torch.no_grad():
            for step in range(len(batches)):
                cpu, rows = batches[step]
                b = to_device(cpu)
                mask = b.execution_layout["mask"]
                size, widest = mask.shape
                idx = pair_index(b, only_valid=False)
                g, i, j = idx
                probs = ex.pair_log_probs(m1, b, idx).exp()
                feats = c1.dist_in.features(probs)

                def c1_run(features):
                    encoded = c1.dist_in.mlp(features)
                    delta = encoded.new_zeros((size, widest, widest, encoded.shape[-1]))
                    delta[g, i, j] = delta[g, j, i] = encoded
                    return (c1(b, delta=delta.permute(0, 3, 1, 2))[0].float() * std + mean).double().cpu().numpy()

                if not checks["c1_rebuild_checked"]:
                    ref = c1.dist_in(probs, mask, idx)
                    encoded = c1.dist_in.mlp(feats)
                    delta = encoded.new_zeros((size, widest, widest, encoded.shape[-1]))
                    delta[g, i, j] = delta[g, j, i] = encoded
                    assert torch.equal(ref, delta.permute(0, 3, 1, 2)), "C1 delta rebuild differs from ExpectedRBFDistanceInput"
                    checks["c1_rebuild_checked"] = True
                g_base = c1_run(feats)
                near, p_near, eligible = split_all_pairs(probs)
                pn32 = (probs * near).sum(1).clamp_min(1e-30)
                pf32 = (probs * ~near).sum(1).clamp_min(1e-30)
                e_near = (probs * near) @ rbf_table / pn32[:, None]
                e_far = (probs * ~near) @ rbf_table / pf32[:, None]
                if eligible.any():
                    recompose = (pn32[:, None] * e_near + pf32[:, None] * e_far - feats[:, :64]).abs()[eligible].max().item()
                    checks["split_recompose_max_abs"] = max(checks["split_recompose_max_abs"], recompose)
                pair_flat = torch.full((size, widest, widest), -1, dtype=torch.long, device=mask.device)
                pair_flat[g, i, j] = torch.arange(len(g), device=mask.device)
                pair_flat = pair_flat.cpu().numpy()
                p_np, el_np = p_near.cpu().numpy(), eligible.cpu().numpy()
                spd = shortest_paths(b).cpu().numpy() if step < 3 else None
                chosen = {v: [] for v in VARIANTS}
                for k, r in enumerate(rows):
                    row_global = cohort.start + int(r)
                    slot = row_global - lo  # output slot = position within the set
                    entry = table[slot]
                    row_of[slot], rot[slot], natoms[slot] = row_global, entry["rot"], entry["n"]
                    base[slot] = g_base[k]
                    cands = entry["cands"]
                    if not entry["ok"]:
                        for v in VARIANTS:
                            out[v]["status"][slot] = 1
                        continue
                    flats = np.full(len(cands), -1, np.int64)
                    ent = np.full(len(cands), np.nan)
                    pc = np.zeros(len(cands))
                    for m, c in enumerate(cands):
                        fl = pair_flat[k, min(c[2], c[3]), max(c[2], c[3])]
                        flats[m] = fl
                        if el_np[fl]:
                            pc[m] = p_np[fl]
                            ent[m] = h2(pc[m])
                        if spd is not None and spd[k, c[2], c[3]] != c[4]:
                            checks["hop_mismatch"] += 1
                    for v in VARIANTS:
                        out[v]["n_cand"][slot], out[v]["n_elig"][slot] = len(cands), int(np.isfinite(ent).sum())
                        if len(cands) == 0:
                            out[v]["status"][slot] = 2
                            continue
                        x, y, status = choose_group(cands, ent, entry["ranks"], v)
                        out[v]["status"][slot] = status
                        if status:
                            continue
                        out[v]["p"][slot], out[v]["q"][slot] = pc[x], pc[y]
                        out[v]["atoms"][slot] = (cands[x, 2], cands[x, 3], cands[y, 2], cands[y, 3], cands[x, 0], cands[x, 1])
                        out[v]["hops"][slot] = (cands[x, 4], cands[y, 4])
                        chosen[v].append((k, slot, flats[x], flats[y]))
                for v in VARIANTS:
                    sel = chosen[v]
                    if not sel:
                        continue
                    f1 = torch.tensor([s[2] for s in sel], device=mask.device)
                    f2 = torch.tensor([s[3] for s in sel], device=mask.device)
                    gs = np.zeros((len(sel), 4))
                    for col, (s1, s2) in enumerate(((1, 1), (1, 0), (0, 1), (0, 0))):
                        f = feats.clone()
                        f[f1, :64] = e_near[f1] if s1 else e_far[f1]
                        f[f2, :64] = e_near[f2] if s2 else e_far[f2]
                        pred = c1_run(f)
                        gs[:, col] = [pred[s[0]] for s in sel]
                        covered_rows = np.zeros(size, bool)
                        covered_rows[[s[0] for s in sel]] = True
                        if col == 0 and v == "same":
                            checks["uncovered_vs_base_max_abs_eV"] = max(checks["uncovered_vs_base_max_abs_eV"], float(np.abs(pred - g_base)[~covered_rows].max(initial=0.0)))
                    for (k, slot, _, _), row_g in zip(sel, gs):
                        out[v]["g"][slot] = row_g
                        p, q = out[v]["p"][slot], out[v]["q"][slot]
                        indep = p * q * row_g[0] + p * (1 - q) * row_g[1] + (1 - p) * q * row_g[2] + (1 - p) * (1 - q) * row_g[3]
                        checks["indep_minus_base_sum"] += float(indep - g_base[k]) if v == "same" else 0.0
                        checks["indep_minus_base_n"] += 1 if v == "same" else 0
                watchdog()
                if step % 20 == 0:
                    print(f"{name} batch {step + 1}/{len(batches)} {time.time() - t0:.0f}s vram_peak {torch.cuda.max_memory_reserved() / 1e9:.2f} GB", flush=True)

        if np.isnan(base).any():
            raise RuntimeError("Some rows were not predicted")
        meta = dict(set=name, lo=lo, hi=hi, n=n, shas=shas, checks=checks, seconds=time.time() - t0, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                    vram_peak_gb=torch.cuda.max_memory_reserved() / 1e9, eps_mass=EPS_MASS, tie_tol=TIE_TOL, norm=[mean, std],
                    status_names={str(k): v for k, v in STATUS.items()})
        arrays = {f"{v}_{k}": val for v in VARIANTS for k, val in out[v].items()}
        fname = f"bound_{name}.npz" if args.limit is None else f"smoke_{name}_{n}.npz"
        np.savez_compressed(args.out / fname, source_idx=row_of, rot=rot, natoms=natoms, base_pred_eV=base, meta_json=json.dumps(meta), **arrays)
        for v in VARIANTS:
            counts = {STATUS[s]: int((out[v]["status"] == s).sum()) for s in STATUS}
            print(f"{name} {v} coverage counts {counts}", flush=True)
        print(f"{name} checks {checks}", flush=True)
    print(f"DONE {time.time() - t0:.0f}s peak VRAM {torch.cuda.max_memory_reserved() / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
