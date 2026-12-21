"""One script: stage 1 (keys, streaming, resumable) and stage 2 (groups, floors, bootstrap, rule). See protocol.md.
usage: python dupfloor.py keys | analyze"""
import csv, gzip, hashlib, itertools, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
EV = HERE / "evidence"
RAW_CSV = "D:/molgap-data/ogb_pcqm4mv2_raw/extracted/pcqm4m-v2/raw/data.csv.gz"
EARLIER = HERE.parent / "pcqm_duplicate_graph_floor_20261219" / "result.json"
END = 3_250_000                   # tail holdout starts here; never read
DEV = (500_000, 550_000)          # dev gate rows; skipped before parsing
BLOCK = 250_000
CHUNK = 5_000
EDGES = (("0-2", 0, 2), ("3-4", 3, 4), ("5-7", 5, 7), (">=8", 8, 99), ("0", 0, 0), ("1-2", 1, 2))
MIN_FREE_GB = 3.0


def work(args):
    start, rows = args
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    rot_q = Chem.MolFromSmarts("[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]")
    n = len(rows)
    h = np.zeros(n, np.uint64); rot = np.full(n, -1, np.int16); y = np.zeros(n, np.float32)
    for j, (s, v) in enumerate(rows):
        if DEV[0] <= start + j < DEV[1]:
            continue
        y[j] = float(v)
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        h[j] = int.from_bytes(hashlib.blake2b(Chem.MolToSmiles(m).encode(), digest_size=8).digest(), "little")
        rot[j] = len(m.GetSubstructMatches(rot_q))
    return start, h, rot, y


def keys():
    import psutil
    EV.mkdir(exist_ok=True)
    t0 = time.time()
    with gzip.open(RAW_CSV, "rt") as f, Pool(4) as pool:
        rdr = csv.reader(f); next(rdr)
        for b in range(END // BLOCK):
            rows = list(itertools.islice(rdr, BLOCK))      # one block at a time: bounded memory
            assert len(rows) == BLOCK
            if (EV / f"keys_{b:02d}.npz").exists():
                continue
            while psutil.virtual_memory().available < MIN_FREE_GB * 2**30:
                print("low RAM, waiting", flush=True); time.sleep(30)
            tasks = [(b * BLOCK + k, [(r[1], r[2]) for r in rows[k:k + CHUNK]]) for k in range(0, BLOCK, CHUNK)]
            parts = pool.map(work, tasks)
            np.savez(EV / f"keys_{b:02d}.npz", h=np.concatenate([p[1] for p in parts]),
                     rot=np.concatenate([p[2] for p in parts]), y=np.concatenate([p[3] for p in parts]))
            print("block", b, round(time.time() - t0), "s", flush=True)
    print("keys done", round(time.time() - t0), "s")


def boot(cols, cnt, draws=10_000, seed=0, chunk=200):
    """cols: dict name -> (G,) group sums; cnt: (G,) molecule counts. Ratio of sums per draw for each col / cnt, plus 'range' per group."""
    rng = np.random.default_rng(seed)
    G = len(cnt); out = {k: [] for k in cols}
    for c0 in range(0, draws, chunk):
        idx = rng.integers(0, G, (min(chunk, draws - c0), G))
        den = cnt[idx].sum(1)
        for k, v in cols.items():
            out[k].append(v[idx].sum(1) / (den if k != "range" else G))
    return {k: np.concatenate(v) for k, v in out.items()}


def ci(a):
    return [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))]


def analyze():
    t0 = time.time()
    P = [np.load(EV / f"keys_{b:02d}.npz") for b in range(END // BLOCK)]
    h = np.concatenate([p["h"] for p in P]); rot = np.concatenate([p["rot"] for p in P]).astype(int)
    y = np.concatenate([p["y"] for p in P]).astype(np.float64)
    N = len(h)
    use = np.ones(N, bool); use[DEV[0]:DEV[1]] = False
    use &= rot >= 0
    assert (rot[DEV[0]:DEV[1]] == -1).all() and N == END
    idx = np.where(use)[0]
    order = idx[np.argsort(h[idx], kind="stable")]
    hs = h[order]
    cut = np.flatnonzero(np.diff(hs)) + 1
    starts = np.r_[0, cut]; ends = np.r_[cut, len(hs)]
    keep = (ends - starts) >= 2
    starts, ends = starts[keep], ends[keep]
    G = len(starts)
    gband_rot = np.zeros(G, int); size = ends - starts
    rng_meV = np.zeros(G); floor_sum = np.zeros(G); loo_sum = np.zeros(G); mixed_rot = 0
    for g in range(G):
        m = order[starts[g]:ends[g]]; yy = y[m]
        gband_rot[g] = rot[m[0]]; mixed_rot += int(len(set(rot[m])) > 1)
        rng_meV[g] = np.ptp(yy) * 1000
        floor_sum[g] = np.abs(yy - np.median(yy)).sum() * 1000
        if len(m) == 2:
            loo_sum[g] = 2 * abs(yy[0] - yy[1]) * 1000
        else:
            loo_sum[g] = sum(abs(yy[i] - np.median(np.delete(yy, i))) for i in range(len(m))) * 1000
    differ = rng_meV > 1e-3
    nrows = int(use.sum())
    earlier = json.loads(Path(EARLIER).read_text())["B_kept"]
    c1_all = earlier["selection_bias"]["c1_mae_by_band_all_dev"]
    c1_dup = {k: (v["c1_mae_meV"], v["c1_ci95"]) for k, v in earlier["dev_block"].items()}
    res = dict(rows_range="[0,500000) + [550000,3250000)", rows_included=nrows, unparsable=int(((rot < 0) & ~np.isin(np.arange(N), np.arange(*DEV))).sum()),
               groups=int(G), molecules_in_groups=int(size.sum()), share_of_rows_in_group=float(size.sum() / nrows),
               groups_differing_labels=int(differ.sum()), groups_with_mixed_rot_bands=mixed_rot,
               size_distribution={str(k): int((size == k).sum()) for k in range(2, 12)}, size_ge12=int((size >= 12).sum()),
               mean_range_meV_differing=float(rng_meV[differ].mean()), bands={}, c1_sources=dict(all_dev=c1_all, duplicate_dev=c1_dup))
    for nm, lo, hi in EDGES:
        sel = (gband_rot >= lo) & (gband_rot <= hi)
        band_rows = int(((rot[use] >= lo) & (rot[use] <= hi)).sum())
        if sel.sum() == 0:
            res["bands"][nm] = dict(groups=0); continue
        cnt = size[sel].astype(float)
        b = boot(dict(floor=floor_sum[sel], loo=loo_sum[sel], range=rng_meV[sel]), cnt)
        row = dict(groups=int(sel.sum()), groups_differing_labels=int(differ[sel].sum()), molecules=int(cnt.sum()),
                   share_of_band_rows_in_group=float(cnt.sum() / band_rows),
                   mean_loo_meV=float(loo_sum[sel].sum() / cnt.sum()), loo_ci95=ci(b["loo"]),
                   mean_floor_meV=float(floor_sum[sel].sum() / cnt.sum()), floor_ci95=ci(b["floor"]),
                   mean_range_meV=float(rng_meV[sel].mean()), range_ci95=ci(b["range"]))
        for tag, c1 in (("all_dev", c1_all.get(nm)), ("dup_dev", c1_dup.get(nm, (None,))[0])):
            if c1 is None: continue
            row[f"ratio_floor_over_c1_{tag}"] = dict(c1_meV=c1, value=row["mean_floor_meV"] / c1, ci95=ci(b["floor"] / c1))
            row[f"ratio_loo_over_c1_{tag}"] = dict(value=row["mean_loo_meV"] / c1, ci95=ci(b["loo"] / c1))
        if nm in c1_dup:
            c, (lo_, hi_) = c1_dup[nm]
            sd = (hi_ - lo_) / 3.92
            draw = np.random.default_rng(1).normal(c, sd, len(b["floor"]))
            row["ratio_floor_over_c1_dup_dev_with_c1_uncertainty"] = dict(value=row["mean_floor_meV"] / c, ci95=ci(b["floor"] / draw))
        res["bands"][nm] = row
    rule = {}
    two = {k: res["bands"].get(k, {}) for k in ("3-4", "5-7")}
    nd = {k: v.get("groups_differing_labels", 0) for k, v in two.items()}
    rule["groups_differing_labels_3_4_5_7"] = nd
    if min(nd.values()) < 300:
        rule["verdict"] = "INSUFFICIENT_N"
    else:
        R = {k: v["ratio_floor_over_c1_all_dev"] for k, v in two.items()}
        if all(r["value"] >= 0.5 and r["ci95"][0] >= 0.4 for r in R.values()): rule["verdict"] = "NOISE_FLOOR_CONFIRMED"
        elif any(r["ci95"][1] < 0.4 for r in R.values()): rule["verdict"] = "NOISE_FLOOR_REFUTED"
        else: rule["verdict"] = "NOISE_FLOOR_PARTIAL"
        rule["ratios_primary"] = R
    res["rule"] = rule; res["analyze_seconds"] = round(time.time() - t0)
    (HERE / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"keys": keys, "analyze": analyze}[sys.argv[1]]()
