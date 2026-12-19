"""GPU job, ONE pass (protocol.md Amendment 2): score the frozen C1 back on dev rows [501000,550000) with the original and the
control-calibrated peak masses (primary: all eligible pairs; secondary: eligible pairs with min(mn,mf) >= 0.10). The direction arm is closed.
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ARANGE3, HERE, pair_block, rt, watchdog  # noqa: E402
import calib  # noqa: E402
import exrbf_train as ex  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from models import TGTNet  # noqa: E402
from sidecar import Cohort, pair_index, sha256_file, to_device  # noqa: E402

C1_PATH = Path("D:/molgap-artifacts/tgt-stage3-exrbf-500k-20261206/kaggle_output/tgt_m3_exrbf_500k/C1_exrbf_frozen/final_ema.pt")
C1_SHA = "845b624a08285b79e43619a310c49c5bcaadaf360f653fbbf51344f3d4bcc263"
ANCHOR_49K = 92.005
FIRST, LAST = 1000, 50_000  # dev cohort rows -> source rows 501000..549999
RBF = 64


def reweight(probs, a, c, mn, mf, q):
    """Move mass between the two windows: total window mass and outside bins unchanged, within-window shapes unchanged."""
    total = mn + mf
    ratio = q[:, 0] / (q[:, 0] + q[:, 1]).clamp_min(1e-9)
    scale_near = (total * ratio) / mn.clamp_min(1e-12)
    scale_far = (total * (1.0 - ratio)) / mf.clamp_min(1e-12)
    scale = torch.ones_like(probs)
    rows = torch.arange(len(probs), device=probs.device)[:, None]
    offsets = ARANGE3.to(probs.device)[None]
    scale[rows, a[:, None] + offsets] = scale_near[:, None]
    scale[rows, c[:, None] + offsets] = scale_far[:, None]
    return probs * scale, (total * ratio - mn).abs().sum()


def rotatable_counts(source):
    import csv
    import gzip
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    pattern = Chem.MolFromSmarts("[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]")  # same SMARTS as oracle_bands.py
    want = {int(k): n for n, k in enumerate(source)}
    rot = np.zeros(len(source), np.int16)
    with gzip.open("D:/molgap-data/ogb_pcqm4mv2_raw/extracted/pcqm4m-v2/raw/data.csv.gz", "rt") as stream:
        for k, row in enumerate(csv.DictReader(stream)):
            if k > int(source.max()):
                break
            if k in want:
                mol = Chem.MolFromSmiles(row["smiles"])
                rot[want[k]] = 0 if mol is None else len(mol.GetSubstructMatches(pattern))
    return rot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    rt.add_inputs(parser, "m1")
    parser.add_argument("--out", type=Path, default=HERE / "evidence")
    parser.add_argument("--limit", type=int, default=0, help="smoke: first N dev rows after the gap (never in a real run)")
    args = parser.parse_args()
    cal_control = pickle.load(open(HERE / "evidence" / "final_control.pkl", "rb"))
    rt.configure_precision("fp32")
    torch.cuda.set_per_process_memory_fraction(min(0.95, 7.0e9 / torch.cuda.get_device_properties(0).total_memory))
    t0 = time.time()
    shards = rt.load_shards(args)
    dev = Cohort(args.fixed, shards, "development")
    rows = np.arange(FIRST, LAST if not args.limit else FIRST + args.limit)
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
    arms = ("original", "control", "control_thr")
    preds = {arm: np.full(len(rows), np.nan, np.float32) for arm in arms}
    position = {int(r): n for n, r in enumerate(rows)}
    stats = dict(eligible_pairs=0, pairs=0, near_mass_shift_abs={a: 0.0 for a in arms[1:]}, applied_pairs={a: 0 for a in arms[1:]}, mol_with_eligible=0)  # near_mass_shift_abs = summed |new - old near-window mass|
    batches = rt.Batches(dev, 256, rows=rows)
    with torch.no_grad():
        for step in range(len(batches)):
            cpu, brows = batches[step]
            b = to_device(cpu)
            mask = b.execution_layout["mask"]
            size, widest = mask.shape
            idx = pair_index(b, only_valid=False)
            g, i, j = idx
            pair = m1(b)[1]  # one forward serves the original distribution and the directional features
            probs = m1.logits(pair, *idx).log_softmax(-1).exp()  # identical to ex.pair_log_probs(...).exp()
            block = pair_block(m1, b, idx, pair=pair, need_dir=False)
            elig = block["elig"]
            original = c1.dist_in.features(probs)
            keep = {k: block[k][elig].cpu().numpy() for k in ("mn", "mf", "hn", "hf", "ent", "spd", "a", "c", "elem_lo",
                                                              "elem_hi", "deg_lo", "deg_hi", "ring_lo", "ring_hi")}
            inputs = {"original": original}
            q_all = torch.from_numpy(calib.predict(cal_control, keep, "control")).to(probs.device)
            minor = torch.minimum(block["mn"], block["mf"])[elig] >= 0.10
            for arm in ("control", "control_thr"):
                apply = torch.ones_like(minor) if arm == "control" else minor
                mod = probs.clone()
                sel = elig.clone()
                sel[elig] = apply
                q = q_all[apply]
                mod[sel], shift = reweight(probs[sel], block["a"][sel], block["c"][sel], block["mn"][sel], block["mf"][sel], q)
                inputs[arm] = torch.cat((mod @ rbf_table, original[:, RBF:]), -1)  # RBF expectation only; entropy/std stay original
                stats["near_mass_shift_abs"][arm] += float(shift)
                stats["applied_pairs"][arm] += int(sel.sum())
            stats["eligible_pairs"] += int(elig.sum()); stats["pairs"] += len(g)
            stats["mol_with_eligible"] += int(len(torch.unique(g[elig])))

            def delta(features):
                encoded = c1.dist_in.mlp(features)
                out = encoded.new_zeros((size, widest, widest, encoded.shape[-1]))
                out[g, i, j] = out[g, j, i] = encoded
                return out.permute(0, 3, 1, 2)

            for arm in arms:
                value = (c1(b, delta=delta(inputs[arm]))[0].float() * std + mean).cpu().numpy()
                for r, v in zip(brows, value):
                    preds[arm][position[int(r)]] = v
            watchdog()
            if step % 20 == 0:
                print(f"batch {step + 1}/{len(batches)} {time.time() - t0:.0f}s vram_peak {torch.cuda.max_memory_reserved() / 1e9:.2f} GB", flush=True)
    rot = rotatable_counts(rows + 500_000)
    truth = dev.labels[rows].astype(np.float64)
    err = {arm: np.abs(preds[arm].astype(np.float64) - truth) * 1000.0 for arm in arms}
    block_id = (rows - FIRST) // 1000
    ub, inv = np.unique(block_id, return_inverse=True)
    counts = np.bincount(inv).astype(np.float64)
    pick = np.random.default_rng(1).integers(0, len(ub), (5000, len(ub)))

    def paired(first, second):
        diff = err[second] - err[first]
        sums = np.bincount(inv, weights=diff)
        means = sums[pick].sum(1) / counts[pick].sum(1)
        return dict(diff_meV=float(diff.mean()), ci95=[float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))])

    bands = {"0": rot == 0, "1-2": (rot >= 1) & (rot <= 2), "3-4": (rot >= 3) & (rot <= 4), "5-7": (rot >= 5) & (rot <= 7), ">=8": rot >= 8}
    by_band = {}
    for name, sel in bands.items():
        by_band[name] = dict(molecules=int(sel.sum()), original_mae=float(err["original"][sel].mean()),
                             control_minus_original=float((err["control"] - err["original"])[sel].mean()),
                             control_thr_minus_original=float((err["control_thr"] - err["original"])[sel].mean()))
        sums = np.bincount(inv[sel], weights=(err["control"] - err["original"])[sel], minlength=len(ub))
        cnt = np.bincount(inv[sel], minlength=len(ub)).astype(np.float64)
        m = sums[pick].sum(1) / np.maximum(cnt[pick].sum(1), 1)
        by_band[name]["control_ci95"] = [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
    result = dict(rows=len(rows), mae_meV={arm: float(err[arm].mean()) for arm in arms}, anchor_49k_meV=ANCHOR_49K,
                  original_reproduces_anchor=bool(abs(err["original"].mean() - ANCHOR_49K) < 0.05) if not args.limit else None,
                  control_vs_original=paired("original", "control"), control_thr_vs_original=paired("original", "control_thr"),
                  by_rotatable_band=by_band, stats=stats, seconds=time.time() - t0,
                  vram_peak_gb=torch.cuda.max_memory_reserved() / 1e9)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / f"final_preds{'_smoke' if args.limit else ''}.npz", rows=rows + 500_000, truth_eV=truth, **preds)
    (HERE / f"final_result{'_smoke' if args.limit else ''}.json").write_text(json.dumps(result, indent=1))
    print("RESULT", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
