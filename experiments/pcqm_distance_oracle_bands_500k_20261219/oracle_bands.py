"""Inference-only distance-substitution diagnostic on dev rows [500000, 550000). See protocol.md.

Feeds C1 (Expected-RBF back) and the M2 oracle back with true / bin-centre DFT distances on all, near (1-3 hop) or far (>3 hop)
pairs and writes per-molecule predictions to evidence/oracle_bands_preds.npz. Score it with analyze.py.
Run through platforms/local/local_sched.py (GPU job) and platforms/local/run.py --script.
"""
import argparse
import gzip
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pcqm_tgt_stage3_exrbf_500k_20261206"))

import runtime as rt  # noqa: E402  # sets the 500K parent and worktree src import paths
import exrbf_train as ex  # noqa: E402
import numpy as np  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402
from eval_gates import clean_distance  # noqa: E402
import models  # noqa: E402
from models import RBF_CENTERS, RBF_MAX, TGTNet  # noqa: E402
from sidecar import (BIN_CENTERS, DEV_START, Cohort, dense_positions, distance_bins, pair_index,  # noqa: E402
                     shortest_paths, sha256_file, to_device)

# The 500K parent calls construct_family_model(None, None); since commit 3d2333038 the backbone init needs recipe.seed.
# Weights are always overwritten by strict load_state_dict, so a seed-42 init (the old fixed backbone) is only a shape donor.
_construct = models.construct_family_model
models.construct_family_model = lambda recipe, state: _construct(SimpleNamespace(seed=42), state)

C1_PATH = Path("D:/molgap-artifacts/tgt-stage3-exrbf-500k-20261206/kaggle_output/tgt_m3_exrbf_500k/C1_exrbf_frozen/final_ema.pt")
C1_SHA = "845b624a08285b79e43619a310c49c5bcaadaf360f653fbbf51344f3d4bcc263"
RAW_CSV = "D:/molgap-data/ogb_pcqm4mv2_raw/extracted/pcqm4m-v2/raw/data.csv.gz"
ROT_SMARTS = "[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]"  # same count as mining-20261214/mine_errors.py
VRAM_LIMIT, RAM_FLOOR = 7.2e9, 3e9
# Pre-registered (protocol.md): C1_P, C1_{T,Q}_{all,near,far}, M2_*. Post-hoc controls added after the first pass (see decision.md):
# selectors h12/h3/h46/h7p (1-2, 3, 4-6, >6 hops); Tk = exact true RBF but the PREDICTED entropy/std kept; Z = predicted RBF with
# entropy = std = 0; M3_* = the M2 back fine-tuned on M1 samples (K=1 mode input reproduces 93.571).
PARTS = ("all", "near", "far", "h12", "h3", "h46", "h7p")
C1_CONDITIONS = ("C1_P", *(f"C1_T_{p}" for p in PARTS), *(f"C1_Q_{p}" for p in PARTS[:3]),
                 *(f"C1_Tk_{p}" for p in PARTS), *(f"C1_Z_{p}" for p in PARTS))
M2_CONDITIONS = ("M2_repro", "M2_Pexp", "M2_Pmode", "M2_T_all", "M2_T_near", "M2_T_far", "M2_Q_all", "M2_Q_near", "M2_Q_far")
M3_CONDITIONS = ("M3_P", "M3_T_all", "M3_T_near", "M3_T_far", "M3_Q_all", "M3_Q_near", "M3_Q_far")
BANDS = 5  # hop bands: 1, 2, 3, 4-6, >6


def watchdog():
    used = torch.cuda.mem_get_info()
    device_used = used[1] - used[0]
    if device_used > VRAM_LIMIT or torch.cuda.max_memory_reserved() > VRAM_LIMIT:
        raise SystemExit(f"WATCHDOG: VRAM {device_used / 1e9:.2f} GB > {VRAM_LIMIT / 1e9:.1f} GB")
    if psutil.virtual_memory().available < RAM_FLOOR:
        raise SystemExit("WATCHDOG: free RAM < 3 GB")


def rotatable_counts(source_idx):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    pattern = Chem.MolFromSmarts(ROT_SMARTS)
    want = {int(k): n for n, k in enumerate(source_idx)}
    rot = np.full(len(source_idx), -1, np.int16)
    label = np.zeros(len(source_idx))
    with gzip.open(RAW_CSV, "rt") as stream:
        for k, row in enumerate(csv.DictReader(stream)):
            if k >= DEV_START + len(source_idx):
                break
            if k in want:
                mol = Chem.MolFromSmiles(row["smiles"])
                rot[want[k]] = -1 if mol is None else len(mol.GetSubstructMatches(pattern))
                label[want[k]] = float(row["homolumogap"])
    return rot, label


def band_index(spd):
    band = torch.full_like(spd, 4)
    band[spd <= 6] = 3
    band[spd == 3] = 2
    band[spd == 2] = 1
    band[spd == 1] = 0
    return band


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    rt.add_inputs(parser, "m1", "m2", "m3")
    parser.add_argument("--out", type=Path, default=HERE / "evidence")
    parser.add_argument("--dev-rows", type=int, default=50_000, help="smoke: first N dev rows only")
    parser.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()
    rt.configure_precision("fp32")
    torch.cuda.set_per_process_memory_fraction(min(0.95, 7.0e9 / torch.cuda.get_device_properties(0).total_memory))
    t0 = time.time()
    shards = rt.load_shards(args)
    dev = Cohort(args.fixed, shards, "development")
    if args.dev_rows < dev.num_rows:
        dev.num_rows = args.dev_rows
    n = dev.num_rows
    source = DEV_START + np.arange(n)
    rot, csv_label = rotatable_counts(source)
    assert np.abs(csv_label - dev.labels[:n]).max() < 2e-3, "raw CSV labels disagree with the sidecar-aligned dev labels"
    unparsable = int((rot < 0).sum())  # mine_errors.py counts these as 0 rotatable bonds; kept the same and reported
    rot[rot < 0] = 0
    print(f"rows {n}, unparsable SMILES {unparsable}, rotatable-bond counts ready, {time.time() - t0:.0f}s", flush=True)

    if sha256_file(C1_PATH) != C1_SHA:
        raise ValueError("C1 checkpoint differs")
    saved = torch.load(C1_PATH, map_location="cpu", weights_only=False)
    mean, std = saved["identity"]["task"]["norm"]
    m1 = rt.accepted_model("m1", args.m1).eval().requires_grad_(False)
    m2 = rt.accepted_model("m2", args.m2).eval().requires_grad_(False)
    m3 = rt.accepted_model("m3", args.m3).eval().requires_grad_(False)
    c1 = TGTNet("m2").cuda()
    c1.dist_in = ex.ExpectedRBFDistanceInput.from_pretrained(c1.dist_in)
    c1.load_state_dict(saved["model"], strict=True)
    c1.eval().requires_grad_(False)
    centers = c1.dist_in.centers
    bin_centers = BIN_CENTERS.cuda()
    shas = dict(c1=C1_SHA, m1=sha256_file(args.m1), m2=sha256_file(args.m2), m3=sha256_file(args.m3))

    preds = {name: np.full(n, np.nan, np.float32) for name in (*C1_CONDITIONS, *M2_CONDITIONS, *M3_CONDITIONS)}
    # per-molecule M1 distance errors by hop band (valid pairs): expected-distance abs error sum/count, mode error (d < 8 A) sum/count
    exp_sum, exp_cnt = np.zeros((n, BANDS)), np.zeros((n, BANDS), np.int32)
    mode_sum, mode_cnt = np.zeros((n, BANDS)), np.zeros((n, BANDS), np.int32)
    natoms = np.zeros(n, np.int16)
    valid_mol = np.zeros(n, bool)

    batches = rt.Batches(dev, args.batch)
    checked = False
    with torch.no_grad():
        for step in range(len(batches)):
            cpu, rows = batches[step]
            b = to_device(cpu)
            mask = b.execution_layout["mask"]
            size, widest = mask.shape
            idx = pair_index(b, only_valid=False)
            g, i, j = idx
            probs = ex.pair_log_probs(m1, b, idx).exp()
            pos = dense_positions(b)
            d = (pos[g, i] - pos[g, j]).norm(dim=-1)
            tb = distance_bins(d)
            ok = b.valid_mol[g]
            spd = shortest_paths(b)[g, i, j]
            near, far = ok & (spd <= 3), ok & (spd > 3)
            sel = dict(all=ok, near=near, far=far, h12=ok & (spd <= 2), h3=ok & (spd == 3), h46=ok & (spd >= 4) & (spd <= 6), h7p=ok & (spd > 6))

            # ---- M1 distance error by hop band
            expected = (probs * bin_centers).sum(-1)
            mode = bin_centers[probs.argmax(-1)]
            band = band_index(spd)
            flat = g * BANDS + band
            def accumulate(values, keep):
                total = torch.zeros(size * BANDS, device=d.device, dtype=torch.float64).index_add_(0, flat[keep], values[keep].double())
                count = torch.bincount(flat[keep], minlength=size * BANDS)
                return total.view(size, BANDS).cpu().numpy(), count.view(size, BANDS).cpu().numpy()
            s, c = accumulate((expected - d).abs(), ok)
            exp_sum[rows], exp_cnt[rows] = s, c
            s, c = accumulate((mode - d).abs(), ok & (d < 8.0))
            mode_sum[rows], mode_cnt[rows] = s, c
            natoms[rows] = mask.sum(1).cpu().numpy()
            valid_mol[rows] = b.valid_mol.cpu().numpy()

            # ---- C1
            pred_features = c1.dist_in.features(probs)
            zeros2 = pred_features.new_zeros(len(d), 2)
            exact = torch.cat((torch.exp(-0.5 * ((d.clamp(0.0, RBF_MAX)[:, None] - centers) / (RBF_MAX / (RBF_CENTERS - 1))).square()), zeros2), -1)
            quant = torch.cat((c1.dist_in.rbf_table[tb], zeros2), -1)

            def c1_delta(features):
                encoded = c1.dist_in.mlp(features)
                delta = encoded.new_zeros((size, widest, widest, encoded.shape[-1]))
                delta[g, i, j] = delta[g, j, i] = encoded
                return delta.permute(0, 3, 1, 2)

            def c1_run(features):
                return (c1(b, delta=c1_delta(features))[0].float() * std + mean).cpu().numpy()

            if not checked:
                reference = c1.dist_in(probs, mask, idx)
                assert torch.equal(reference, c1_delta(pred_features)), "C1 delta rebuild differs from ExpectedRBFDistanceInput"
                checked = True
            preds["C1_P"][rows] = c1_run(pred_features)
            exact_keep = torch.cat((exact[:, :RBF_CENTERS], pred_features[:, RBF_CENTERS:]), -1)  # true RBF, predicted entropy/std
            zero_unc = torch.cat((pred_features[:, :RBF_CENTERS], zeros2), -1)  # predicted RBF, no uncertainty features
            for kind, alt in (("T", exact), ("Q", quant), ("Tk", exact_keep), ("Z", zero_unc)):
                for part, keep in sel.items():
                    if f"C1_{kind}_{part}" in preds:
                        preds[f"C1_{kind}_{part}"][rows] = c1_run(torch.where(keep[:, None], alt, pred_features))

            # ---- M2 oracle back (scalar distance input)
            def dense(values):
                out = values.new_zeros((size, widest, widest))
                out[g, i, j] = out[g, j, i] = values
                return out

            def m2_run(distance):
                return (m2(b, delta=m2.dist_in(distance, mask))[0].float() * std + mean).cpu().numpy()

            preds["M2_repro"][rows] = m2_run(clean_distance(b) * b.valid_mol[:, None, None])
            preds["M2_Pexp"][rows] = m2_run(dense(expected))
            preds["M2_Pmode"][rows] = m2_run(dense(mode))
            true_centres = bin_centers[tb]
            for kind, alt in (("T", d), ("Q", true_centres)):
                for part in ("all", "near", "far"):
                    preds[f"M2_{kind}_{part}"][rows] = m2_run(dense(torch.where(sel[part], alt, expected)))
            # ---- M3 (M2 back fine-tuned on M1 samples); K=1 input = M1 mode centre, as in the Gate 3 K=1 baseline (93.571)
            def m3_run(distance):
                return (m3(b, delta=m3.dist_in(distance, mask))[0].float() * std + mean).cpu().numpy()

            preds["M3_P"][rows] = m3_run(dense(mode))
            for kind, alt in (("T", d), ("Q", true_centres)):
                for part in ("all", "near", "far"):
                    preds[f"M3_{kind}_{part}"][rows] = m3_run(dense(torch.where(sel[part], alt, mode)))
            watchdog()
            if step % 20 == 0:
                print(f"batch {step + 1}/{len(batches)} {time.time() - t0:.0f}s vram_peak {torch.cuda.max_memory_reserved() / 1e9:.2f} GB", flush=True)

    if any(np.isnan(v).any() for v in preds.values()):
        raise RuntimeError("Some rows were not predicted")
    args.out.mkdir(parents=True, exist_ok=True)
    name = "oracle_bands_preds.npz" if n == 50_000 else f"smoke_{n}.npz"
    np.savez_compressed(args.out / name, source_idx=source, truth_eV=dev.labels[:n].astype(np.float32), rot=rot, valid=valid_mol,
                        natoms=natoms, exp_sum=exp_sum, exp_cnt=exp_cnt, mode_sum=mode_sum, mode_cnt=mode_cnt,
                        norm=np.array([mean, std]), **{f"pred_{k}": v for k, v in preds.items()},
                        meta_json=json.dumps(dict(shas=shas, unparsable_smiles=unparsable, vram_peak_gb=torch.cuda.max_memory_reserved() / 1e9, seconds=time.time() - t0,
                                                  torch=torch.__version__, gpu=torch.cuda.get_device_name())))
    truth = dev.labels[:n].astype(np.float64)
    for k in (*C1_CONDITIONS, *M2_CONDITIONS, *M3_CONDITIONS):
        print(f"{k:10s} MAE {np.abs(preds[k].astype(np.float64) - truth).mean() * 1000:.3f} meV", flush=True)
    print(f"DONE {time.time() - t0:.0f}s peak VRAM {torch.cuda.max_memory_reserved() / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
