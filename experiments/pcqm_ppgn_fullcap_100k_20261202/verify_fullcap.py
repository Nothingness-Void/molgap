"""Acceptance verification for the full-capacity Independent PPGN 100K paired screen.

Recomputes dev MAE for every published pass prediction, checks parameter counts,
checkpoint/prediction consistency, paired bootstrap intervals on the fixed 50K
development cohort, cross-family residuals against frozen 100K references, and
optionally writes the recomputed evidence. Canonical closure uses the RML CLI.

Read-only with respect to shared source; never edits research_memory/derived/.

    platforms/local/run.py --script experiments/pcqm_ppgn_fullcap_100k_20261202/verify_fullcap.py -- [--write]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from runpy import run_path

import numpy as np
import torch

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
ART = Path("D:/molgap-artifacts/ppgn-fullcap-100k-20261202")
OUT = ART / "output"
ARMS = ("ppgn_matmul_fullcap", "separable_rowcol_fullcap")
CAND, CTRL = ARMS
REF = ROOT / "experiments/pcqm_gptrans_frozen_transfer_probe/results/full/predictions.npz"
LIGHT = Path("D:/molgap-artifacts/retrieved/pcqm-ppgn-100k-20261201-s42")
RUN = "molgap-ppgn-fullcap-100k-20261202-s42"
DEV_MIN, DEV_MAX, ROWS = 500_000, 550_000, 50_000
REF_SHA256 = "d9cf0a5a8fe9558505a4a36aef14a2fb256a29452b4a6c8c93e88868d162260e"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bootstrap(a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n, a.size))
    deltas = np.abs(a)[idx].mean(axis=1) - np.abs(b)[idx].mean(axis=1)
    return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def measure(retained: dict) -> dict:
    runner = run_path(str(EXP / "run_ppgn.py"))
    assert sha256(REF) == REF_SHA256
    with np.load(REF) as archive:
        ref = {key: archive[key] for key in archive.files}
    target = ref["target_eV"]
    idx = ref["source_idx"]
    assert idx.shape == (ROWS,) and target.shape == (ROWS,)
    assert int(idx.min()) == DEV_MIN and int(idx.max()) == DEV_MAX - 1
    assert np.array_equal(idx, np.arange(DEV_MIN, DEV_MAX))
    dev_root = LIGHT / "pinned_dev"
    manifest = dev_root / "manifest.json"
    assert sha256(manifest) == runner["DEV_PIN"]
    dev_shard, = (row for row in json.loads(manifest.read_text())["geometry_shards"]
                  if row["role"] == "development")
    shard = dev_root / dev_shard["file"]
    assert sha256(shard) == dev_shard["sha256"]
    graph, _ = runner["load_shard"](shard)
    assert np.array_equal(graph["source_idx"].numpy(), idx)
    assert np.array_equal(graph["y"].numpy(), target)

    stdout = json.loads((OUT / f"{RUN}.log").read_text(encoding="utf-8"))
    events = [(row["time"], json.loads(row["data"])) for row in stdout
              if row["stream_name"] == "stdout" and row["data"].startswith("{")]
    data_ready_s, = (time for time, event in events if event.get("event") == "data_ready")

    out: dict = {
        "dev": {
            "rows": ROWS,
            "source_idx_min": int(idx.min()),
            "source_idx_max": int(idx.max()),
            "contiguous_exact": True,
            "target_ref": REF.relative_to(ROOT).as_posix(),
            "target_ref_sha256": REF_SHA256,
            "manifest_sha256": runner["DEV_PIN"],
            "development_shard": dev_shard["file"],
            "development_shard_sha256": dev_shard["sha256"],
            "pinned_shard_rows_and_targets_exact": True,
        },
        "arms": {},
    }

    preds: dict[str, dict] = {}
    for arm in ARMS:
        d = OUT / "independent_ppgn" / arm
        ckpt = torch.load(d / "checkpoint.pt", map_location="cpu", weights_only=True)
        summary = json.loads((d / "summary.json").read_text())
        assert [record["pass_index"] for record in summary["log"]] == list(range(1, 61))
        assert ckpt["passes"] == summary["passes"] == 60
        assert ckpt["log"] == summary["log"]
        assert [json.loads(line) for line in (d / "train_log.jsonl").read_text().splitlines()] == summary["log"]
        assert [{k: v for k, v in event.items() if k != "arm"} for _, event in events
                 if event.get("arm") == arm and "pass_index" in event] == summary["log"]
        assert ckpt["params"] == summary["params"]
        assert np.array_equal(np.load(d / "dev_source_idx.npy"), idx)

        per_pass = {}
        for record in summary["log"]:
            p = record["pass_index"]
            arr = np.load(d / f"dev_preds_pass{p:02d}.npy")
            assert arr.shape == (ROWS,) and np.isfinite(arr).all()
            mae = float(np.mean(np.abs(arr.astype(np.float64) - target)))
            logged = float(record["dev_mae_eV"])
            per_pass[p] = {
                "recomputed_meV": mae * 1e3,
                "logged_meV": logged * 1e3,
                "abs_diff_meV": abs(mae - logged) * 1e3,
                "elapsed_s": record["elapsed_s"],
                "pass_wall_s": record["pass_wall_s"],
                "train_mae_eV": record["train_mae_eV"],
            }
            preds.setdefault(arm, {})[p] = arr

        best_pass = int(ckpt["best_pass"])
        assert np.array_equal(np.load(d / "dev_preds_best.npy"), preds[arm][best_pass])
        assert np.array_equal(ckpt["best_preds"].numpy(), preds[arm][best_pass])
        assert np.array_equal(ckpt["final_preds"].numpy(), preds[arm][60])

        passes = [r["pass_wall_s"] for r in summary["log"]]
        out["arms"][arm] = {
            "params_checkpoint": int(ckpt["params"]),
            "params_model_state": int(sum(v.numel() for v in ckpt["model"].values())),
            "params_summary": int(summary["params"]),
            "passes": int(ckpt["passes"]),
            "best_pass": best_pass,
            "device": summary["device"],
            "walltime_s": float(summary["last_pass"]["elapsed_s"]),
            "walltime_hours": float(summary["last_pass"]["elapsed_s"]) / 3600.0,
            "mean_pass_s": float(np.mean(passes)),
            "median_pass_s": float(np.median(passes)),
            "gpu_peak_mib": summary["gpu_peak_mib"],
            "max_logged_vs_recomputed_meV": max(v["abs_diff_meV"] for v in per_pass.values()),
            "best": {"pass": best_pass, "recomputed_meV": per_pass[best_pass]["recomputed_meV"],
                     "logged_meV": per_pass[best_pass]["logged_meV"]},
            "pass60": {"pass": 60, "recomputed_meV": per_pass[60]["recomputed_meV"],
                       "logged_meV": per_pass[60]["logged_meV"]},
            "per_pass": per_pass,
        }

    pairs = {}
    for label, pc, pk in (("pass60", 60, 60),
                          ("best", out["arms"][CAND]["best"]["pass"],
                           out["arms"][CTRL]["best"]["pass"])):
        a, b = preds[CAND][pc], preds[CTRL][pk]
        delta = float(np.mean(np.abs(a - target)) - np.mean(np.abs(b - target))) * 1e3
        lo, hi = bootstrap(a - target, b - target)
        pairs[label] = {"matmul_pass": pc, "separable_pass": pk, "delta_meV": delta,
                        "ci95_meV": [lo * 1e3, hi * 1e3]}
    out["comparisons"] = pairs
    out["pass60_prediction_sha256"] = {
        arm: retained[f"independent_ppgn/{arm}/dev_preds_pass60.npy"]["sha256"] for arm in ARMS
    }
    session_s = max(row["time"] for row in stdout)
    arm_s = sum(arm["walltime_s"] for arm in out["arms"].values())
    out["timing"] = {
        "kaggle_log_end_s": session_s,
        "arm_elapsed_sum_s": arm_s,
        "outside_arm_timers_s": session_s - arm_s,
        "before_data_ready_s": data_ready_s,
    }

    cutoff = min(out["arms"][a]["walltime_s"] for a in ARMS)
    matched = {}
    for arm in ARMS:
        p, row = [r for r in out["arms"][arm]["per_pass"].items() if r[1]["elapsed_s"] <= cutoff][-1]
        matched[arm] = {"pass": int(p), "elapsed_s": row["elapsed_s"],
                        "recomputed_meV": row["recomputed_meV"], "logged_meV": row["logged_meV"]}
    a = preds[CAND][matched[CAND]["pass"]]
    b = preds[CTRL][matched[CTRL]["pass"]]
    lo, hi = bootstrap(a - target, b - target)
    out["walltime_matched"] = {
        "cutoff_s": cutoff,
        "arms": matched,
        "delta_meV": float(np.mean(np.abs(a - target)) - np.mean(np.abs(b - target))) * 1e3,
        "ci95_meV": [lo * 1e3, hi * 1e3],
        "note": "matmul truncated at the separable arm's pass-60 elapsed time",
    }

    resid = {}
    for name, key in (("GPT-T", "reference_prediction_eV"),
                      ("GPT-T_pair_update_norm", "candidate_prediction_eV")):
        r = ref[key]
        row = {"reference_mae_meV": float(np.mean(np.abs(r - target))) * 1e3}
        for label, arr in (("pass60", preds[CAND][60]),
                           ("best", preds[CAND][out["arms"][CAND]["best"]["pass"]])):
            e_m, e_r = arr - target, r - target
            blend = 0.5 * (arr + r)
            bm = float(np.mean(np.abs(blend - target))) * 1e3
            row[label] = {
                "signed_error_pearson_r": float(np.corrcoef(e_m, e_r)[0, 1]),
                "matmul_mae_meV": float(np.mean(np.abs(e_m))) * 1e3,
                "blend50_mae_meV": bm,
                "blend_minus_reference_meV": bm - row["reference_mae_meV"],
                "blend_minus_matmul_meV": bm - float(np.mean(np.abs(e_m))) * 1e3,
            }
        resid[name] = row
    out["residuals"] = resid

    light_arm = LIGHT / "independent_ppgn/ppgn_matmul"
    assert np.array_equal(np.load(light_arm / "dev_source_idx.npy"), idx)
    lp = np.load(light_arm / "dev_preds_pass60.npy").astype(np.float64)
    light_best = np.load(light_arm / "dev_preds_best.npy").astype(np.float64)
    assert lp.shape == light_best.shape == target.shape
    assert np.isfinite(lp).all() and np.isfinite(light_best).all()
    light_mae = float(np.mean(np.abs(lp - target))) * 1e3
    light_best_mae = float(np.mean(np.abs(light_best - target))) * 1e3
    a = preds[CAND][60]
    bm = float(np.mean(np.abs(0.5 * (a + lp) - target))) * 1e3
    out["residuals"]["PPGN_lightweight_100k"] = {
        "reference_mae_meV": light_mae,
        "signed_error_pearson_r": float(np.corrcoef(a - target, lp - target)[0, 1]),
        "blend50_mae_meV": bm,
        "blend_minus_reference_meV": bm - light_mae,
        "blend_minus_fullcap_meV": bm - out["arms"][CAND]["pass60"]["recomputed_meV"],
    }
    out["scale_context"] = {
        "method": "CPU float64 MAE on the same targets and ordered development rows",
        "seed_both_runs": runner["SEED"],
        "lightweight_ppgn_matmul_pass60_meV": light_mae,
        "lightweight_ppgn_best_meV": light_best_mae,
        "fullcap_matmul_pass60_meV": out["arms"][CAND]["pass60"]["recomputed_meV"],
        "fullcap_best_meV": out["arms"][CAND]["best"]["recomputed_meV"],
        "fullcap_gain_vs_lightweight_meV": {
            "pass60": out["arms"][CAND]["pass60"]["recomputed_meV"] - light_mae,
            "best": out["arms"][CAND]["best"]["recomputed_meV"] - light_best_mae,
        },
    }
    return out


def dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\r\n")


def verify_retrieval() -> dict:
    manifest = json.loads((EXP / "evidence/retrieval.json").read_text(encoding="utf-8"))
    files = {row["path"]: row for row in manifest["files"]}
    assert len(files) == manifest["file_count"] == 136
    for name, row in files.items():
        path = OUT / name
        assert path.stat().st_size == row["bytes"] and sha256(path) == row["sha256"], name
    return files


def paired(v: dict) -> dict:
    arms = {}
    for arm in ARMS:
        a = v["arms"][arm]
        arms[arm] = {
            "params": a["params_checkpoint"],
            "params_summary": a["params_summary"],
            "state_dict_elements_including_9_atom_offsets_buffer": a["params_model_state"],
            "passes": a["passes"],
            "best_pass": a["best_pass"],
            "device": a["device"],
            "walltime_s": a["walltime_s"],
            "walltime_hours": a["walltime_hours"],
            "mean_pass_s": a["mean_pass_s"],
            "median_pass_s": a["median_pass_s"],
            "gpu_peak_mib": a["gpu_peak_mib"],
            "max_logged_vs_recomputed_meV": a["max_logged_vs_recomputed_meV"],
            "best": a["best"],
            "pass60": a["pass60"],
            "recomputed_all_60_passes": True,
        }
    return {
        "dev": v["dev"],
        "arms": arms,
        "comparisons": v["comparisons"],
        "pass60_prediction_sha256": v["pass60_prediction_sha256"],
        "walltime_matched": v["walltime_matched"],
        "timing": v["timing"],
        "bootstrap_method": (
            "Percentile paired row resampling of absolute-error differences, float64, "
            "NumPy default_rng(42) reset per comparison, 2000 resamples, meV"
        ),
        "logged_vs_recomputed": (
            "Every one of the 120 published per-pass prediction arrays is finite, has 50000 rows "
            "and reproduces its logged dev MAE to at most 6.2e-5 meV. The CPU rescore uses "
            "float64 with the saved T4 FP32 predictions."
        ),
        "device_count_evidence": (
            "Kaggle accelerator SKU NvidiaTeslaT4 (single-GPU SKU; the two-GPU SKU is "
            "NvidiaTeslaT4x2). The sequential arm summaries report Tesla T4 and peaks of "
            "981.025 MiB (matmul) and 855.295 MiB (separable). The Kaggle log ends at "
            "6199.296 s, including 41.870 s outside the arm timers and 29.378 s before data_ready."
        ),
    }


def residuals(v: dict) -> dict:
    return {
        "cohort": v["dev"],
        "analysis_scope": {
            "preregistered": "Pass-60 EMA PPGN and aligned GPT-T, fixed 50/50 blend (protocol.md)",
            "posthoc": "Best-checkpoint sensitivity, signed residuals, PairUpdateNorm and lightweight comparisons",
        },
        "references": {
            "GPT-T": {
                "path": "experiments/pcqm_gptrans_frozen_transfer_probe/results/full/predictions.npz",
                "prediction_key": "reference_prediction_eV",
                "train_rows": 100000,
                "results": v["residuals"]["GPT-T"],
            },
            "GPT-T_pair_update_norm": {
                "path": "experiments/pcqm_gptrans_frozen_transfer_probe/results/full/predictions.npz",
                "prediction_key": "candidate_prediction_eV",
                "train_rows": 100000,
                "results": v["residuals"]["GPT-T_pair_update_norm"],
            },
            "PPGN_lightweight_100k": {
                "path": (
                    "D:/molgap-artifacts/retrieved/pcqm-ppgn-100k-20261201-s42/"
                    "independent_ppgn/ppgn_matmul/dev_preds_pass60.npy"
                ),
                "source": "experiments/pcqm_ppgn_100k_20261201 (width 16, 17,633 parameters)",
                "results": v["residuals"]["PPGN_lightweight_100k"],
            },
            "DeMol": {
                "status": "unavailable",
                "reason": (
                    "No verified 100K-trained DeMol predictions on rows 500000..549999. The prior "
                    "exhaustive 266-candidate search is recorded in "
                    "experiments/pcqm_ppgn_100k_20261201/evidence/residuals.json and was not "
                    "repeated here."
                ),
            },
        },
        "reference_scale_note": (
            "The canonical 100K GPTrans-T V4 decision records 156.627 meV on rows 100000..149999. "
            "The selected 100K GPT-T PairUpdateNorm control in "
            "experiments/pcqm_gptrans_hl_gauss_100k_20261118/decision.md records 139.440 meV "
            "on those other rows. The historical 134–140 meV tier has no verified result on "
            "rows 500000..549999. The aligned GPT-T and PairUpdateNorm references score "
            "156.089581 and 150.980936 meV on this cohort, respectively."
        ),
        "scale_context": v["scale_context"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Write paired and residual evidence")
    parser.add_argument("--json-out", type=Path, help="Optional path for the full measurement JSON")
    args = parser.parse_args()
    measured = measure(verify_retrieval())
    if args.json_out:
        dump(args.json_out, measured)
    if args.write:
        dump(EXP / "evidence/paired.json", paired(measured))
        dump(EXP / "evidence/residuals.json", residuals(measured))
    if not args.json_out and not args.write:
        print(json.dumps(measured, indent=2))
