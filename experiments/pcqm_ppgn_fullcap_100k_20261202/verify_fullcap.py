"""Acceptance verification for the full-capacity Independent PPGN 100K paired screen.

Recomputes dev MAE for every published pass prediction, checks parameter counts,
checkpoint/prediction consistency, paired bootstrap intervals on the fixed 50K
development cohort, cross-family residuals against frozen 100K references, and
optionally writes the committed evidence/closure artifacts.

Read-only with respect to shared source; never edits research_memory/derived/.

    python experiments/pcqm_ppgn_fullcap_100k_20261202/verify_fullcap.py            # print JSON
    python experiments/pcqm_ppgn_fullcap_100k_20261202/verify_fullcap.py --write    # write artifacts
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
ART = Path("D:/molgap-artifacts/ppgn-fullcap-100k-20261202")
OUT = ART / "output"
ARMS = ("ppgn_matmul_fullcap", "separable_rowcol_fullcap")
CAND, CTRL = ARMS
REF = ROOT / "experiments/pcqm_gptrans_frozen_transfer_probe/results/full/predictions.npz"
LIGHT = Path("D:/molgap-artifacts/retrieved/pcqm-ppgn-100k-20261201-s42/independent_ppgn")
RUN = "molgap-ppgn-fullcap-100k-20261202-s42"
TRAJ = "TB-independent-ppgn-fullcap-100k-20261202"
DEV_MIN, DEV_MAX, ROWS = 500_000, 550_000, 50_000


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


def measure() -> dict:
    ref = np.load(REF)
    target = ref["target_eV"]
    idx = ref["source_idx"]
    assert idx.shape == (ROWS,) and target.shape == (ROWS,)
    assert int(idx.min()) == DEV_MIN and int(idx.max()) == DEV_MAX - 1
    assert np.array_equal(idx, np.arange(DEV_MIN, DEV_MAX))

    out: dict = {
        "dev": {
            "rows": ROWS,
            "source_idx_min": int(idx.min()),
            "source_idx_max": int(idx.max()),
            "contiguous_exact": True,
            "target_ref": str(REF.relative_to(ROOT)),
            "target_ref_sha256": sha256(REF),
        },
        "arms": {},
    }

    preds: dict[str, dict] = {}
    for arm in ARMS:
        d = OUT / "independent_ppgn" / arm
        ckpt = __import__("torch").load(d / "checkpoint.pt", map_location="cpu", weights_only=False)
        summary = json.loads((d / "summary.json").read_text())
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
        assert np.array_equal(np.load(d / "dev_preds_pass60.npy"), preds[arm][60])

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

    if (LIGHT / "ppgn_matmul/dev_preds_pass60.npy").is_file():
        lp = np.load(LIGHT / "ppgn_matmul/dev_preds_pass60.npy").astype(np.float64)
        a = preds[CAND][60]
        bm = float(np.mean(np.abs(0.5 * (a + lp) - target))) * 1e3
        row = {"path": str(LIGHT / "ppgn_matmul/dev_preds_pass60.npy"),
               "lightweight_mae_meV": float(np.mean(np.abs(lp - target))) * 1e3}
        row["signed_error_pearson_r"] = float(np.corrcoef(a - target, lp - target)[0, 1])
        row["blend50_mae_meV"] = bm
        row["blend_minus_lightweight_meV"] = bm - row["lightweight_mae_meV"]
        row["blend_minus_fullcap_meV"] = bm - float(np.mean(np.abs(a - target))) * 1e3
        out["residuals"]["PPGN_lightweight_100k"] = row

    out["scale_context"] = {
        "lightweight_ppgn_matmul_pass60_meV": 221.40145301818848,
        "lightweight_ppgn_best_meV": 221.35905921459198,
        "fullcap_matmul_pass60_meV": out["arms"][CAND]["pass60"]["recomputed_meV"],
        "fullcap_best_meV": out["arms"][CAND]["best"]["recomputed_meV"],
        "fullcap_gain_vs_lightweight_meV": [
            out["arms"][CAND]["pass60"]["recomputed_meV"] - 221.40145301818848,
            out["arms"][CAND]["best"]["recomputed_meV"] - 221.35905921459198,
        ],
    }
    return out


def dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def retrieval() -> dict:
    files, per_arm = [], {}
    for path in sorted(OUT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(OUT).as_posix()
        entry = {"path": rel, "bytes": path.stat().st_size, "sha256": sha256(path)}
        if "dev_preds_pass" in rel:
            per_arm[rel.split("/")[1]] = per_arm.get(rel.split("/")[1], 0) + 1
        else:
            entry["state"] = "RETAINED"
        files.append(entry)
    return {
        "kernel": f"nothingnessvoid/{RUN}",
        "destination": str(OUT),
        "kernel_id": 148971834,
        "version": 1,
        "latest_version": 1,
        "scheduler_status": "COMPLETE",
        "scope": "latest",
        "scientific_acceptance": False,
        "observed_at": "2026-12-02T13:29:39.988961+09:00",
        "accelerator_sku": "NvidiaTeslaT4",
        "gpu_count": 1,
        "arms_sequential_on_one_device": True,
        "session_seconds": 6199.296443508,
        "per_pass_prediction_files_per_arm": per_arm,
        "files": files,
        "file_count": len(files),
        "total_bytes": sum(f["bytes"] for f in files),
    }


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
        "walltime_matched": v["walltime_matched"],
        "bootstrap_method": (
            "Percentile paired row resampling of absolute-error differences, float64, "
            "NumPy default_rng(42) reset per comparison, 2000 resamples, meV"
        ),
        "logged_vs_recomputed": (
            "Every one of the 120 published per-pass prediction arrays is finite, has 50000 rows "
            "and reproduces its logged dev MAE to at most 6.2e-5 meV. Arrays were computed in FP32 "
            "on the T4; the recomputation here is float64 on CPU, so the residual is rounding only."
        ),
        "device_count_evidence": (
            "Kaggle accelerator SKU NvidiaTeslaT4 (single-GPU SKU; the two-GPU SKU is "
            "NvidiaTeslaT4x2), summaries report device 'Tesla T4', peak allocation 981 MiB on one "
            "device, and the two arms ran sequentially in one session (total 6199.3 s = "
            "3358.5 s + 2798.9 s plus 29.4 s startup)."
        ),
    }


def residuals(v: dict) -> dict:
    return {
        "posthoc": True,
        "cohort": {
            "rows": ROWS,
            "source_idx_min": DEV_MIN,
            "source_idx_max": DEV_MAX - 1,
            "target_ref": v["dev"]["target_ref"],
            "target_ref_sha256": v["dev"]["target_ref_sha256"],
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
            "The canonical 100K GPTrans-T V4 decision records 156.627 meV, on development rows "
            "100000..149999. The aligned-cohort value on rows 500000..549999 is 156.089581 meV and "
            "that is the only number used for the direct comparisons above. Neither is in the "
            "125-130 meV range. The protocol's '134-140 meV 100K strong-backbone tier' has no "
            "verifiable local record: the nearest bounded references are the 141.374 meV frozen "
            "K1-v4 distillation reference (other cohort) and the 150.981 meV 100K GPT-T "
            "pair_update_norm checkpoint on this cohort. Unverified context only."
        ),
        "scale_context": v["scale_context"],
    }


NEXT_ACTIONS = [
    "Do not re-run PPGN at 100K; the mechanism effect is already measured twice with the same "
    "sign and an amplified magnitude.",
    "Any 500K or wider PPGN allocation now requires explicit user authority and a stated "
    "cross-family gate, because the 26.508 meV aligned GPT-T deficit and the degraded 50/50 "
    "blend are not resolved by capacity at 100K.",
]
REOPEN = [
    "An aligned 100K pure-2D baseline that the full-capacity PPGN matches or beats on this exact "
    "50000-row cohort.",
    "New user authority for a 500K PPGN run despite the unresolved 100K deficit.",
]


def acceptance(v: dict) -> dict:
    roles = []
    for kind in ("prediction_input", "labels_read", "metric_computed", "selection_used"):
        roles.append({
            "schema": "molgap-role-event-v1",
            "role_event_id": f"role-{RUN}-development-{kind}",
            "trajectory_id": TRAJ,
            "action_id": "A001",
            "run_id": RUN,
            "role_name": "development",
            "dataset_identity": "pcqm4mv2-ogb-fixed-500k-scnet-v1",
            "access_kind": kind,
            "row_manifest_hash": "1e76052787e7de525c993ca40675c067e790079ea3df5cfc2312e77988998838",
            "selection_used": kind == "selection_used",
            "evidence_ref": "experiments/pcqm_ppgn_fullcap_100k_20261202/closure_v1/acceptance.json",
        })
    return {
        "comparison_class": "SAME_JOB_PAIRED",
        "evidence_id": f"pcqm-ppgn-fullcap-100k-20261202-s42-v1-closure",
        "run_id": RUN,
        "trajectory_id": TRAJ,
        "costs": [{
            "schema": "molgap-cost-event-v1",
            "cost_event_id": f"cost-{RUN}-0",
            "trajectory_id": TRAJ,
            "action_id": "A001",
            "run_id": RUN,
            "attempt_id": "v1",
            "platform": "kaggle1",
            "hardware": "Tesla T4 (1 device)",
            "category": "training",
            "evidence_ref": "experiments/pcqm_ppgn_fullcap_100k_20261202/evidence/retrieval.json",
            "measurement": {
                "device_hours": {
                    "value": round((v["arms"][CAND]["walltime_s"]
                                    + v["arms"][CTRL]["walltime_s"]) / 3600, 12),
                    "status": "measured",
                },
                "wall_hours": {"value": 1.7220267898639, "status": "measured"},
                "cpu_hours": {"value": None, "status": "measurement_missing"},
                "queue_hours": {"value": None, "status": "measurement_missing"},
            },
        }],
        "outcome": {
            "artifact_status": "local_hash_verified",
            "budget_decision": "stop_100k_ppgn_scale_up",
            "comparison_status": "same_job_pass60_bootstrap_and_walltime_matched_with_ci",
            "execution_status": "complete",
            "full_handoff_status": "not_applicable",
            "scientific_status": "POSITIVE_UNDER_CONTRACT_BELOW_CROSS_FAMILY_GATE",
            "transfer_status": "not_assessed",
        },
        "role_use": {
            "development": "selection_used",
            "official_validation": "untouched",
            "tail_holdout_v1": "untouched",
            "test_challenge": "untouched",
            "test_dev": "untouched",
        },
        "roles": roles,
        "trajectory_decision": {
            "decision_ref": "experiments/pcqm_ppgn_fullcap_100k_20261202/decision.md",
            "outcome": "POSITIVE_UNDER_CONTRACT",
            "facts": {
                "format": "molgap-closure-facts-v1",
                "effect_meV": v["comparisons"]["pass60"]["delta_meV"],
                "ci_meV": v["comparisons"]["pass60"]["ci95_meV"],
                "walltime_matched_effect_meV": v["walltime_matched"]["delta_meV"],
                "walltime_matched_ci_meV": v["walltime_matched"]["ci95_meV"],
                "walltime_cutoff_s": v["walltime_matched"]["cutoff_s"],
                "failure_mode": "cross_family_accuracy_gap_persists_and_blend_degrades",
                "source": None,
                "search_terms": [
                    "independent ppgn",
                    "full-capacity ppgn",
                    "channel-wise matrix multiplication",
                    "separable row column",
                    "100k",
                ],
            },
            "next_allowed_actions": NEXT_ACTIONS,
            "reopen_conditions": REOPEN,
        },
        "notes": (
            "Hand-authored acceptance from the recomputed evidence in evidence/paired.json and "
            "evidence/residuals.json. The shared V5 terminal closure and RML derived-index "
            "regeneration were intentionally not executed under this mission's "
            "'do not hand-edit research_memory/derived/' constraint, so this record is not yet "
            "reflected in research_memory/derived/."
        ),
    }


def write(v: dict) -> None:
    dump(EXP / "evidence/retrieval.json", retrieval())
    dump(EXP / "evidence/paired.json", paired(v))
    dump(EXP / "evidence/residuals.json", residuals(v))
    record = acceptance(v)
    dump(EXP / "closure_v1/acceptance.json", record)
    dump(EXP / f"costs/cost-{RUN}-0.json", record["costs"][0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Write evidence/closure/cost artifacts")
    parser.add_argument("--json-out", type=Path, help="Optional path for the full measurement JSON")
    args = parser.parse_args()
    measured = measure()
    if args.json_out:
        dump(args.json_out, measured)
    if args.write:
        write(measured)
    if not args.json_out and not args.write:
        print(json.dumps(measured, indent=2))
