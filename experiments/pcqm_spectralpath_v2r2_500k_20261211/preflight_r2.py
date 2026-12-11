"""Round 2 preflight (re-uses the audited Step A-v2 helpers with the 8-step bounded refiner): params, FP64/FP32 equivariance, X cohort audit,
pure-2D mutated_pos, strict-FP32 latency, and a post-smoke bound check (max |X|, per-step displacement). Writes preflight_r2_report.json next to this file."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit  # noqa: E402
import data  # noqa: E402
import spectralpath as sp  # noqa: E402
import step_a_v2_verify as v  # noqa: E402
from sidecar import to_device  # noqa: E402

STEPS = 8


def bound_check(ckpt, dev):
    model, _ = v.eval_v2.load_model(ckpt)
    worst_x, worst_step = 0.0, 0.0
    with torch.no_grad():
        for cpu, rows in audit.cohort_batches(dev, audit.cohort_5k_rows()):
            batch = to_device(cpu)
            out = model(batch)
            mask = out["mask"]
            worst_x = max(worst_x, float(out["x"].abs()[mask].max()), float(out["x0"].abs()[mask].max()))
            worst_step = max(worst_step, float((out["x"] - out["x0"]).norm(dim=-1)[mask].max()))
    return dict(max_abs_x=worst_x, max_total_displacement_x0_to_x=worst_step, cap_per_pair_step=model.cfg["refine_cap"], steps=model.cfg["steps"])


def main():
    sp.strict_fp32()
    dev = data.load("development")
    report = dict(steps=STEPS)
    model = sp.SpectralPathGramNet(steps=STEPS)
    enc = sp.parameter_count(model) - sp.parameter_count(model.refiner)
    report["params"] = dict(total=sp.parameter_count(model), encoder=enc, encoder_exact_match=enc == sp.PARAM_TARGET, refiner=sp.parameter_count(model.refiner), limit=v.KILL_PARAMS)
    eq = dict(fp64_cpu=v.equivariance(dev, torch.float64, "cpu", STEPS), fp32_gpu=v.equivariance(dev, torch.float32, "cuda", STEPS))
    report["equivariance"] = eq
    report["x_equivariance_cohort_fp32"] = v.x_equivariance_cohort(dev, STEPS)
    report["pure_2d"] = v.pure_2d(dev, STEPS)
    batches = audit.cohort_batches(dev, np.arange(dev.num_rows))
    report["latency"] = dict(gpu_before=v.bench.gpu_state(), run=v.latency_for(STEPS, dev, batches))
    report["latency"]["gpu_after"] = v.bench.gpu_state()
    ckpt = sys.argv[1] if len(sys.argv) > 1 else None
    if ckpt:
        report["smoke_bound_check"] = bound_check(ckpt, dev)
    lat = report["latency"]["run"]
    report["checks"] = dict(
        params_le_2_2m=report["params"]["total"] <= v.KILL_PARAMS and report["params"]["encoder_exact_match"],
        k_plus_equivariance=bool(eq["fp64_cpu"]["k_plus_layer"]["passed"] and eq["fp32_gpu"]["k_plus_layer"]["passed"]),
        x_non_aut_fp64_exact=bool(eq["fp64_cpu"]["x_layer"]["non_automorphic"]["passed"]),
        param_grad_equivariance=bool(eq["fp64_cpu"]["param_grad_max_rel_diff"] < 1e-6),
        mutated_pos_zero=bool(report["pure_2d"]["passed"]),
        dev_latency_le_0_080=bool(lat["dev_median_ms_per_mol"] <= v.KILL_DEV_MS),
        n50_latency_le_1_00=bool(lat["sweep_N"]["50"]["ms_per_mol"] <= v.KILL_N50_MS),
        finite=bool(lat["nonfinite_forward_batches"] == 0 and lat["n50_backward_grads_finite"]))
    report["all_ok"] = all(report["checks"].values())
    (HERE / "preflight_r2_report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print("PREFLIGHT_R2", json.dumps(dict(checks=report["checks"], all_ok=report["all_ok"], params=report["params"],
                                          dev_ms=lat["dev_median_ms_per_mol"], n50_ms=lat["sweep_N"]["50"]["ms_per_mol"],
                                          x_cohort_non_aut=report["x_equivariance_cohort_fp32"]["non_automorphic"],
                                          bound=report.get("smoke_bound_check")), default=str), flush=True)
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
