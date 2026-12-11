"""Local check before Kaggle: every arm trains on dev-shard batches (no result is read), step time and peak VRAM
relative to the base arm, plus the largest batch."""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "pcqm_tgt_neural_dist_500k_20261204"), str(HERE.parents[1] / "src")]

import engine  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402

import arms  # noqa: E402
from score import dev_cohort  # noqa: E402
from sidecar import to_device  # noqa: E402


def main():
    torch.cuda.set_per_process_memory_fraction(0.85)
    dev = dev_cohort()
    batches = dev.batches(256)
    pick = [batches[k] for k in np.linspace(0, len(batches) - 1, 30).astype(int)]
    teacher = arms.load_model("base", "D:/molgap-artifacts/tgt-m1-full-hreg-ims-20261205/retrieved/final_ema.pt")
    sizes = dev.sizes()
    out = dict(max_atoms=int(sizes.max()))
    for arch in ("base", "recycle", "tri", "tri_recycle", "l1head", "reg", "distill"):
        torch.manual_seed(42)
        model = arms.DistanceNet(arch).cuda().train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
        torch.cuda.reset_peak_memory_stats()
        times, first, last = [], None, None
        for step, (cpu, _) in enumerate([pick[-1], pick[0], pick[0]] + pick):
            batch = to_device(cpu)
            torch.cuda.synchronize()
            start = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss, _ = arms.loss_fn(model, batch, teacher if arch == "distill" else None)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            torch.cuda.synchronize()
            assert torch.isfinite(loss), arch
            if step >= 3:
                times.append(time.perf_counter() - start)
        out[arch] = dict(params=sum(p.numel() for p in model.parameters()), mean_step_ms=1000 * float(np.mean(times)),
                         peak_gb=torch.cuda.max_memory_allocated() / 1e9)
        out[arch]["vs_base"] = out[arch]["mean_step_ms"] / out["base"]["mean_step_ms"]
        print(arch, json.dumps(out[arch]), flush=True)
        del model, opt
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "smoke.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
