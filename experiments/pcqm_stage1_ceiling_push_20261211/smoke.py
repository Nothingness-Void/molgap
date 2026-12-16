"""Local check before Kaggle: every arm trains on dev-shard batches (no result is read), step time and peak VRAM
relative to the base arm, plus the largest batch."""
import argparse
import gc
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
from score import LOCAL, dev_cohort  # noqa: E402
from sidecar import Cohort, sidecar_shards, to_device  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.25 if args.compact or args.only else 0.85)
    path = HERE / "results" / "smoke.json"
    if args.compact:
        shards = sidecar_shards(LOCAL["sidecar"], LOCAL["sidecar"] + "/manifest.json",
                                LOCAL["dev_dir"] + "/manifest.json", LOCAL["dev_dir"])
        train = Cohort(LOCAL["fixed"], shards, "train", rows=32)
        rows = np.flatnonzero(train.valid[:train.num_rows] & (train.sizes() > 1))[:8]
        assert len(rows) == 8
        sizes = train.sizes()[rows]
        pick = [(train.make_batch(rows), rows)] * 30
        teacher = None
        archs = ("base", "half", "third")
    else:
        dev = dev_cohort()
        batches = dev.batches(256)
        pick = [batches[k] for k in np.linspace(0, len(batches) - 1, 30).astype(int)]
        sizes = dev.sizes()
        archs = tuple(args.only) if args.only else ("base", "recycle", "tri", "tri_recycle", "l1head", "reg", "distill")
        teacher = arms.load_model("base", "D:/molgap-artifacts/tgt-m1-full-hreg-ims-20261205/retrieved/final_ema.pt") if "distill" in archs else None
    out = dict(max_atoms=int(sizes.max()))
    for arch in archs:
        torch.manual_seed(42)
        model = arms.DistanceNet(arch).cuda().train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
        torch.cuda.reset_peak_memory_stats()
        times = []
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
        if args.compact:
            out[arch]["backbone_params"] = sum(p.numel() for p in model.core.backbone.parameters())
        out[arch]["vs_base"] = out[arch]["mean_step_ms"] / out["base"]["mean_step_ms"]
        print(arch, json.dumps(out[arch]), flush=True)
        del model, opt, batch, loss
        gc.collect()
    original = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if args.compact:
        for arch in archs[1:]:
            original[arch] = dict(out[arch], base=out["base"], train_rows=rows.tolist(),
                                  max_atoms=out["max_atoms"], measured_steps=len(pick),
                                  peak_vs_base=out[arch]["peak_gb"] / out["base"]["peak_gb"])
    else:
        original.update(out)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(original, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
