"""CPU check: the padded static-shape front step is bit-identical to the original (loss and every gradient), dropout on."""
import importlib
import sys

import numpy as np
import torch

import fast_cache

sys.path.insert(0, str(fast_cache.CEILING))
import light_data  # noqa: E402

cohort = light_data.train_shard0(rows=2000)
order = np.argsort(cohort.sizes(), kind="stable")
cpus = [cohort.make_batch(order[o:o + 32]) for o in (0, 600, 1200, 1900 - 32)]
import arms as arms_orig  # noqa: E402
import sidecar as sc  # noqa: E402

arch = sys.argv[1] if len(sys.argv) > 1 else "base"
torch.manual_seed(0)
model_a = arms_orig.DistanceNet(arch)
orig_loss, orig_to_device = arms_orig.loss_fn, sc.to_device
fast_cache.install(cache_c1_batches=False)
import padded  # noqa: E402  (patches the BondLocal forwards)
importlib.reload(arms_orig)
model_b = arms_orig.DistanceNet(arch)
model_b.load_state_dict(model_a.state_dict())
for k, cpu in enumerate(cpus):
    e, p_valid, _ = padded.pair_counts(cpu)
    caps = dict(E=e + 7, P=p_valid + 11)
    batch = sc.to_device(cpu, "cpu")
    pack = padded.fill({}, padded.pack_arrays(batch, caps, model_b.core.backbone))
    sb = padded.static_batch(batch, pack)
    for repeat in range(2):
        runs = []
        for which in ("orig", "padded"):
            model = model_a if which == "orig" else model_b
            model.train()
            model.zero_grad(set_to_none=True)
            torch.manual_seed(100 + k)
            if which == "orig":
                loss, metrics = orig_loss(model, orig_to_device(cpu, "cpu"))
            else:
                loss, metrics = padded.front_loss(model, sb)
            loss.backward()
            runs.append((loss.detach().clone(), metrics, [p.grad.clone() for p in model.parameters() if p.grad is not None]))
        (la, ma, ga), (lb, mb, gb) = runs
        same = torch.equal(la, lb) and len(ga) == len(gb) and all(torch.equal(x, y) for x, y in zip(ga, gb))
        diff = max(float((x - y).abs().max()) for x, y in zip(ga, gb))
        print(f"batch {k} L={cpu.execution_layout['max_nodes']} E+7 P+11 repeat {repeat}: bitwise={same} loss {float(la):.7f} "
              f"max|dgrad|={diff:.3g} pairmean {float(ma['ce_pairmean']):.7f} vs {float(mb['ce_pairmean']):.7f}")

# diagnosis on the last batch: which parameters differ and by how much relative to their size
names = [n for n, p in model_a.named_parameters() if p.grad is not None]
print("loss bitwise:", torch.equal(la, lb))
bad = [(n, float((x - y).abs().max()), float(x.abs().max())) for n, x, y in zip(names, ga, gb) if not torch.equal(x, y)]
print(f"{len(bad)} of {len(names)} grads differ; worst relative:", max(d / max(m, 1e-30) for _, d, m in bad) if bad else 0)
for n, d, m in sorted(bad, key=lambda t: -t[1] / max(t[2], 1e-30))[:6]:
    print(f"  {n}: max|d|={d:.3g} max|g|={m:.3g}")
