"""CPU bit-identity check: cached statics vs the original functions, front loss and gradients, dropout on, same seed."""
import importlib
import sys

import numpy as np
import torch

import fast_cache
sys.path.insert(0, str(fast_cache.CEILING))
import light_data

cohort = light_data.train_shard0(rows=2000)
order = np.argsort(cohort.sizes(), kind="stable")
batches = [cohort.make_batch(order[o:o + 32]) for o in (0, 600, 1200, 1900 - 32)]  # small ... large molecules
import arms as arms_orig  # noqa: E402
import sidecar as sc  # noqa: E402

torch.manual_seed(0)
model_a = arms_orig.DistanceNet(sys.argv[1] if len(sys.argv) > 1 else "base")
orig_loss, orig_to_device = arms_orig.loss_fn, sc.to_device
info = fast_cache.install(cache_c1_batches=False)
arms_new = importlib.reload(arms_orig)
model_b = arms_new.DistanceNet(model_a.arch)
model_b.load_state_dict(model_a.state_dict())
assert model_b.core.backbone._dense_inputs.__func__ is fast_cache.cached_dense_inputs
worst = 0.0
for k, cpu in enumerate(batches):
    for repeat in range(2):  # second repeat hits every cache
        runs = []
        for model, loss_fn, mover in ((model_a, orig_loss, orig_to_device), (model_b, arms_new.loss_fn, sc.to_device)):
            model.train()
            model.zero_grad(set_to_none=True)
            torch.manual_seed(100 + k)
            loss, _ = loss_fn(model, mover(cpu, "cpu"))
            loss.backward()
            runs.append((loss.detach().clone(), [p.grad.clone() for p in model.parameters() if p.grad is not None]))
        (la, ga), (lb, gb) = runs
        same = torch.equal(la, lb) and all(torch.equal(x, y) for x, y in zip(ga, gb))
        worst = max(worst, max(float((x - y).abs().max()) for x, y in zip(ga, gb)))
        print(f"batch {k} L={cpu.execution_layout['max_nodes']} repeat {repeat}: bitwise_equal={same} loss={float(la):.6f}")
        assert same
print("OK all bitwise equal; cache stats", info["stats"], "max grad diff", worst)
