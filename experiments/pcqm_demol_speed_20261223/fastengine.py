"""engine.Engine with only the training step replaced by the captured one.

Batch order, per-pass seeds, LR schedule, EMA warm-up, evaluation, checkpoints and resume stay the reference code.
"""
import fastdemol  # noqa: F401  (puts the reference experiment on sys.path)

import engine as engine_module  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from fastdemol import GraphStep, shape_of  # noqa: E402

_to_device = engine_module.to_device
# Fast batches are plain indices into the step's row lists; reference PyG batches still go through to_device.
engine_module.to_device = lambda batch, device="cuda": batch if isinstance(batch, int) else _to_device(batch, device)


def batch_rows(cohort, size, seed, sorted_by_size=True):
    """The batch list of sidecar.Cohort.batches (size-sorted) or a plain shuffled pass."""
    order = np.random.default_rng(seed).permutation(cohort.num_rows)
    if sorted_by_size:
        order = order[np.argsort(cohort.sizes()[order], kind="stable")]
    return [order[i:i + size] for i in range(0, len(order), size)]


def make_plan(store, lists, sorted_by_size=True):
    """One bucket per (batch size, dense width); caps cover every batch of the bucket, so nothing can overflow."""
    totals = [store.totals(rows) for rows in lists]
    keys = [(len(rows), total["L"] if sorted_by_size else 0) for rows, total in zip(lists, totals)]
    plan = {}
    for key in dict.fromkeys(keys):
        members = [i for i, k in enumerate(keys) if k == key]
        widest = max(members, key=lambda i: totals[i]["atom"])
        plan[key] = (shape_of([totals[i] for i in members]), torch.from_numpy(lists[widest]).to(store.device))
    return keys, plan


class FastEngine(engine_module.Engine):
    def __init__(self, task, cfg, out, *, fast_task, store, lists, amp=None, scale=1.0):
        super().__init__(task, cfg, out)
        self.keys, plan = make_plan(store, lists)
        self.rows_gpu = [torch.from_numpy(rows).to(store.device) for rows in lists]
        self.fast = GraphStep(fast_task, store, self.optimizer, self.params, cfg["clip"], amp=amp, scale=scale)
        self.fast.capture(plan)
        self.batch_list = [(i, rows) for i, rows in enumerate(lists)]

    def step(self, batch, rows, epoch, index, global_step):
        generator = getattr(self.task, "generator", None)
        if self.fast.task.noise:  # the same draw stage2_train.Stage2Task.distances makes
            generator.manual_seed(self.cfg["seed"] * 1_000_003 + epoch * 1_000_000 + index)
        result = self.fast(self.keys[batch], self.rows_gpu[batch], generator)
        with torch.no_grad():
            self.ema.decay = min(self.cfg["ema"], (1.0 + global_step) / (10.0 + global_step))
            self.ema.update(self.model)
        metrics = {k: v.clone() for k, v in result.items() if k not in ("loss", "norm")}
        return result["loss"].clone(), result["norm"].clone(), metrics
