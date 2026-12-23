"""CPU, float64, dropout off: loss and every gradient of the static step against the owners' code (M2, C1, half front).

  verify_cpu.py [--out result.json]     uses 1,000 train rows of the local fixed 500K data; no GPU
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import static_step as ss  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import arms  # noqa: E402
import engine  # noqa: E402
import exrbf_train  # noqa: E402
import fast_backbone  # noqa: E402
import stage2_train  # noqa: E402
from models import TGTNet  # noqa: E402

rt = ss.rt
_float = torch.Tensor.float


def keep_double(tensor, *args, **kwargs):  # the owners call .float() on predictions; keep the float64 comparison tight
    return tensor if tensor.dtype == torch.float64 else _float(tensor, *args, **kwargs)


def mean_ce_double(logits, bins, graph, size, soft=None):
    """models.molecule_mean_ce with its zero buffer in the logits' dtype (it is hard-coded FP32)."""
    ce = torch.nn.functional.cross_entropy(logits, bins, reduction="none")
    count = torch.bincount(graph, minlength=size)
    per = ce.new_zeros(size).index_add_(0, graph, ce) / count.clamp_min(1)
    return per.sum() / (count > 0).sum().clamp_min(1), ce.mean()


def perturb(module, seed):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.add_(torch.randn(p.shape, generator=generator, dtype=p.dtype) * 0.01)


def no_dropout(module):
    for child in module.modules():
        if isinstance(child, torch.nn.Dropout):
            child.p = 0.0
        if type(child).__name__ == "DropPath":
            child.probability = 0.0


def build(stage, norm):
    torch.manual_seed(42)
    if stage == "m2":
        task = stage2_train.Stage2Task.__new__(stage2_train.Stage2Task)
        task.cfg = dict(engine.load_config("stage2"), noise_sigma=stage2_train.ARMS["M2_sigma015"])
        task.norm, task.sampler, task.generator = norm, None, torch.Generator()
        task.model = TGTNet("m2")
        nets = [task.model]
    elif stage == "c1":
        m1, m3 = TGTNet("m1"), TGTNet("m2")
        perturb(m1, 1)
        task = exrbf_train.ExpectedTask(exrbf_train.train_config(), norm, [], m1, m3, exrbf_train.ARMS[0], {}, None)
        nets = [task.model, task.m1]
    else:
        task = argparse.Namespace(model=arms.DistanceNet("half"))
        nets = [task.model]
    for net in nets:
        net.double().train()
        no_dropout(net)
    perturb(task.model, 2)
    return task


def owner_loss(stage, task, batch, rows, step):
    if stage == "half":
        return arms.loss_fn(task.model, batch)
    return task.loss(batch, rows, step)


def gradients(model):
    return {name: (None if p.grad is None else p.grad.clone()) for name, p in model.named_parameters()}


def compare(stage, task, batch, rows, edge_extra, step=5):
    for p in task.model.parameters():
        p.grad = None
    loss, metrics = owner_loss(stage, task, batch, rows, step)
    loss.backward()
    reference, reference_loss = gradients(task.model), float(loss)

    for p in task.model.parameters():
        p.grad = None
    size, width = batch.execution_layout["mask"].shape
    pairs = ss.pair_constants(size, width, "cpu")
    inputs = ss.make_pack(batch, batch.edge_index.shape[1] + edge_extra, pairs, "cpu")
    inputs.update(pairs)
    if stage == "m2":
        task.generator.manual_seed(task.cfg["seed"] * 1_000_003 + step)
        inputs["noise"] = torch.zeros((size, width, 3)).normal_(generator=task.generator)
    static, static_metrics = ss.LOSSES[stage](task, ss.static_core, inputs)
    static.backward()
    actual = gradients(task.model)

    none_differs = [n for n in reference if (reference[n] is None) != (actual[n] is None)]
    scale = max(float(g.abs().max()) for g in reference.values() if g is not None)
    worst, where = 0.0, None
    for name, g in reference.items():
        if g is None or actual[name] is None:
            continue
        diff = float((actual[name] - g).abs().max()) / max(float(g.abs().max()), 1e-6 * scale)
        if diff > worst:
            worst, where = diff, name
    return dict(stage=stage, batch=size, width=width, edge_extra=edge_extra, loss=reference_loss,
                loss_rel_diff=abs(float(static) - reference_loss) / abs(reference_loss),
                metric_diff=max(abs(float(metrics[k]) - float(static_metrics[k])) for k in metrics),
                grad_max_rel_diff=worst, grad_worst=where, grad_none_mismatch=none_differs,
                grads=sum(g is not None for g in reference.values()),
                grads_none=sum(g is None for g in reference.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    rt.add_inputs(parser)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.Tensor.float = keep_double
    stage2_train.molecule_mean_ce = exrbf_train.molecule_mean_ce = arms.molecule_mean_ce = mean_ce_double
    fast_backbone.supply_registered_seed()
    cohort = rt.VerificationPrefix(args.fixed, rt.load_shards(args), "train")
    sizes = cohort.sizes()
    order = np.argsort(sizes, kind="stable")
    cases = {"mixed": order[::62][:16], "same_size": order[500:516], "tail_small": order[-3:],
             "invalid_molecule": order[600:612]}
    norm = rt.normalization(cohort)
    records = []
    for stage in ("m2", "c1", "half"):
        task = build(stage, norm)
        for name, rows in cases.items():
            batch = cohort.make_batch(rows)
            if name == "invalid_molecule":
                batch.valid_mol = batch.valid_mol.clone()
                batch.valid_mol[3] = False
            for extra in ((0, 11) if name == "mixed" else (7,)):
                record = dict(case=name, **compare(stage, task, batch, rows, extra))
                records.append(record)
                print(json.dumps(record), flush=True)
    worst = dict(loss=max(r["loss_rel_diff"] for r in records), grad=max(r["grad_max_rel_diff"] for r in records),
                 none_mismatch=sorted({n for r in records for n in r["grad_none_mismatch"]}))
    worst["pass"] = worst["loss"] <= 1e-10 and worst["grad"] <= 1e-9 and not worst["none_mismatch"]
    print("VERIFY " + json.dumps(worst), flush=True)
    if args.out:
        args.out.write_text(json.dumps(dict(summary=worst, records=records), indent=1), encoding="utf-8")
    return 0 if worst["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
