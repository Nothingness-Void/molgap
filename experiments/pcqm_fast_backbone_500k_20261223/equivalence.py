"""Old versus fast TGTNet forward on the same weights and real batches: gap, pair logits, loss, every gradient.

Stages: m1 (bin CE), m2 (noisy DFT distance input), c1 (frozen M1 -> expected-RBF input -> back), each in eval and
train mode (same dropout seed). Data: the authorized 1,000-row train prefix; weights: the accepted 500K M1 and M2.
FP32 eager on --device; --compile-backend adds a traced/compiled new path, --amp (CUDA) the FP16/TF32 deltas.
Run through platforms/local/local_sched.py only.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.with_name("pcqm_tgt_stage3_exrbf_500k_20261206"))]

import runtime as rt  # noqa: E402  # engine before torch; adds the neural-dist folder and this checkout's src

import numpy as np  # noqa: E402
import torch  # noqa: E402

import exrbf_train  # noqa: E402
import fast_backbone  # noqa: E402
from models import TGTNet, molecule_mean_ce, weight_hash  # noqa: E402
from noise import noisy_distances  # noqa: E402
from sidecar import MODEL_FIELDS, dense_positions, pair_index, true_bins  # noqa: E402

LAMBDA = 0.25


def load(role, path, device):
    model = TGTNet(role)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"], strict=True)
    return model.to(device)


def run(stage, models, batch, norm, train):
    """One forward/backward; returns (tensors to compare, {parameter: gradient or None})."""
    mean, std = norm
    nets = [models["m1"]] if stage == "m1" else [models["m2"]] if stage == "m2" else [models["front"], models["c1"]]
    for net in nets:
        net.train(train)
        net.zero_grad(set_to_none=True)
    torch.manual_seed(1234)
    g, i, j = pair_index(batch)
    _, bins = true_bins(batch, g, i, j)
    mask = batch.execution_layout["mask"]
    target = (batch.y - mean) / std
    out = {}
    if stage == "m1":
        net = nets[0]
        gap, pair = net(batch)
    else:
        if stage == "m2":
            net = nets[0]
            generator = torch.Generator(device=mask.device).manual_seed(7)
            noisy = noisy_distances(dense_positions(batch), mask.float(), 0.15, generator, nu=1.0, normalize=True)
            delta = net.dist_in(noisy * batch.valid_mol[:, None, None], mask)
        else:
            front, net = nets
            indices = pair_index(batch, only_valid=False)
            out["m1_log_probs"] = exrbf_train.pair_log_probs(front, batch, indices)
            delta = net.dist_in(out["m1_log_probs"].exp(), mask, indices)
        gap, pair = net(batch, delta=delta)
    logits = net.logits(pair, g, i, j)
    denoise, _ = molecule_mean_ce(logits, bins, g, batch.num_graphs)
    gap_l1 = (gap - target).abs().mean()
    loss = denoise if stage == "m1" else gap_l1 + LAMBDA * denoise
    loss.backward()
    out.update(gap=gap, pair_logits=logits, loss=loss)
    grads = {name: None if p.grad is None else p.grad.detach().clone() for name, p in net.named_parameters()}
    return {k: v.detach().clone() for k, v in out.items()}, grads


def compare(old, new):
    (old_out, old_grad), (new_out, new_grad) = old, new
    report = {k: dict(max_abs=float((old_out[k] - new_out[k]).abs().max()), scale=float(old_out[k].abs().max()))
              for k in old_out}
    none_old = {n for n, g in old_grad.items() if g is None}
    none_new = {n for n, g in new_grad.items() if g is None}
    shared = [n for n in old_grad if n not in none_old | none_new]
    diff = {n: float((old_grad[n] - new_grad[n]).abs().max()) for n in shared}
    peak = {n: float(old_grad[n].abs().max()) for n in shared}
    worst = max(shared, key=diff.get)
    norm = lambda values: float(torch.sqrt(sum(v.double().square().sum() for v in values)))  # noqa: E731
    report["grad"] = dict(
        parameters=len(shared), max_abs=diff[worst], max_abs_at=worst, its_peak=peak[worst],
        max_abs_over_own_peak=max(diff[n] / max(peak[n], 1e-12) for n in shared),
        relative_global_norm=norm([old_grad[n] - new_grad[n] for n in shared]) / norm([old_grad[n] for n in shared]),
        none_old_only=sorted(none_old - none_new), none_new_only=sorted(none_new - none_old),
        none_both=len(none_old & none_new))
    return report


def worst_of(cases, keys):
    return {k: max(c[k]["max_abs"] for c in cases.values() if k in c) for k in keys}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    rt.add_inputs(parser, "m1", "m2")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--compile-backend", choices=("aot_eager", "inductor"))
    parser.add_argument("--amp", action="store_true", help="CUDA: also report FP16 and TF32 forward deltas")
    parser.add_argument("--out", type=Path, required=True, help="result JSON")
    args = parser.parse_args(argv)
    torch.set_num_threads(min(torch.get_num_threads(), 4))

    fast_backbone.supply_registered_seed()
    fast_backbone.disable()
    cohort = rt.VerificationPrefix(args.fixed, rt.load_shards(args), "train")
    norm = rt.normalization(cohort)
    batches = rt.Batches(cohort, args.batch, 42)
    chosen = [0, len(batches) // 2, len(batches) - 1]  # smallest, median and largest molecules
    device = args.device
    models = dict(m1=load("m1", args.m1, device), m2=load("m2", args.m2, device))
    models["front"] = load("m1", args.m1, device).requires_grad_(False)
    models["c1"] = load("m2", args.m2, device)
    models["c1"].dist_in = exrbf_train.ExpectedRBFDistanceInput.from_pretrained(models["c1"].dist_in)

    fields = (*MODEL_FIELDS, "y", "pos", "valid_mol")
    eager, traced, references, paths_equal, sizes = {}, {}, {}, True, []
    for index in chosen:
        rows = batches.rows[index]
        batch = fast_backbone.make_batch_with_paths(cohort, rows).to(device, *fields)
        layout = batch.execution_layout
        sizes.append(int(layout["mask"].shape[1]))
        paths_equal &= bool((fast_backbone.shortest_paths(layout) == layout["spatial"]).all())
        for stage in ("m1", "m2", "c1"):
            for train in (False, True):
                name = f"{stage}_{'train' if train else 'eval'}_maxn{sizes[-1]}"
                fast_backbone.disable()
                old = run(stage, models, batch, norm, train)
                references[name] = stage, train, batch, old
                fast_backbone.enable()
                eager[name] = compare(old, run(stage, models, batch, norm, train))
                # The launcher's path without precomputed distances (used by replicate()).
                del layout["spatial"]
                eager[name]["fallback_paths_gap"] = dict(
                    max_abs=float((run(stage, models, batch, norm, train)[0]["gap"] - old[0]["gap"]).abs().max()))
                layout["spatial"] = fast_backbone.shortest_paths(layout).to(torch.uint8)
                print(name, json.dumps({k: v["max_abs"] for k, v in eager[name].items()}), flush=True)

    graphs = []  # compiled once and reused across shapes, stages and modes, as in training; two rounds
    if args.compile_backend:
        fast_backbone.enable(compile_backend=args.compile_backend)
        start = fast_backbone.compile_count()
        for _ in range(2):
            for name, (stage, train, batch, old) in references.items():
                traced[name] = compare(old, run(stage, models, batch, norm, train))
            graphs.append(fast_backbone.compile_count() - start)

    # A checkpoint written after a fast-mode optimizer step loads into the original class with equal tensors.
    fast_backbone.enable()
    optimizer = torch.optim.AdamW(models["m2"].parameters(), lr=2e-4)
    run("m2", models, batch, norm, True)
    optimizer.step()
    saved = args.out.with_suffix(".roundtrip.pt")
    saved.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=models["m2"].state_dict()), saved)
    fast_backbone.disable()
    round_trip = weight_hash(load("m2", saved, device)) == weight_hash(models["m2"])
    saved.unlink()

    precision = {}
    if args.amp and device == "cuda":
        models["m2"].eval()
        with torch.enable_grad():  # FP16 is used only when gradients are enabled
            reference = models["m2"](batch)
            for label, fp16, tf32 in (("fp16", True, False), ("tf32", False, True)):
                torch.backends.cuda.matmul.allow_tf32 = tf32
                fast_backbone.enable(fp16=fp16)
                gap, pair = models["m2"](batch)
                precision[label] = dict(gap=float((gap - reference[0]).abs().max()),
                                        pair=float((pair - reference[1]).abs().max()))
                fast_backbone.disable()
            torch.backends.cuda.matmul.allow_tf32 = False

    keys = ("gap", "pair_logits", "loss", "m1_log_probs", "fallback_paths_gap")
    grads = [c["grad"] for c in eager.values()]
    summary = dict(
        device=device, torch=torch.__version__, batch=args.batch, max_nodes=sizes, max_abs=worst_of(eager, keys),
        grad_max_abs=max(g["max_abs"] for g in grads),
        grad_max_abs_over_own_peak=max(g["max_abs_over_own_peak"] for g in grads),
        grad_relative_global_norm=max(g["relative_global_norm"] for g in grads),
        grad_none_mismatch=sorted({n for g in grads for n in g["none_old_only"] + g["none_new_only"]}),
        precomputed_paths_equal=paths_equal, checkpoint_round_trip=round_trip, amp_vs_fp32=precision,
        compiled=None if not traced else dict(  # a compiler may draw dropout differently, so train is listed apart
            backend=args.compile_backend, graphs_after_each_round=graphs,
            grad_none_mismatch=sorted({n for c in traced.values()
                                       for n in c["grad"]["none_old_only"] + c["grad"]["none_new_only"]}),
            **{mode: dict(max_abs=worst_of(cases, keys[:4]),
                          grad_relative_global_norm=max(c["grad"]["relative_global_norm"] for c in cases.values()))
               for mode in ("eval", "train")
               for cases in [{n: c for n, c in traced.items() if f"_{mode}_" in n}]}))
    args.out.write_text(json.dumps(dict(summary=summary, eager=eager, compiled=traced), indent=1), encoding="utf-8")
    print("EQUIVALENCE " + json.dumps(summary), flush=True)
    return 0 if round_trip and paths_equal and not summary["grad_none_mismatch"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
