"""CPU real-flow check of the padded C1 step: real C1 train batches (250K fold order, B=32 slices), real ExpectedTask / ExpectedEngine."""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # an empty string does not hide the GPU on Windows

import contextlib
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
import psutil
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "pcqm_stage1_speedup_20261212")]
torch.set_num_threads(4)
import fast_cache  # noqa: E402

sys.path.insert(0, str(fast_cache.CEILING))
import light_data  # noqa: E402  (the existing fixture module: LOCAL paths and sidecar)
import arms  # noqa: E402
import c1_cf  # noqa: E402
import models  # noqa: E402
import sidecar  # noqa: E402
import exrbf_train as X  # noqa: E402

ROWS, LIMIT, B = 250_000, 3_250_000, 32
INVALID_ROW = 140_686  # the only train molecule without DFT coordinates in the 500K fold


def watchdog(limit_gb=9.0):
    def watch():
        while True:
            if psutil.Process().memory_info().rss > limit_gb * 1e9:
                print("WATCHDOG rss limit", flush=True)
                os._exit(3)
            threading.Event().wait(0.5)
    threading.Thread(target=watch, daemon=True).start()


@contextlib.contextmanager
def float64_mode():
    """Both paths round to fp32 at .float(); make that the identity for fp64 tensors so 1e-10 is meaningful."""
    original = torch.Tensor.float
    torch.set_default_dtype(torch.float64)
    torch.Tensor.float = lambda self, *a, **k: self if self.dtype == torch.float64 else original(self, *a, **k)
    try:
        yield
    finally:
        torch.Tensor.float = original
        torch.set_default_dtype(torch.float32)


def fixtures():
    paths = light_data.LOCAL
    shards = sidecar.sidecar_shards(paths["sidecar_dir"], paths["train_manifest"], paths["dev_manifest"], paths["dev_dir"])
    cohort = sidecar.Cohort(paths["fixed"], shards, "train", rows=ROWS)
    rows = np.random.default_rng(42).permutation(ROWS)
    order = rows[np.argsort(cohort.sizes()[rows], kind="stable")]  # c1_cf2.fold_batches order, then B=32 slices of it
    chunks = [order[o:o + B] for o in range(0, len(order), B)]
    pick = {"smallest(L,0-pair mol)": chunks[0], "invalid DFT": next(c for c in chunks if INVALID_ROW in c),
            "largest L": chunks[-2], "partial last": chunks[-1]}
    assert len(pick["partial last"]) != B and all(int(r) < LIMIT for c in pick.values() for r in c + cohort.start)
    items = [(cohort.make_batch(r), r) for r in pick.values()]
    assert any(bool((~c.valid_mol).any()) for c, _ in items) and int((items[0][0].ptr[1:] - items[0][0].ptr[:-1]).min()) == 1
    return list(pick), items, (float(cohort.labels.mean(dtype=np.float64)), float(cohort.labels.std(dtype=np.float64)))


def build(cfg, norm):
    """Perturb every weight (zero-init layers would make the padded paths' gradients vacuous), same values for all builds."""
    torch.manual_seed(0)
    m1 = arms.DistanceNet("base").eval().requires_grad_(False)
    object.__setattr__(m1, "backbone", m1.core.backbone)
    m3 = models.TGTNet("m2")
    task = X.ExpectedTask(cfg, norm, [], m1, m3, "C1_exrbf_frozen", {}, None)
    gen = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in [*m1.parameters(), *m3.parameters()]:
            p.add_(0.02 * torch.randn(p.shape, generator=gen))
    return task


def copy_weights(src, dst):
    dst.m1.load_state_dict(src.m1.state_dict())
    dst.model.load_state_dict(src.model.state_dict())
    return dst


def dropout(task, on):
    if on:
        task.m1.__dict__.pop("train", None)
        task.model.train()
    else:
        task.m1.eval(), task.model.eval()
        task.m1.train = lambda mode=True: task.m1  # ExpectedTask.terms calls m1.train()


def grads(task):
    return [p.grad.clone() for p in task.model.parameters() if p.grad is not None]


def grad_diff(ga, gb):
    assert len(ga) == len(gb) and all(torch.isfinite(x).all() for x in gb)
    return max((float((x - y).abs().max()) / max(float(x.abs().max()), 1e-300) if x.abs().max() > 0 else float(y.abs().max()))
               for x, y in zip(ga, gb))


def main():
    torch.set_num_threads(1)  # multi-threaded CPU sums change order between runs, so bitwise checks need one thread
    watchdog()
    names, items, norm = fixtures()
    cfg = dict(X.train_config(), batch_size=B)
    originals = sidecar.to_device
    a = {dt: build(cfg, norm) for dt in (32, 64)}  # references: built before the cache install, original dense inputs
    for task in (a[64].m1, a[64].model):
        task.double()
    fast_cache.install(cache_c1_batches=False)
    import c1_padded as C  # noqa: E402  (after install, as in the CLI)
    X.pair_log_probs = c1_cf.pair_log_probs
    b = {32: copy_weights(a[32], build(cfg, norm)), 64: None}
    b[64] = build(cfg, norm)
    for task in (b[64].m1, b[64].model):
        task.double()
    copy_weights(a[64], b[64])
    for task in (b[32], b[64]):
        assert task.model.backbone._dense_inputs.__func__ is fast_cache.cached_dense_inputs
        assert task.m1.core.backbone._dense_inputs.__func__ is fast_cache.cached_dense_inputs
    tmp = Path(tempfile.mkdtemp())
    eng = {(lab, dt): X.ExpectedEngine(t, cfg, tmp / f"{lab}{dt}") for lab, d in (("a", a), ("b", b)) for dt, t in d.items()}
    nosync = C.C1GraphStep(eng[("b", 32)], items, "eager_nosync")
    padded_steps = {dt: C.C1GraphStep(eng[("b", dt)], items, "padded_eager") for dt in (32, 64)}

    def run(task, kind, k, dev_seed, slack=(0, 0)):
        cpu, rows = items[k]
        task.model.zero_grad(set_to_none=True)
        torch.manual_seed(dev_seed)
        if kind == "orig":
            loss, _ = task.loss(originals(cpu, "cpu"), rows, 0)
        elif kind == "nosync":
            dev = sidecar.to_device(cpu, "cpu")
            nosync.count = nosync.vcount(dev, cpu)
            loss, _ = task.loss(dev, rows, 0)
            nosync.count = None
        else:
            step = padded_steps[64 if task.model.dist_in.mlp[0].weight.dtype == torch.float64 else 32]
            key = step.key(cpu.num_graphs, cpu.execution_layout["max_nodes"])
            e, _, p = C.padded.pair_counts(cpu)
            step.caps[key] = dict(E=e + slack[0], P=p + slack[1])
            dev = sidecar.to_device(cpu, "cpu")
            loss, _ = C.padded_loss(task, C.static_batch(dev, step.arrays(dev, cpu, key)))
        loss.backward()
        return loss.detach().clone(), grads(task)

    report = []
    for dt, tol, mode in ((64, 1e-10, False), (32, 1e-6, False), (32, 1e-6, True)):
        ctx = float64_mode() if dt == 64 else contextlib.nullcontext()
        with ctx:
            for task in (a[dt], b[dt]):
                dropout(task, mode)
            for k, name in enumerate(names):
                lo, go = run(a[dt], "orig", k, 100 + k)
                for kind, slack in (("padded", (0, 0)), ("padded", (7, 11)), ("nosync", None)):
                    if kind == "nosync" and not (dt == 32 and mode):
                        continue
                    lp, gp = run(b[dt], kind, k, 100 + k, slack)
                    rel_loss, gdiff = abs(float(lo - lp)) / abs(float(lo)), grad_diff(go, gp)
                    report.append((dt, "dropout" if mode else "eval", kind, slack, name, rel_loss, gdiff))
                    if kind == "nosync":
                        assert torch.equal(lo, lp) and all(torch.equal(x, y) for x, y in zip(go, gp)), "eager_nosync not bitwise"
                    else:
                        assert rel_loss <= tol and gdiff <= tol, (report[-1], "RNG consumption differs" if mode else "math differs")
            if dt == 64:  # non-vacuous: the dump slot and padded edges really carry gradient
                named = dict(b[64].model.named_parameters())
                assert float(named["dist_in.mlp.0.weight"].grad.abs().max()) > 0
                assert all(float(named[f"backbone.blocks.{k}.message.0.weight"].grad.abs().max()) > 0 for k in range(12))
    assert nosync.stats["counted"] == len(names)  # the cached count really replaced the bincount
    for row in report:
        print("%d %-8s %-7s %-8s %-24s loss_rel=%.2e grad_rel=%.2e" % row)
    # three optimizer steps through the real engines: fp64, dropout off
    with float64_mode():
        for task in (a[64], b[64]):
            dropout(task, False)
        step = C.attach(eng[("b", 64)], items, "padded_eager")
        for n, (cpu, rows) in enumerate(items[:3]):
            eng[("a", 64)].step(originals(cpu, "cpu"), rows, 0, n, n)
            eng[("b", 64)].step(sidecar.to_device(cpu, "cpu"), rows, 0, n, n)
        worst = max(float((p - q).abs().max()) / float(p.abs().max()) for p, q in zip(a[64].model.state_dict().values(), b[64].model.state_dict().values())
                    if p.is_floating_point() and p.abs().max() > 0)
        print("3-step weights worst tensor rel diff (padded_eager vs orig, fp64):", worst)
        assert worst <= 1e-10 and step.stats["padded_eager"] == 3
    # graph mode on CPU must refuse clearly
    one = type("One", (C.C1GraphStep,), {"MIN_BATCHES_PER_KEY": 1})
    eng[("b", 32)].cfg = dict(cfg, batch_size=B)
    graph = one(eng[("b", 32)], items, "graph")
    try:
        graph.step(sidecar.to_device(items[2][0], "cpu"), items[2][1], 0, 0, 0)
    except RuntimeError as error:
        assert str(error) == C.NEEDS_CUDA, error
    else:
        raise AssertionError("graph mode ran on CPU")
    owned, ref = C.pack_bytes(B, items[2][0].execution_layout["max_nodes"], padded_steps[32].caps[(B, items[2][0].execution_layout["max_nodes"])], 9, 3)
    cpu = items[2][0]
    dev = sidecar.to_device(cpu, "cpu")
    key = (B, cpu.execution_layout["max_nodes"])
    cpu.execution_layout.pop("_c1_arrays", None)
    arrays = padded_steps[32].arrays(dev, cpu, key)
    own = ("atoms eg es et edge_attr emask flat_target pg pi pj bins pvalid vcount").split()
    sizes = {n: arrays[n].numel() * arrays[n].element_size() for n in own}
    assert sum(sizes.values()) == owned, ("pack_bytes drifted from build_arrays", sizes, owned)
    print("OK")


def test_c1_padded_cpu():
    main()


if __name__ == "__main__":
    main()
