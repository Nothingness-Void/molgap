"""Pre-push checks (protocol.md). Reads the train prefix and dev rows only.

  check.py cpu                     no card: step 0 equals the unchanged model, gradients, triangle form, control identity
  check.py smoke --module M --out DIR   card: two short passes (4096 train / 512 dev rows), pause after pass 1, resume,
                                   finalize, one step on the 256 largest train molecules (peak VRAM), then paired
                                   step times of the plain and the changed back on real batches across the size range
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ART = Path("D:/molgap-artifacts")
CKPT = ART / "tgt-neural-dist-500k-20261204"
M1 = CKPT / "retrieved_stage1_v2/tgt_m1_500k/M1_molmean/final_ema.pt"
M2 = CKPT / "retrieved_stage2_v1/tgt_m2_500k/M2_sigma015/final_ema.pt"
CONTROL = ART / "tgt-stage3-exrbf-500k-20261206/kaggle_output/tgt_m3_exrbf_500k/C1_exrbf_frozen"
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import back_c1  # noqa: E402


def cpu_checks():
    ex, modules = back_c1.patch("msgfilter")
    import numpy as np
    import torch
    import torch.nn.functional as F
    from models import TGTNet
    from sidecar import PackedGraphDataset, read_json

    torch.set_num_threads(4)
    args = argparse.Namespace(**{k: Path(v) for k, v in ex.rt.engine.LOCAL.items()})
    shards = ex.rt.load_shards(args)
    batches = {}
    for role in ("train", "development"):
        prefix = ex.rt.VerificationPrefix(args.fixed, shards, role)
        batches[role] = prefix.make_batch(np.arange(64))

    def load(role, path):
        model = TGTNet(role)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"], strict=True)
        return model

    m1 = load("m1", M1).eval().requires_grad_(False)

    def back(arm=None):
        m2 = load("m2", M2)
        sha = ex.weight_hash(m2)
        m2.dist_in = ex.ExpectedRBFDistanceInput.from_pretrained(m2.dist_in)
        if arm:
            modules.attach(m2, arm)
        return m2, sha

    def forward(model, batch, train, seed=7):
        mask = batch.execution_layout["mask"]
        indices = ex.pair_index(batch, only_valid=False)
        with torch.no_grad():
            probs = ex.pair_log_probs(m1, batch, indices).exp()
        model.train(train)
        torch.manual_seed(seed)
        return model(batch, delta=model.dist_in(probs, mask, indices))

    control = json.loads((CONTROL / "gate3_cloud.json").read_text(encoding="utf-8"))
    plain, m2_sha = back()
    assert m2_sha == control["task"]["m2_init_sha256"]
    report = dict(params={}, step0={})
    for arm in back_c1.ARMS:
        wrapped, _ = back(arm)
        extra = wrapped.back_modules
        report["params"][arm] = extra.parameter_count()
        with torch.no_grad():
            for role, batch in batches.items():
                for train in (False, True):
                    a = forward(plain, batch, train)
                    b = forward(wrapped, batch, train)
                    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]), (arm, role, train)
        report["step0"][arm] = "equal"
        # gradients on the real stage-3 loss, then after one AdamW step
        task = ex.ExpectedTask(dict(ex.train_config()), (5.413434769952119, 1.1767274705819928), [],
                               load("m1", M1), load("m2", M2), "C1_exrbf_frozen", {}, None)
        assert task.identity()["back_module"]["arm"] == "msgfilter"  # the patch of this process
        model = task.model
        if arm != "msgfilter":
            model = back(arm)[0]
            task.model = model
        cpu_batch = batches["train"]
        optimizer = torch.optim.AdamW(model.parameters(), lr=2.75e-4, weight_decay=0.05)
        model.train()
        seen = []
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            loss, _metrics = task.loss(cpu_batch, None, 0)
            loss.backward()
            seen.append({name: float(p.grad.abs().max()) if p.grad is not None else None
                         for name, p in model.back_modules.named_parameters()})
            optimizer.step()
        output = "up." if arm == "msgfilter" else "out."
        for name, value in seen[0].items():
            assert value is not None and (value > 0) == (output in name), (arm, 0, name, value)
        assert all(v is not None and v > 0 for v in seen[1].values()), (arm, 1, seen[1])
        report.setdefault("grad", {})[arm] = dict(step0_nonzero=sorted(n for n, v in seen[0].items() if v > 0),
                                                  step1_min_max_abs=min(seen[1].values()))
        # with the output weights set away from zero the module must change the gap (it is really in the path)
        with torch.no_grad():
            check, _ = back(arm)
            for layer in check.back_modules.layers.values():
                torch.nn.init.normal_(layer.up.weight if arm == "msgfilter" else layer.out.weight, std=0.02)
            batch = batches["development"]
            shift = (forward(check, batch, False)[0] - forward(plain, batch, False)[0]).abs()
        report.setdefault("nonzero_output_shift_normalised", {})[arm] = float(shift.mean())
        assert float(shift.min()) > 0

    # the matmul triangle equals the einsum form of the prototype
    torch.manual_seed(1)
    layer = modules.Triangle()
    torch.nn.init.normal_(layer.out.weight, std=1.0)
    mask = batches["train"].execution_layout["mask"][:8]
    pair = torch.randn(8, 32, mask.shape[1] + 1, mask.shape[1] + 1)
    with torch.no_grad():
        real = (mask[:, :, None] & mask[:, None, :])[..., None].float()
        z = layer.norm(pair[:, :, 1:, 1:].permute(0, 2, 3, 1))
        parts = layer.proj(z).chunk(8, -1)
        a, b, c, d = (torch.sigmoid(parts[2 * k]) * parts[2 * k + 1] * real for k in range(4))
        count = mask.sum(1).clamp_min(1).float()[:, None, None, None]
        both = torch.cat((torch.einsum("bikh,bjkh->bijh", a, b) / count, torch.einsum("bkih,bkjh->bijh", c, d) / count), -1)
        reference = pair + F.pad((layer.out(both) * real).permute(0, 3, 1, 2), (1, 0, 1, 0))
        got = layer(pair, mask)
    report["triangle_matmul_vs_einsum_max_abs"] = float((got - reference).abs().max())
    report["triangle_update_max_abs"] = float((reference - pair).abs().max())
    assert report["triangle_matmul_vs_einsum_max_abs"] < 1e-4 * report["triangle_update_max_abs"]

    # control identity: what score.py will require of the run
    labels = []
    for item in (i for i in read_json(args.fixed / "manifest.json")["geometry_shards"] if i["role"] == "train"):
        labels.append(PackedGraphDataset(args.fixed / item["file"], mmap=True).topology_only()._data.y.reshape(-1).float().numpy())
    labels = np.concatenate(labels)
    norm = [float(labels.mean(dtype=np.float64)), float(labels.std(dtype=np.float64))]
    assert len(labels) == 500_000 and norm == control["task"]["norm"], (len(labels), norm)
    data = {name: ex.sha256_file(path) for name, path in (
        ("fixed", args.fixed / "manifest.json"), ("train_dft", args.train_manifest), ("dev_dft", args.dev_manifest))}
    assert data == control["task"]["data"], data
    source = {name: hashlib.sha256(ex.normalized_source_bytes(ex.rt.HERE / name)).hexdigest()
              for name in control["task"]["source"]}
    assert source == control["task"]["source"], source
    parent = b"".join(ex.normalized_source_bytes(ex.rt.PARENT / name) for name in ex.SOURCE_FILES)
    assert hashlib.sha256(parent).hexdigest() == control["source_sha256"]
    config = ex.train_config()
    assert all(config[k] == control[k] for k in config), config
    report["control_identity"] = "norm, data, m2_init, source, source_sha256 and train_config match"
    print("CHECK_CPU " + json.dumps(report, indent=1))


def smoke(arm, out):
    import time

    ex, _ = back_c1.patch(arm)
    import torch

    load, config = ex.Cohort, ex.train_config
    rows, full = dict(train=4096, development=512), {}

    def cut(fixed, shards, role):
        cohort = load(fixed, shards, role)
        full[role] = cohort.num_rows
        if role == "train":
            order = cohort.sizes().argsort(kind="stable")
            full["widest"] = order[-256:].copy()
            full["widest_batch"] = cohort.make_batch(full["widest"])
            picks = [int((k + 0.5) * len(order) / 8) for k in range(8)]
            full["timing"] = [cohort.make_batch(order[p - 128:p + 128]) for p in picks]
        cohort.num_rows = rows[role]
        cohort.labels = cohort.labels[:rows[role]]  # the parent's rows= cut leaves labels whole; evaluation reads them
        return cohort

    ex.Cohort = cut
    ex.train_config = lambda: dict(config(), passes=2)
    command = ["--arm", "C1_exrbf_frozen", "--m1", str(M1), "--m2", str(M2), "--out", str(out)]
    torch.cuda.set_per_process_memory_fraction(min(0.95, 7.0e9 / torch.cuda.get_device_properties(0).total_memory))
    first = ex.main([*command, "--wall-seconds", "1"])
    done = out / "C1_exrbf_frozen"
    assert first == 2 and (done / "PAUSED.json").is_file(), first
    second = ex.main(command)
    assert second == 0 and (done / "dev_predictions.npz").is_file() and not (done / "PAUSED.json").exists(), second
    record = json.loads((done / "gate3_cloud.json").read_text(encoding="utf-8"))
    logs = [json.loads(x) for x in (done / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]
    saved = torch.load(done / "final_ema.pt", map_location="cpu", weights_only=False)["model"]
    keys = [k for k in saved if k.startswith("back_modules.")]
    assert keys and len(logs) == 2
    moved = max(float(saved[k].abs().max()) for k in keys if k.endswith(("up.weight", "out.weight")))
    # one training step on the widest batch of the train set
    m1, m3 = ex.rt.accepted_model("m1", M1), ex.rt.accepted_model("m2", M2)
    task = ex.ExpectedTask(dict(config()), tuple(record["task"]["norm"]), [], m1, m3, "C1_exrbf_frozen", {}, None)
    engine = ex.ExpectedEngine(task, dict(config(), passes=1), out / "widest")
    batch = ex.rt.engine.to_device(full["widest_batch"])
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    loss, norm, _ = engine.step(batch, full["widest"], 0, 0, 0)
    torch.cuda.synchronize()
    print("CHECK_SMOKE " + json.dumps(dict(
        arm=arm, first=first, second=second, module_keys=len(keys), max_abs_output_weight=moved,
        dev_k1_meV=record["mae_k1_single_meV"], widest_atoms=int(batch.execution_layout["mask"].shape[1]),
        widest_loss=float(loss), widest_grad_norm=float(norm), widest_step_s=time.perf_counter() - started,
        widest_peak_vram_gb=torch.cuda.max_memory_allocated() / 1e9)))
    timing(ex, arm, config(), tuple(record["task"]["norm"]), full["timing"], out)


def timing(ex, arm, cfg, norm, cpu_batches, out):
    """Alternating blocks of the same steps: plain back, changed back, and the frozen front alone."""
    import statistics
    import time

    import torch

    batches = [ex.rt.engine.to_device(b) for b in cpu_batches]
    engines = {}
    patched = ex.ExpectedTask.__init__
    for name, init in (("plain", ex.plain_task_init), (arm, patched)):
        ex.ExpectedTask.__init__ = init
        m1, m3 = ex.rt.accepted_model("m1", M1), ex.rt.accepted_model("m2", M2)
        task = ex.ExpectedTask(cfg, norm, [], m1, m3, "C1_exrbf_frozen", {}, None)
        assert hasattr(task.model, "back_modules") == (name != "plain")
        engines[name] = ex.ExpectedEngine(task, dict(cfg, passes=1), out / ("timing_" + name))
    ex.ExpectedTask.__init__ = patched
    front = engines["plain"].task.m1.train()

    def front_only(batch, *_):
        with torch.no_grad():
            ex.pair_log_probs(front, batch, ex.pair_index(batch, only_valid=False))

    steps = {name: (lambda batch, k, e=engine: (e.model.train(), e.step(batch, None, 0, 1, k))) for name, engine in engines.items()}
    steps["front"] = front_only

    def block(name, count):
        for k in range(count):
            steps[name](batches[k % len(batches)], k)

    names = ["plain", arm, "front"]
    for name in names:
        block(name, 16)
    times = {name: [] for name in names}
    for round_ in range(6):
        for name in names if round_ % 2 == 0 else names[::-1]:
            block(name, 4)
            torch.cuda.synchronize()
            start = time.perf_counter()
            block(name, 24)
            torch.cuda.synchronize()
            times[name].append((time.perf_counter() - start) / 24 * 1000)
    full = {n: statistics.median(times[n]) for n in names}
    paired = [a / b for a, b in zip(times[arm], times["plain"])]
    back = [(a - f) / (b - f) for a, b, f in zip(times[arm], times["plain"], times["front"])]
    print("CHECK_TIMING " + json.dumps(dict(
        arm=arm, gpu=torch.cuda.get_device_name(), median_ms=full, rounds_ms=times,
        full_step_ratio=statistics.median(paired), full_step_ratio_range=[min(paired), max(paired)],
        back_only_ratio=statistics.median(back), back_only_ratio_range=[min(back), max(back)])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("cpu", "smoke"))
    parser.add_argument("--module", choices=back_c1.ARMS)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    cpu_checks() if args.what == "cpu" else smoke(args.module, args.out)
