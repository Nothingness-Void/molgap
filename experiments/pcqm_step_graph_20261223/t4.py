"""One lane (one card): step time, one-time cost and parity of old / graph / compile / graph_compile per stage.

Stages m2 (Stage 2 pretraining), c1 (frozen-M1 finetune), half (half-size front). Modes: old = the owners' code;
graph = static_step replayed as a CUDA graph; compile = the existing fast_backbone compiled forward; graph_compile = both;
old_repeat = old again (drift). Sections: timing (same 300 batches of a pass for every mode, second sweep timed; GPU busy
share; dev evaluation time), parity (dropout off, the owners' Engine.run over a few short passes with an LR change,
evaluations and a checkpoint resume; old three times and once with weights perturbed by 1e-7 give the noise range),
dropout (replays of one batch draw new masks), full (one real pass, old against graph_compile).
Accuracy of a training run is not measured. Writes <out>/results.jsonl, one record per line.
"""
import argparse
import copy
import gc
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import static_step as ss  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import engine  # noqa: E402
import exrbf_train  # noqa: E402
import fast_backbone  # noqa: E402
import stage2_train  # noqa: E402
import train as front_train  # noqa: E402  (pcqm_stage1_ceiling_push trainer)
from models import TGTNet  # noqa: E402

rt = ss.rt
# mode -> (static step, CUDA graph, compiled)
MODES = dict(old=(False, False, False), graph=(True, True, False), compile=(False, False, True),
             graph_compile=(True, True, True), old_repeat=(False, False, False))
SCHEDULE = dict(m2=50, c1=20, half=60)  # production passes per stage


class Lane:
    def __init__(self, args):
        self.args, self.started = args, time.monotonic()
        self.out = args.out
        self.out.mkdir(parents=True, exist_ok=True)

    def emit(self, **record):
        record = dict(record, elapsed_s=round(time.monotonic() - self.started, 1))
        print("BENCH " + json.dumps(record), flush=True)
        with (self.out / "results.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")

    def late(self, need=0.0):
        return time.monotonic() - self.started + need > self.args.budget_seconds


def setup_mode(mode):
    static, capture, compiled = MODES[mode]
    fast_backbone.disable()
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()
    if compiled:
        fast_backbone.enable(self_backend())
    if "torch._inductor.config" in sys.modules:
        # Inductor's own dropout takes its seed from the host at call time, which a captured graph would freeze.
        sys.modules["torch._inductor.config"].fallback_random = bool(compiled and capture)
    return static, capture, compiled


def self_backend():
    return "aot_eager" if sys.platform == "win32" and not has_triton() else "inductor"


def has_triton():
    import importlib.util
    return importlib.util.find_spec("triton") is not None


def alter(modules, perturb_seed=None, extra=0.0):
    """Parity only: dropout off and reproducibly perturbed weights (zero-initialised layers would hide errors)."""
    for module in modules:
        for child in module.modules():
            if isinstance(child, torch.nn.Dropout):
                child.p = 0.0
            if type(child).__name__ == "DropPath":
                child.probability = 0.0
        generator = torch.Generator(device="cuda").manual_seed(perturb_seed)
        noise = torch.Generator(device="cuda").manual_seed(777)
        with torch.no_grad():
            for p in module.parameters():
                p.add_(torch.randn(p.shape, generator=generator, device=p.device) * 0.002)
                if extra:
                    p.mul_(1.0 + extra * torch.randn(p.shape, generator=noise, device=p.device))


def build(stage, data, out, *, passes=None, parity=None):
    """The owners' trainer. parity: None, or the relative weight perturbation of the noise-probe run."""
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    if passes is None:
        shutil.rmtree(out, ignore_errors=True)
    dev_batches, truth = data["dev"], data["truth"]
    if stage == "m2":
        cfg = dict(engine.load_config("stage2"), noise_sigma=stage2_train.ARMS["M2_sigma015"])
    elif stage == "c1":
        cfg = exrbf_train.train_config()
    else:
        cfg = dict(engine.load_config("stage1"), arm="half")
    if passes is not None:
        cfg["passes"] = passes
        if cfg.get("warmup") and cfg["warmup"] >= passes:
            cfg["warmup"] = max(passes // 2, 1)
    if stage == "m2":
        task = stage2_train.Stage2Task(cfg, data["norm"], dev_batches, arm="M2_sigma015")
        if parity is not None:
            alter([task.model], 1, parity)
        return engine.Engine(task, cfg, out)
    if stage == "c1":
        m1, m3 = TGTNet("m1").cuda(), TGTNet("m2").cuda()
        if parity is not None:
            alter([m1], 2, parity)
            alter([m3], 1, parity)
        task = exrbf_train.ExpectedTask(cfg, data["norm"], dev_batches, m1, m3, exrbf_train.ARMS[0], {}, truth)
        return exrbf_train.ExpectedEngine(task, cfg, out)
    task = front_train.Task("half", dev_batches, None)
    if parity is not None:
        alter([task.model], 1, parity)
    runner = engine.Engine(task, cfg, out)
    task.engine = runner
    return runner


def busy_ms(function, steps):
    """GPU busy time per step (union of kernel and copy intervals) under the profiler."""
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as trace:
        for index in range(steps):
            function(index)
        torch.cuda.synchronize()
    spans = sorted((e.time_range.start, e.time_range.end) for e in trace.events()
                   if e.device_type == torch.autograd.DeviceType.CUDA)
    total, end = 0.0, float("-inf")
    for start, stop in spans:
        total += max(0.0, stop - max(start, end))
        end = max(end, stop)
    return total / 1000 / steps


def evaluation_seconds(runner, stage):
    """The pass-end evaluation as run() does it (EMA weights); called twice, the first includes any warm-up."""
    seconds = []
    for _ in range(2):
        if stage == "half":
            runner.completed = runner.cfg["passes"] - 1  # the front logs dev metrics on the last pass
        torch.cuda.synchronize()
        began = time.perf_counter()
        with runner.view.use(runner.model, runner.ema, "ema"), torch.no_grad():
            runner.task.evaluate()
        torch.cuda.synchronize()
        seconds.append(time.perf_counter() - began)
    runner.completed = 0
    return seconds


def timing(lane, stage, mode, data):
    static, capture, compiled = setup_mode(mode)
    cohort, rows_list, packs = data["train"], data["rows"], data["packs"]
    chosen = data["chosen"]
    runner = build(stage, data, lane.out / "scratch")
    runner.model.train()
    runner.seed_pass(0)
    stepper = ss.StaticStep(runner, stage, packs, capture=capture, compiled=compiled) if static else None
    prebuild = stage != "c1"  # the M2 and front trainers prebuild batches; the C1 trainer collates inside the loop
    prebuilt = {n: cohort.make_batch(rows_list[n]) for n in chosen
                if (prebuild or static) and not (static and n in packs.static)}
    build_seconds = 0.0

    def one(n, index, global_step):
        nonlocal build_seconds
        if static and n in packs.static:
            batch = n
        elif n in prebuilt:
            batch = prebuilt[n]
        else:
            began = time.perf_counter()
            batch = cohort.make_batch(rows_list[n])
            build_seconds += time.perf_counter() - began
        loss, _, _ = runner.step(engine.to_device(batch), rows_list[n], 0, index, global_step)
        return loss

    def sweep(number):
        order = np.random.default_rng(42 + number).permutation(len(chosen))
        return [one(chosen[at], index, number * len(chosen) + index) for index, at in enumerate(order)]

    torch.cuda.reset_peak_memory_stats()
    compiled_before = fast_backbone.compile_count()
    torch.cuda.synchronize()
    began = time.perf_counter()
    sweep(0)
    torch.cuda.synchronize()
    first = time.perf_counter() - began
    warm_graphs = fast_backbone.compile_count() - compiled_before
    captured = stepper.stats["capture_seconds"] if stepper else 0.0
    if stepper:
        stepper.stats.update(replays=0, owner_steps=0, static_eager=0)
    build_seconds = 0.0
    began = time.perf_counter()
    for number in range(1, lane.args.sweeps + 1):
        losses = sweep(number)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - began
    steps = lane.args.sweeps * len(chosen)
    record = dict(section="timing", stage=stage, mode=mode, ms_per_step=1000 * seconds / steps, steps=steps,
                  batch_build_ms_per_step=1000 * build_seconds / steps, first_sweep_ms_per_step=1000 * first / len(chosen),
                  capture_seconds=captured, first_sweep_seconds=first, compiled_graphs_warmup=warm_graphs,
                  compiled_graphs_after_warmup=fast_backbone.compile_count() - compiled_before - warm_graphs,
                  peak_allocated_gb=torch.cuda.max_memory_allocated() / 1e9,
                  peak_reserved_gb=torch.cuda.max_memory_reserved() / 1e9,
                  mean_loss_last_sweep=float(torch.stack(losses).mean()),
                  finite=bool(torch.isfinite(torch.stack(losses)).all()))
    if stepper:
        record.update(stepper.stats)
    if mode in ("old", "graph_compile"):
        try:
            busy = busy_ms(lambda i: one(chosen[i * 37 % len(chosen)], i + 1, i + 1), 8)
            record["gpu_busy_ms_per_step"] = busy or None  # None: the profiler saw no device events
            record["gpu_busy_over_wall"] = busy / record["ms_per_step"] if busy else None
        except Exception as error:
            record["profile_error"] = str(error)[:300]
    if mode in ("old", "compile", "graph_compile"):
        record["eval_first_seconds"], record["eval_seconds"] = evaluation_seconds(runner, stage)
    old = data["timing"].get("old")
    if old:
        record["speedup_vs_old"] = old["ms_per_step"] / record["ms_per_step"]
    data["timing"][mode] = record
    lane.emit(**record)


class Subset:
    """A few batches of the packs, renumbered, so a short run captures only their buckets."""

    def __init__(self, packs, picks):
        self.static = {k: packs.static[n] for k, n in enumerate(picks) if n in packs.static}
        self.packs = {k: packs.packs[n] for k, n in enumerate(picks) if n in packs.static}
        self.caps = {key: packs.caps[key] for key in self.static.values()}
        self.constants = packs.constants


def flat(tensors):
    return torch.cat([t.detach().float().flatten().cpu() for t in tensors])


def parity_run(lane, stage, mode, data, picks, subset, perturbation):
    static, capture, compiled = setup_mode(mode)
    cohort, rows_list = data["train"], data["rows"]
    out = lane.out / "scratch_parity"
    shutil.rmtree(out, ignore_errors=True)
    batches = [((k if static and k in subset.static else cohort.make_batch(rows_list[n])), rows_list[n])
               for k, n in enumerate(picks)]
    stats = []
    for passes in (2, 4):  # second runner resumes the first one's checkpoint
        runner = build(stage, data["small"], out, passes=4, parity=perturbation)
        stepper = ss.StaticStep(runner, stage, subset, capture=capture, compiled=compiled) if static else None
        if runner.completed != (0 if passes == 2 else 2):
            raise RuntimeError(f"resume state: {runner.completed} passes before running to {passes}")
        runner.run(batches, passes=passes)
        if stepper:
            stats.append(dict(stepper.stats))
    result = dict(weights=flat(runner.params), ema=flat(runner.ema.state.values()), logs=runner.logs, stats=stats)
    shutil.rmtree(out, ignore_errors=True)
    return result


def differences(run, reference):
    def pair(a, b):
        delta = (a - b).abs()
        return dict(max=float(delta.max()), rel_rms=float(delta.square().mean().sqrt() / b.square().mean().sqrt()))

    logs = list(zip(run["logs"], reference["logs"]))
    numbers = {}
    for a, b in logs:
        for key, value in b.items():
            if key.startswith(("train_gap", "train_denoise", "train_ce", "dev_")) and isinstance(value, (int, float)) \
                    and not isinstance(value, bool):
                numbers[key] = max(numbers.get(key, 0.0), abs(a[key] - value))
    lrs = [record["lr"] for record in run["logs"]]
    return dict(weights=pair(run["weights"], reference["weights"]), ema=pair(run["ema"], reference["ema"]),
                max_abs_log_diff=numbers, passes=len(logs), lr_by_pass=lrs)


def parity(lane, stage, data):
    total = len(data["rows"])
    picks = [int(n) for n in np.unique(np.linspace(0, total - 1, lane.args.parity_batches).round().astype(int))]
    subset = Subset(data["packs"], picks)
    reference = None
    plan = (("old", 0.0), ("old", 0.0), ("old", 0.0), ("old", 1e-7), ("graph", 0.0), ("compile", 0.0),
            ("graph_compile", 0.0))
    for number, (mode, perturbation) in enumerate(step for step in plan if step[0] in lane.args.modes.split(",")):
        label = f"{mode}_perturbed_1e-7" if perturbation else mode
        if lane.late(60):
            lane.emit(section="parity", stage=stage, mode=label, skipped="budget")
            continue
        try:
            run = parity_run(lane, stage, mode, data, picks, subset, perturbation)
        except Exception as error:
            traceback.print_exc()
            lane.emit(section="parity", stage=stage, mode=label, error=f"{type(error).__name__}: {error}"[:600])
            continue
        if reference is None:
            reference = run
            continue
        lane.emit(section="parity", stage=stage, mode=label, repeat=number, stats=run["stats"],
                  batches=len(picks), **differences(run, reference))


def dropout(lane, stage, data):
    """Dropout on, lr 0: two replays of one batch must differ; after reseeding, graph and owner step must agree."""
    for mode in (m for m in ("graph", "graph_compile") if m in lane.args.modes.split(",")):
        setup_mode(mode)
        cohort, rows_list, packs = data["train"], data["rows"], data["packs"]
        n = max(packs.static, key=lambda k: k if k < len(rows_list) // 2 else -1)
        subset = Subset(packs, [n])
        runner = build(stage, data, lane.out / "scratch")
        runner.model.train()
        for group in runner.optimizer.param_groups:
            group["lr"] = 0.0
        stepper = ss.StaticStep(runner, stage, subset, capture=True, compiled=MODES[mode][2])
        runner.seed_pass(0)
        run = lambda batch: float(runner.step(batch, rows_list[n], 0, 0, 1)[0])  # noqa: E731
        first, second = run(0), run(0)
        torch.cuda.manual_seed(123)
        seeded = run(0)
        torch.cuda.manual_seed(123)
        seeded_again = run(0)
        record = dict(section="dropout", stage=stage, mode=mode, replay_1=first, replay_2=second,
                      replays_differ=abs(first - second) > 1e-6, reseeded_graph=seeded,
                      reseeded_graph_again=seeded_again)
        torch.cuda.manual_seed(123)
        record["reseeded_static_eager"] = float(stepper._body(stepper.buckets[subset.static[0]])[0])
        torch.cuda.manual_seed(123)
        record["reseeded_owner_eager"] = float(stepper.original_step(
            engine.to_device(cohort.make_batch(rows_list[n])), rows_list[n], 0, 0, 1)[0])
        lane.emit(**record)


def full_pass(lane, stage, data):
    """One production pass through Engine.run (training, evaluation, checkpoint)."""
    cohort, rows_list, packs = data["train"], data["rows"], data["packs"]
    for mode in ("old", "graph_compile"):
        estimate = data["timing"].get(mode, {}).get("ms_per_step", 250) * len(rows_list) / 1000 + 150
        if lane.late(estimate):
            lane.emit(section="full", stage=stage, mode=mode, skipped="budget")
            continue
        try:
            static, capture, compiled = setup_mode(mode)
            out = lane.out / "scratch_full"
            shutil.rmtree(out, ignore_errors=True)
            batches = [((n if static and n in packs.static else cohort.make_batch(rows)), rows)
                       for n, rows in enumerate(rows_list)]
            runner = build(stage, data, out)
            stepper = ss.StaticStep(runner, stage, packs, capture=capture, compiled=compiled) if static else None
            runner.run(batches, passes=1)
            log = runner.logs[-1]
            record = dict(section="full", stage=stage, mode=mode, steps=len(rows_list),
                          **{k: log[k] for k in ("train_seconds", "eval_seconds", "pass_seconds")},
                          **{k: v for k, v in log.items() if k.startswith(("train_gap", "train_denoise", "dev_clean"))})
            if stepper:  # the first pass also captured; report training without it
                record.update(stepper.stats, train_seconds_without_capture=log["train_seconds"]
                              - stepper.stats["capture_seconds"])
            lane.emit(**record)
            del batches, runner, stepper
            shutil.rmtree(out, ignore_errors=True)
        except Exception as error:
            traceback.print_exc()
            lane.emit(section="full", stage=stage, mode=mode, error=f"{type(error).__name__}: {error}"[:600])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    rt.add_inputs(parser)
    parser.add_argument("--stages", default="m2", help="comma list of m2,c1,half")
    parser.add_argument("--sections", default="timing,parity,dropout,full")
    parser.add_argument("--modes", default="old,graph,compile,graph_compile,old_repeat")
    parser.add_argument("--batches", type=int, default=300, help="timed batches, spread over one pass")
    parser.add_argument("--sweeps", type=int, default=1)
    parser.add_argument("--parity-batches", type=int, default=12)
    parser.add_argument("--full-stages", default="m2")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--rows-prefix", action="store_true", help="local smoke on 1,000 rows; not for numbers")
    parser.add_argument("--budget-seconds", type=float, default=2900)
    parser.add_argument("--delay-seconds", type=float, default=0, help="wait after loading, so the other lane times alone")
    parser.add_argument("--wall-seconds", type=float, default=0, help="accepted from the pair runner; unused")
    parser.add_argument("--ready-file", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    lane = Lane(args)
    stages, modes, sections = args.stages.split(","), args.modes.split(","), args.sections.split(",")
    fast_backbone.supply_registered_seed()
    rt.configure_precision("fp32")
    lane.emit(section="platform", **rt.hardware(), stages=stages, batch_size=args.batch_size,
              rows_prefix=args.rows_prefix)

    began = time.perf_counter()
    shards = rt.load_shards(args)
    cohort = (rt.VerificationPrefix(args.fixed, shards, "train") if args.rows_prefix
              else ss.Cohort(args.fixed, shards, "train"))
    dev = (rt.VerificationPrefix(args.fixed, shards, "development") if args.rows_prefix
           else ss.Cohort(args.fixed, shards, "development"))
    norm = rt.normalization(cohort)
    dev_small = copy.copy(dev)
    dev_small.num_rows = min(dev.num_rows, 4 * args.batch_size)
    dev_batches = dev.batches(args.batch_size)
    small_batches = dev_small.batches(args.batch_size)
    load_seconds = time.perf_counter() - began
    if args.ready_file:
        args.ready_file.write_text("ready", encoding="utf-8")

    rows_list = rt.Batches(cohort, args.batch_size, 42).rows
    began = time.perf_counter()
    for rows in rows_list:  # what the M2 and front trainers already spend collating at startup
        fast_backbone._ORIGINAL["make_batch"](cohort, rows)
    collate_seconds = time.perf_counter() - began
    torch.cuda.reset_peak_memory_stats()
    packs = ss.Packs(cohort, rows_list, args.batch_size)
    lane.emit(section="setup", load_seconds=load_seconds, collate_all_batches_seconds=collate_seconds,
              pack_seconds=packs.seconds, pack_collate_seconds=packs.collate_seconds, pack_gb=packs.bytes / 1e9,
              batches=len(rows_list), static_batches=len(packs.static), buckets=len(packs.caps))
    time.sleep(args.delay_seconds)
    wanted = min(args.batches, len(rows_list))
    chosen = [int(n) for n in np.unique(np.linspace(0, len(rows_list) - 1, wanted).round().astype(int))]
    base = dict(train=cohort, rows=rows_list, packs=packs, chosen=chosen, norm=norm)
    data = dict(base, dev=dev_batches, truth=dev.labels[:dev.num_rows])
    data["small"] = dict(base, dev=small_batches, truth=dev.labels[:dev_small.num_rows])

    results = {stage: {} for stage in stages}  # timing records per stage
    for section in ("timing", "dropout", "parity", "full"):  # every stage is timed before any parity run
        for stage in stages:
            if section not in sections or (section == "full" and stage not in args.full_stages.split(",")):
                continue
            data["timing"] = results[stage]
            for mode in (modes if section == "timing" else [None]):
                if lane.late(30):
                    lane.emit(section=section, stage=stage, mode=mode, skipped="budget")
                    continue
                try:
                    if section == "timing":
                        timing(lane, stage, mode, data)
                    else:
                        dict(parity=parity, dropout=dropout, full=full_pass)[section](lane, stage, data)
                except Exception as error:  # one mode that cannot run must not lose the others
                    traceback.print_exc()
                    lane.emit(section=section, stage=stage, mode=mode, error=f"{type(error).__name__}: {error}"[:600])
                torch.cuda.empty_cache()
    shutil.rmtree(lane.out / "scratch", ignore_errors=True)
    lane.emit(section="done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
