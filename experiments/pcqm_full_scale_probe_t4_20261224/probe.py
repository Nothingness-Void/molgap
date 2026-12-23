"""Speed and memory probe of full-scale training (batch 1024, polar H, packed GPU store) on one T4. No accuracy claim.

The full trainer's own pieces are used: Packed325MStore.build_batch on GPU-resident tensors (filled from the 500K
polar-H cohort) and, for M2 and C1, train_325m_tgt.loss_terms / train(); M1 uses Stage1Task.loss. Every (rows, width)
batch shape of the full 3.25M schedule (--shapes, from build_polar_h_full.py) is timed, so a pass is the sum of
measured step times weighted by the number of batches. A ballast tensor occupies the VRAM the full store would add.
Per stage: compile (fast_backbone, Inductor) and graph_compile (static_step CUDA graph with packs built each step),
then one pause and resume. Weights are random: speed and memory do not depend on them.

Writes <out>/results.jsonl (also printed as PROBE lines). --device cpu --smoke is the local code check.
"""
import argparse
import gc
import json
import math
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.with_name(name)) for name in (
    "pcqm_step_graph_20261223", "pcqm_fast_backbone_500k_20261223", "pcqm_tgt_stage3_exrbf_500k_20261206",
    "pcqm_stage1_ceiling_push_20261211", "pcqm_polar_h_replicate_500k_20261216", "pcqm_tgt_325m_s2s3_colab_20261207")]

import runtime as rt  # noqa: E402  # engine before torch; adds the neural-dist folder and this checkout's src

import numpy as np  # noqa: E402
import torch  # noqa: E402

import fast_backbone  # noqa: E402
import polar_chain  # noqa: E402
import static_step as ss  # noqa: E402
import train_325m_tgt as full  # noqa: E402
from packed_store import Packed325MStore  # noqa: E402
from models import TGTNet  # noqa: E402
from sidecar import Cohort  # noqa: E402
from stage1_train import Stage1Task  # noqa: E402

from molgap.gptrans_execution_hotpath import BoundForeachEMA  # noqa: E402
from molgap.training_reproducibility import atomic_torch_save  # noqa: E402

FULL_ROWS, BATCH = 3_250_000, 1024
STAGE_KEY = dict(m2="stage2", c1="stage3_c1")
VARIANTS = 4  # different row sets per shape


def host_peak_gb():
    try:
        line = next(l for l in open("/proc/self/status") if l.startswith("VmHWM"))
        return int(line.split()[1]) / 1e6
    except (OSError, StopIteration):
        import psutil
        return psutil.Process().memory_info().rss / 1e9


class Probe:
    def __init__(self, args):
        self.args, self.started = args, time.monotonic()
        self.device = torch.device(args.device)
        self.cuda = self.device.type == "cuda"
        self.budget = args.budget_seconds
        if args.wall_seconds:
            self.budget = min(self.budget, args.wall_seconds - 90)
        args.out.mkdir(parents=True, exist_ok=True)
        config = json.loads((HERE.with_name("pcqm_tgt_325m_s2s3_colab_20261207") / "train_config.json").read_bytes())
        base = {k: v for k, v in config.items() if not k.startswith("stage")}
        # T4 has no TF32; everything else is the full recipe.
        self.configs = {name: {**base, **config[key], "tf32": False} for name, key in STAGE_KEY.items()}
        ims = json.loads((HERE.with_name("pcqm_tgt_m1_full_hreg_ims_20261205") / "train_config.json").read_bytes())
        self.configs["m1"] = {**base, "tf32": False, "lr": ims["lr"], "passes": 35, "warmup_passes": 2}

    def emit(self, **record):
        record = dict(record, elapsed_s=round(time.monotonic() - self.started, 1))
        print("PROBE " + json.dumps(record), flush=True)
        with (self.args.out / "results.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")

    def left(self):
        return self.budget - (time.monotonic() - self.started)

    def sync(self):
        if self.cuda:
            torch.cuda.synchronize()

    def memory(self):
        if not self.cuda:
            return {}
        return dict(peak_allocated_gb=torch.cuda.max_memory_allocated() / 1e9,
                    peak_reserved_gb=torch.cuda.max_memory_reserved() / 1e9)

    # ------------------------------------------------------------ data
    def load(self):
        args = self.args
        began = time.perf_counter()
        shards = rt.load_shards(args)
        if args.smoke:
            cohort = rt.VerificationPrefix(args.fixed, shards, "train")
        else:
            cohort = Cohort(args.fixed, shards, "train")
        overlay = torch.load(args.polar_h, map_location="cpu", weights_only=False)
        if overlay["format"] != "molgap-polar-h-overlay-v1" or overlay["rows"] < cohort.num_rows:
            raise ValueError("Unexpected polar-H overlay")
        polar_chain.add_polar_h(cohort, overlay)
        shapes = json.loads(args.shapes.read_bytes())
        self.shapes = [(e["rows"], e["width"], e["batches"]) for e in shapes["polar"]]
        self.passes_steps = sum(n for *_, n in self.shapes)
        self.rows = cohort.num_rows

        store = Packed325MStore.__new__(Packed325MStore)  # the trainer's GPU batch builder over the 500K rows
        store.device, store.num_graphs, store.store_sha256 = self.device, cohort.num_rows, "probe-500k-polar"
        store.manifest = {}
        xptr, eptr = torch.from_numpy(cohort.xptr[:cohort.num_rows + 1].copy()), \
            torch.from_numpy(cohort.eptr[:cohort.num_rows + 1].copy())
        nodes, edges = int(xptr[-1]), int(eptr[-1])
        store.node_ptr_cpu, store.edge_ptr_cpu, store.num_nodes, store.num_edges = xptr, eptr, nodes, edges
        store.node_ptr_gpu, store.edge_ptr_gpu = xptr.to(self.device), eptr.to(self.device)
        dev = self.device
        store.all_x = torch.from_numpy(cohort.x[:nodes].astype(np.uint8)).to(dev)
        store.all_edge_index = torch.from_numpy(cohort.edge[:, :edges].astype(np.int16)).to(dev)
        store.all_edge_attr = torch.from_numpy(cohort.bond[:edges].astype(np.uint8)).to(dev)
        store.all_y = torch.from_numpy(cohort.labels[:cohort.num_rows].astype(np.float32)).to(dev)
        store.all_pos = torch.from_numpy(cohort.pos[:nodes].astype(np.float32)).to(dev)
        store.all_valid = torch.from_numpy(cohort.valid[:cohort.num_rows].astype(bool)).to(dev)
        self.store = store

        sizes = np.diff(xptr.numpy())
        self.order = np.argsort(sizes, kind="stable")
        self.sorted_sizes = sizes[self.order]
        stored = sum(t.nbytes for t in (store.all_x, store.all_edge_index, store.all_edge_attr, store.all_y,
                                        store.all_pos, store.all_valid, store.node_ptr_gpu, store.edge_ptr_gpu))
        full_nodes = shapes["heavy_nodes"] + shapes["polar_nodes"]
        full_bytes = full_nodes * 21 + shapes["directed_edges"] * 7 + FULL_ROWS * (4 + 1 + 16)
        self.ballast = None
        if self.cuda:
            self.ballast = torch.zeros(max(0, full_bytes - stored), dtype=torch.uint8, device=dev)
        self.emit(section="setup", load_seconds=time.perf_counter() - began, rows=cohort.num_rows,
                  max_width=int(sizes.max()), probe_store_gb=stored / 1e9, full_store_gb=full_bytes / 1e9,
                  ballast_gb=0 if self.ballast is None else self.ballast.nbytes / 1e9,
                  full_steps_per_pass=self.passes_steps, host_peak_gb=host_peak_gb())

    def rows_for(self, count, width, variant):
        """`count` rows whose widest molecule has `width` atoms (or the widest available one below it)."""
        rng = np.random.default_rng(1000 * width + variant)
        high = int(np.searchsorted(self.sorted_sizes, width, "right"))
        low = int(np.searchsorted(self.sorted_sizes, self.sorted_sizes[high - 1], "left"))
        if high - low >= count:
            picked = rng.choice(self.order[low:high], count, replace=False)
        else:
            picked = np.resize(self.order[max(0, high - count):high], count)
        return np.sort(picked)

    def batch(self, rows, width):
        ids = torch.from_numpy(rows)
        arange = torch.arange(len(rows), device=self.device)
        batch = self.store.build_batch(ids, ids.to(self.device, non_blocking=True), arange)
        layout = batch.execution_layout
        if layout["max_nodes"] != width:  # only when the 500K rows hold no molecule that wide: pad to the full shape
            counts = batch.ptr[1:] - batch.ptr[:-1]
            local = torch.arange(len(batch.x), device=self.device) - batch.ptr[:-1][batch.batch]
            layout["max_nodes"] = width
            layout["mask"] = torch.arange(width, device=self.device)[None, :] < counts[:, None]
            layout["flat_index"] = batch.batch * width + local
        return batch

    # ------------------------------------------------------------ a training state of one stage
    def build(self, stage, *, core_mode):
        cfg = self.configs[stage]
        torch.manual_seed(cfg["seed"])
        m1 = None
        if stage == "m1":
            model = TGTNet("m1").to(self.device)
        else:
            model = TGTNet("m2").to(self.device)
            if stage == "c1":
                m1 = TGTNet("m1").to(self.device).requires_grad_(False)
                model.dist_in = full.ExpectedRBFDistanceInput.from_pretrained(model.dist_in)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                                      fused=self.cuda)
        ema = BoundForeachEMA(model, 0.999)
        ema.decay = cfg["ema_decay"]
        return SimpleNamespace(stage=stage, cfg=cfg, model=model, m1=m1, optimizer=optimizer, ema=ema,
                               params=tuple(p for p in model.parameters() if p.requires_grad),
                               generator=torch.Generator(device=self.device))

    def loss(self, run, batch, global_step):
        if run.stage == "m1":
            return Stage1Task.loss(SimpleNamespace(model=run.model, weighting="molmean"), batch, None, 0)[0]
        gap, denoise = full.loss_terms(run.model, run.m1, batch, STAGE_KEY[run.stage], run.cfg, run.generator,
                                       global_step)
        return gap + run.cfg["lambda_denoise"] * denoise

    def step(self, run, rows, width, global_step, accumulate=1):
        """The step of train_325m_tgt.train (lines of its inner loop); accumulate > 1 splits the same rows."""
        run.optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for part in np.array_split(rows, accumulate):
            loss = self.loss(run, self.batch(part, width), global_step) * (len(part) / len(rows))
            loss.backward()
            total = total + loss.detach()
        norm = torch.nn.utils.clip_grad_norm_(tuple(run.model.parameters()), run.cfg["clip"], foreach=True)
        full.check_step_finite(total, norm, 0, global_step)
        run.optimizer.step()
        run.ema.update(run.model)
        return total

    def compile_on(self, graph):
        fast_backbone.disable()
        backend = "inductor" if self.cuda else None
        fast_backbone.enable(backend)
        if "torch._inductor.config" in sys.modules:
            # Inductor's own dropout takes its seed from the host at call time, which a captured graph would freeze.
            sys.modules["torch._inductor.config"].fallback_random = bool(graph)

    def release(self):
        gc.collect()
        if self.cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    def shape_list(self):
        ordered = sorted(self.shapes, key=lambda s: (-s[1] * s[1] * s[0], -s[1]))
        if self.args.smoke:  # 8 molecules a shape: the full batch of 1024 needs about 11 GB of host RAM on CPU
            return [(8, width, batches) for _, width, batches in ordered[:3]]
        return ordered

    def summarize(self, stage, mode, measured, **extra):
        """Sum over the full schedule; unmeasured shapes take the nearest measured width (and are reported)."""
        if not measured:
            self.emit(section="pass", stage=stage, mode=mode, status="nothing measured", **extra)
            return
        total, borrowed = 0.0, 0
        for count, width, batches in self.shapes:
            if self.args.smoke:
                count = 8
            if (count, width) in measured:
                total += batches * measured[count, width]
            else:
                near = min(measured, key=lambda s: abs(s[1] - width))
                total += batches * measured[near]
                borrowed += batches
        passes = self.configs[stage]["passes"]
        self.emit(section="pass", stage=stage, mode=mode, steps_per_pass=self.passes_steps,
                  seconds_per_pass=total / 1000, mean_ms_per_step=total / self.passes_steps, passes=passes,
                  stage_train_hours=total / 1000 * passes / 3600, measured_shapes=len(measured),
                  borrowed_batches=borrowed, **self.memory(), host_peak_gb=host_peak_gb(), **extra)

    # ------------------------------------------------------------ compiled mode
    def measure_compile(self, stage):
        self.compile_on(graph=False)
        self.release()
        run = self.build(stage, core_mode="compile")
        run.model.train()
        if run.m1 is not None:
            run.m1.train()
        measured, step_number, compile_seconds = {}, 0, None
        warm, timed = (1, 1) if self.args.smoke else (2, self.args.steps)
        for count, width, batches in self.shape_list():
            if self.left() < 60:
                break
            variants = [self.rows_for(count, width, k) for k in range(VARIANTS)]
            for attempt in (1, 2, 4):  # accumulation only where the whole batch does not fit
                failure = None
                try:
                    if self.cuda:
                        torch.cuda.reset_peak_memory_stats()
                    began = time.perf_counter()
                    for k in range(warm):
                        self.step(run, variants[k % VARIANTS], width, step_number, attempt)
                        step_number += 1
                        self.sync()
                        if compile_seconds is None:
                            compile_seconds = time.perf_counter() - began
                    began = time.perf_counter()
                    for k in range(timed):
                        loss = self.step(run, variants[k % VARIANTS], width, step_number, attempt)
                        step_number += 1
                    self.sync()
                    milliseconds = 1000 * (time.perf_counter() - began) / timed
                except torch.OutOfMemoryError as error:
                    failure = str(error)[:300]
                if failure:  # outside the except block, so that the traceback no longer holds the tensors
                    self.emit(section="oom", stage=stage, mode="compile", rows=count, width=width,
                              accumulate=attempt, error=failure)
                    run.optimizer.zero_grad(set_to_none=True)
                    loss = None
                    self.release()
                    continue
                measured[count, width] = milliseconds
                self.emit(section="shape", stage=stage, mode="compile", rows=count, width=width, batches=batches,
                          accumulate=attempt, ms_per_step=milliseconds, loss=float(loss), **self.memory())
                break
        self.summarize(stage, "compile", measured, first_step_seconds=compile_seconds, steps_run=step_number,
                       compiled_graphs=fast_backbone.compile_count() if self.cuda else 0)
        return run, measured

    # ------------------------------------------------------------ compiled + whole-step CUDA graph
    def measure_graph(self, stage, compile_ms):
        for widest in (99, 23, 20):
            failure = None
            try:
                return self.graph_shapes(stage, compile_ms, [s for s in self.shape_list() if s[1] <= widest], widest)
            except torch.OutOfMemoryError as error:
                failure = str(error)[:300]
            self.emit(section="oom", stage=stage, mode="graph_compile", widest_included=widest, error=failure)
            if self.left() < 300:
                return

    def graph_shapes(self, stage, compile_ms, shapes, widest):
        self.compile_on(graph=True)
        self.release()
        run = self.build(stage, core_mode="graph")
        run.model.train()
        cfg = run.cfg
        static_cfg = dict(cfg, ema=cfg["ema_decay"], lambda_denoise=cfg.get("lambda_denoise"), beta_kl=0.0)
        task = SimpleNamespace(model=run.model, m1=run.m1, cfg=static_cfg, norm=cfg["norm"], anchor=None,
                               generator=run.generator)

        def refuse(*a, **k):
            raise RuntimeError("Every probe batch is static")

        runner = SimpleNamespace(task=task, model=run.model, params=run.params, optimizer=run.optimizer,
                                 ema=run.ema, cfg=static_cfg, step=refuse, state=refuse)
        variants, edge_counts = {}, np.diff(self.store.edge_ptr_cpu.numpy())
        began = time.perf_counter()
        packs = SimpleNamespace(static={}, caps={}, constants={}, packs={})
        for n, (count, width, _) in enumerate(shapes):
            key = (count, width)
            variants[n] = [self.rows_for(count, width, k) for k in range(VARIANTS)]
            packs.static[n], packs.caps[key] = key, max(int(edge_counts[r].sum()) for r in variants[n])
            packs.constants[key] = ss.pair_constants(count, width, self.device)

        def pack(n, k):
            count, width = packs.static[n]
            return ss.make_pack(self.batch(variants[n][k], width), packs.caps[count, width],
                                packs.constants[count, width], self.device)

        for n in packs.static:
            packs.packs[n] = pack(n, 0)
        stepper = ss.StaticStep(runner, stage, packs, capture=self.cuda, compiled=self.cuda)
        if self.cuda:
            stepper.capture_all()
        packs.packs.clear()
        one_time = time.perf_counter() - began
        self.emit(section="capture", stage=stage, seconds=one_time, buckets=len(packs.caps), **self.memory())
        measured, step_number = {}, 0
        warm, timed = (1, 1) if self.args.smoke else (2, self.args.steps)
        for n, (count, width, batches) in enumerate(shapes):
            if self.left() < 45:
                break
            if self.cuda:
                torch.cuda.reset_peak_memory_stats()
            began = None
            for k in range(warm + timed):
                if k == warm:
                    self.sync()
                    began = time.perf_counter()
                packs.packs[n] = pack(n, k % VARIANTS)  # built from the store every step, as full scale would
                loss, _, _ = runner.step(n, None, 0, step_number + 1, step_number)
                step_number += 1
                packs.packs.pop(n)
            self.sync()
            measured[count, width] = 1000 * (time.perf_counter() - began) / timed
            self.emit(section="shape", stage=stage, mode="graph_compile", rows=count, width=width, batches=batches,
                      ms_per_step=measured[count, width], loss=float(loss),
                      speedup_vs_compile=compile_ms.get((count, width), math.nan) / measured[count, width],
                      **self.memory())
        self.summarize(stage, "graph_compile", measured, one_time_seconds=one_time, steps_run=step_number,
                       stats=stepper.stats, widest_included=widest)

    # ------------------------------------------------------------ pause and resume
    def resume_full_trainer(self, stage):
        """train_325m_tgt.train itself, eager: one pass on a 30k-row prefix, pause, resume in a new model, one more
        pass, pause. Eager, because new model objects would compile again (that cost is first_step_seconds)."""
        fast_backbone.disable()
        self.release()
        out = self.args.out / f"resume_{stage}"
        rows = 64 if self.args.smoke else 30_720
        cfg = dict(self.configs[stage], rows=rows, passes=2, sanity_rows=64,
                   batch_size=16 if self.args.smoke else BATCH)
        store = Packed325MStore.__new__(Packed325MStore)
        store.__dict__.update(self.store.__dict__)
        store.num_graphs = rows
        store.node_ptr_cpu = self.store.node_ptr_cpu[:rows + 1]
        inputs = out / "inputs"
        inputs.mkdir(parents=True, exist_ok=True)
        m1_path = m2_path = None
        if stage == "c1":
            torch.manual_seed(cfg["seed"])
            m1_path, m2_path = inputs / "m1.pt", inputs / "m2.pt"
            atomic_torch_save(m1_path, dict(model=TGTNet("m1").state_dict()))
            atomic_torch_save(m2_path, dict(model=TGTNet("m2").state_dict(), stage="stage2", weights="ema",
                                            norm=cfg["norm"]))
        trainer_args = SimpleNamespace(stage=STAGE_KEY[stage], output=out / "run", m1=m1_path, m2=m2_path,
                                       no_verify_sha=True, stop_after_pass=1)
        began = time.perf_counter()
        first = full.train(trainer_args, cfg, store, lambda: False)
        paused_at = time.perf_counter()
        first_pass = json.loads((out / "run" / "training_progress.json").read_bytes())
        trainer_args.stop_after_pass = 2
        second = full.train(trainer_args, cfg, store, lambda: False)
        ended = time.perf_counter()
        records = json.loads((out / "run" / "training_progress.json").read_bytes())
        checkpoint = out / "run" / "last_checkpoint.pt"
        size = checkpoint.stat().st_size
        began_load = time.perf_counter()
        torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.emit(section="resume", stage=stage, trainer="train_325m_tgt.train", exit_codes=[first, second],
                  status=records["status"], completed_passes=records["completed_passes"], rows=rows,
                  first_call_seconds=paused_at - began, resumed_call_seconds=ended - paused_at,
                  first_pass_seconds=first_pass["pass_wall_seconds"],
                  resumed_pass_seconds=records["pass_wall_seconds"], steps_per_pass=math.ceil(rows / cfg["batch_size"]),
                  checkpoint_mb=size / 1e6, checkpoint_load_seconds=time.perf_counter() - began_load)
        for name in ("last_checkpoint.pt",):
            (out / "run" / name).unlink(missing_ok=True)
        for path in inputs.iterdir():
            path.unlink()

    def resume_m1(self, run, width):
        """M1 has no packed-store trainer: save model, optimizer, EMA and RNG, reload into new objects, compare."""
        rows = self.rows_for(256 if not self.args.smoke else 8, width, 0)
        path = self.args.out / "m1_checkpoint.pt"
        began = time.perf_counter()
        atomic_torch_save(path, dict(model=run.model.state_dict(), optimizer=run.optimizer.state_dict(),
                                     ema=run.ema.state_dict(),
                                     rng=torch.cuda.get_rng_state() if self.cuda else torch.get_rng_state()))
        saved_seconds, size = time.perf_counter() - began, path.stat().st_size

        def next_loss(state):
            torch.manual_seed(123)
            return float(self.step(state, rows, width, 0))

        original = next_loss(run)
        self.sync()
        began = time.perf_counter()
        fresh = self.build("m1", core_mode="compile")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        fresh.model.load_state_dict(saved["model"], strict=True)
        fresh.optimizer.load_state_dict(saved["optimizer"])
        fresh.ema.load_state_dict(saved["ema"])
        fresh.model.train()
        load_seconds = time.perf_counter() - began
        began = time.perf_counter()
        resumed = next_loss(fresh)
        self.sync()
        first_step_seconds = time.perf_counter() - began
        difference = max(float((a.detach() - b.detach()).abs().max()) for a, b in zip(run.params, fresh.params))
        self.emit(section="resume", stage="m1", trainer="probe step", save_seconds=saved_seconds,
                  checkpoint_mb=size / 1e6, load_seconds=load_seconds, resumed_first_step_seconds=first_step_seconds,
                  loss_original=original, loss_resumed=resumed,
                  max_weight_difference_after_one_step=difference)
        path.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    rt.add_inputs(parser)
    parser.add_argument("--polar-h", type=Path, required=True)
    parser.add_argument("--shapes", type=Path, default=HERE / "batch_shapes.json")
    parser.add_argument("--stages", required=True, help="comma list of m1,m2,c1")
    parser.add_argument("--steps", type=int, default=8, help="timed steps per batch shape")
    parser.add_argument("--budget-seconds", type=float, default=2000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true",
                        help="local CPU code check: 1,000 rows, three shapes of 8 molecules; use the 550K overlay")
    parser.add_argument("--wall-seconds", type=float, default=0)
    parser.add_argument("--ready-file", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    stages = args.stages.split(",")
    if set(stages) - {"m1", "m2", "c1"}:
        parser.error("unknown stage")
    probe = Probe(args)
    ss.LOSSES["m1"] = m1_static_loss
    fast_backbone.supply_registered_seed()
    if probe.cuda:
        rt.configure_precision("fp32")
    else:  # the trainer's pass resume reads the CUDA RNG; the CPU smoke stands in for it
        torch.cuda.get_rng_state = lambda *a: torch.get_rng_state()
        torch.cuda.set_rng_state = lambda *a: None
        torch.cuda.get_device_name = lambda *a: "cpu-smoke"
        torch.cuda.max_memory_allocated = lambda *a: 0
    probe.emit(section="platform", stages=stages, batch_size=BATCH, device=args.device,
               **(rt.hardware() if probe.cuda else {}), budget_seconds=probe.budget)
    probe.load()
    if args.ready_file:
        args.ready_file.write_text("ready", encoding="utf-8")

    def guarded(section, stage, function, *a, need=0.0):
        if probe.left() < need:
            probe.emit(section=section, stage=stage, status="skipped: budget", left=probe.left(), need=need)
            return None
        try:
            return function(*a)
        except Exception as error:  # one part that cannot run must not lose the others
            traceback.print_exc()
            probe.emit(section=section, stage=stage, status="error", error=f"{type(error).__name__}: {error}"[:800])
            return None

    # Compiled mode and the pause/resume of every stage first; the graph mode takes what is left.
    compiled = {}
    for stage in stages:
        result = guarded("compile", stage, probe.measure_compile, stage, need=0 if args.smoke else 300)
        if result is None:
            continue
        run, compiled[stage] = result
        if stage == "m1":
            widest = max(w for _, w, _ in probe.shapes)
            guarded("resume", stage, probe.resume_m1, run, widest, need=0 if args.smoke else 60)
        del run, result
        if stage != "m1":
            guarded("resume", stage, probe.resume_full_trainer, stage, need=0 if args.smoke else 150)
    for stage in stages:
        guarded("graph_compile", stage, probe.measure_graph, stage, compiled.get(stage, {}),
                need=0 if args.smoke else 600)
    probe.emit(section="done", host_peak_gb=host_peak_gb())
    return 0


def m1_static_loss(task, core, x):
    """Stage1Task.loss on the static pack."""
    _, pair = ss.run_core(core, task.model.backbone, x)
    molmean, pairmean = ss.molecule_ce(ss.pair_logits(task.model, pair, x), x)
    return molmean, dict(ce_molmean=molmean.detach(), ce_pairmean=pairmean.detach())


if __name__ == "__main__":
    raise SystemExit(main())
