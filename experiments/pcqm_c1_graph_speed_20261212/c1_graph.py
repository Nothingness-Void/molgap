"""C1 cross-fit trainer (fast_c1 / c1_cf2 arguments) with a static-shape step. Extra flags on top of fast_c1's
(--eval-every, --static-cache, --light, --no-finalize, --deterministic [warn_only]):

  --step-mode {orig,eager_nosync,padded_eager,graph}   default orig. Every mode but orig forces --static-cache (the pack reads the
                   cached device batch and static shortest paths). graph = one CUDA graph per exact (B, L), see c1_padded.py.
  --profile-steps N  GPU-only cost: after pass 1 (all batches cached) profile N steps, write profile.json, exit 0. For R0.

Writes <out>/C1_exrbf_frozen/step_timing.json like fast_c1, plus the mode and the graph counters.
"""
import atexit
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "pcqm_stage1_speedup_20261212")]
import fast_c1  # noqa: E402
import fast_cache  # noqa: E402

fast_cache.setup_paths()
MODES = ("orig", "eager_nosync", "padded_eager", "graph")


def pop(argv, name, default, cast=str):
    if name in argv:
        at = argv.index(name)
        value = cast(argv[at + 1])
        del argv[at:at + 2]
        return value
    return default


def device_ms(prof):
    events = prof.key_averages()
    total = 0.0
    for e in events:
        if str(getattr(e, "device_type", "")).endswith("CUDA"):
            total += getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0)
    return total / 1e3


def timed(engine, step, state_fn, profile):
    """Instance-level version of fast_c1.install_timing (a class patch would not see an attached step), plus the profiler window."""
    import torch
    state = dict(enqueue_s=0.0, steps=0, synced=[], prof=None, window=0, started=0.0, enqueue=0.0)

    def wrapped(batch, rows, epoch, index, global_step):
        window = profile and epoch >= 1 and index >= 5 and state["window"] < profile
        if window and state["prof"] is None:
            torch.cuda.synchronize()
            state["prof"] = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
            state["prof"].__enter__()
            state["started"] = time.perf_counter()
        sync = global_step % 25 == 7 and not window
        if sync:
            torch.cuda.synchronize()
        start = time.perf_counter()
        result = step(batch, rows, epoch, index, global_step)
        enqueue = time.perf_counter() - start
        if sync:
            torch.cuda.synchronize()
            state["synced"].append((epoch, round((time.perf_counter() - start) * 1e3, 2), round(enqueue * 1e3, 2)))
        elif window:
            state["window"] += 1
            state["enqueue"] += enqueue
            if state["window"] == profile:
                torch.cuda.synchronize()
                wall = time.perf_counter() - state["started"]
                state["prof"].__exit__(None, None, None)
                Path(engine.out, "profile.json").write_text(json.dumps(dict(
                    steps=profile, gpu_kernel_ms_per_step=device_ms(state["prof"]) / profile,
                    enqueue_ms=1e3 * state["enqueue"] / profile, wall_ms=1e3 * wall / profile, mode=state_fn()["mode"])))
                sys.exit(0)
        else:
            state["enqueue_s"] += enqueue
            state["steps"] += 1
        return result

    def write():
        Path(engine.out, "step_timing.json").write_text(json.dumps(dict(
            enqueue_ms_mean=1e3 * state["enqueue_s"] / max(state["steps"], 1), synced_epoch_ms_enqueue_ms=state["synced"], **state_fn())))

    atexit.register(write)
    return wrapped


def hook(mode, profile):
    import c1_cf
    import c1_padded
    X = c1_cf.X
    original_run = X.ExpectedEngine.run

    def run(self, batches, *args, **kwargs):
        if not hasattr(self, "_c1_graph"):
            if mode == "orig":
                self._c1_graph = None
                state = lambda: dict(mode=mode)  # noqa: E731
            else:
                items = [batches[n] for n in range(len(batches))]  # train batches are memoized by --static-cache
                self._c1_graph = c1_padded.attach(self, items, mode)
                state = lambda: dict(mode=mode, graph=self._c1_graph.stats, keys=sorted(map(list, self._c1_graph.keys)))  # noqa: E731
            if mode != "orig" or profile:
                self.step = timed(self, self.step, state, profile)
        return original_run(self, batches, *args, **kwargs)

    X.ExpectedEngine.run = run


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    mode, profile = pop(argv, "--step-mode", "orig"), pop(argv, "--profile-steps", 0, int)
    if mode not in MODES:
        raise SystemExit(f"--step-mode must be one of {MODES}")
    if mode != "orig":
        fast_c1.install_timing = lambda X: None  # the instance-level timer above replaces it
        if "--static-cache" not in argv:
            argv.append("--static-cache")
    original_install = fast_c1.install

    def install(every, no_finalize):
        original_install(every, no_finalize)
        hook(mode, profile)

    fast_c1.install = install
    return fast_c1.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
