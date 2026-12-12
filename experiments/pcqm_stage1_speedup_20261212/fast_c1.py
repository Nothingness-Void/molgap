"""C1 cross-fit trainer (c1_cf2) with result-preserving speedups; same arguments as c1_cf2.py plus:

  --eval-every N   dev evaluation only on passes N, 2N, ... and the last pass. Weights are unchanged (evaluation is no_grad
                   and Engine.seed_pass reseeds every pass); skipped passes log no dev_k1_mae_meV / frozen_m1_unchanged.
  --static-cache   fast_cache.install(): GPU-resident batches, shortest paths / pair indices computed once (bit-identical).
  --light          benchmark only: read train shard 0 and dev shard 0 (normalisation then differs from a real run).
  --no-finalize    benchmark only: skip the final K1/K8 dev scoring (final_ema.pt is still written).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fast_cache  # noqa: E402

fast_cache.setup_paths()
sys.dont_write_bytecode = True


def install_timing(X):
    """CPU enqueue time of every step, plus every 25th step timed with a sync around it (is the step launch-bound?)."""
    import atexit
    import json
    import time

    import torch
    state = dict(enqueue_s=0.0, steps=0, synced=[], out=None)
    original = X.ExpectedEngine.step

    def step(self, batch, rows, epoch, index, global_step):
        state["out"] = str(self.out)
        sync = global_step % 25 == 7
        if sync:
            torch.cuda.synchronize()
        start = time.perf_counter()
        result = original(self, batch, rows, epoch, index, global_step)
        enqueue = time.perf_counter() - start
        if sync:
            torch.cuda.synchronize()
            state["synced"].append((epoch, round((time.perf_counter() - start) * 1e3, 2), round(enqueue * 1e3, 2)))
        else:
            state["enqueue_s"] += enqueue
            state["steps"] += 1
        return result

    X.ExpectedEngine.step = step

    def write():
        if state["out"]:
            (Path(state["out"]) / "step_timing.json").write_text(json.dumps(dict(
                enqueue_ms_mean=1e3 * state["enqueue_s"] / max(state["steps"], 1), synced_epoch_ms_enqueue_ms=state["synced"])))

    atexit.register(write)


def install(every, no_finalize):
    import c1_cf  # imports exrbf_train (and engine / sidecar) after the optional cache patches

    X = c1_cf.X
    install_timing(X)
    if no_finalize:
        X.finalize = lambda engine: None
    if every <= 1:
        return
    original_evaluate = X.ExpectedTask.evaluate
    original_init = X.ExpectedEngine.__init__

    def init(self, task, cfg, out):
        original_init(self, task, cfg, out)
        task.engine = self  # evaluate() reads the 0-based pass index from engine.completed (updated after evaluate)

    def evaluate(self):
        number = self.engine.completed + 1
        if number % every and number != self.cfg["passes"]:
            return {}
        return original_evaluate(self)

    X.ExpectedEngine.__init__ = init
    X.ExpectedTask.evaluate = evaluate


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    every = 1
    if "--eval-every" in argv:
        at = argv.index("--eval-every")
        every = int(argv[at + 1])
        del argv[at:at + 2]
    if "--deterministic" in argv:  # exrbf_train's strict mode raises on torch.bincount (CUDA); warn instead, as probe_front does
        import torch
        argv.remove("--deterministic")
        torch.use_deterministic_algorithms(True, warn_only=True)
    flags = {name: name in argv for name in ("--static-cache", "--light", "--no-finalize")}
    argv = [a for a in argv if a not in flags]
    if flags["--static-cache"]:
        fast_cache.install()
    if flags["--light"]:
        fast_cache.light_shards()
    install(every, flags["--no-finalize"])
    import c1_cf2
    return c1_cf2.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
