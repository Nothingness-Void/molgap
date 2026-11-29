"""Experiment-local launcher: runs the unmodified IMS runner (platforms/ims/family_recipe_run.py) with in-process patches.

ARM=S  slow reference (no patch except timing)
ARM=N  determinism off (deterministic algorithms off, memory-fill context bypassed)
ARM=G  N + whole-step CUDA graph (fastpath.GraphStep)
Env: TIMING_OUT=<json> LOGLOSS=<n steps to log sync'd losses, 0=none> KILL_AFTER_CALLS=<n> (hard exit after n steps in this process).
Usage (repo python, cwd = worktree root): python launch.py <family_recipe_run args>
"""
import atexit
import contextlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "platforms" / "ims"))
sys.path.insert(0, str(Path(__file__).parent))

import torch  # noqa: E402

ARM = os.environ.get("ARM", "S")
LOGLOSS = int(os.environ.get("LOGLOSS", "0"))
KILL_AFTER = int(os.environ.get("KILL_AFTER_CALLS", "0"))
OUT = Path(os.environ["TIMING_OUT"])
rec = {"arm": ARM, "stamps": [], "loss": [], "caps": None, "caps_stats": None, "graph": None, "torch": torch.__version__}

import molgap.training_reproducibility as tr  # noqa: E402
import molgap.demol_cin as demol  # noqa: E402
from molgap.family_training_kernel import FamilyKernel  # noqa: E402
import fastpath  # noqa: E402

if ARM in ("N", "G"):
    _orig_cfg = tr.configure_fp32_determinism

    def _cfg(seed):
        result = _orig_cfg(seed)
        torch.use_deterministic_algorithms(False)
        result["deterministic_algorithms"] = False
        return result

    tr.configure_fp32_determinism = _cfg
    tr.deterministic_memory_fill_context = lambda *, enabled: contextlib.nullcontext()

if ARM == "G":
    _orig_attach = demol.attach_inputs

    def _attach(input_root, sidecar, data):
        out = _orig_attach(input_root, sidecar, data)
        rec["caps"], rec["caps_stats"] = fastpath.compute_caps(out.train, len(out.train))
        return out

    demol.attach_inputs = _attach

_orig_step = FamilyKernel.step
_calls = [0]


def _step(self, cpu_batch, **kw):
    fn = _orig_step
    if ARM == "G":
        gs = self.__dict__.get("_graph_step")
        if gs is None:
            gs = self._graph_step = fastpath.GraphStep(self, lambda b, **k: _orig_step(self, b, **k), rec["caps"])
        fn = lambda s, b, **k: gs(b, **k)
    if LOGLOSS:
        first = next(iter(self.optimizer.state.values()), {}).get("step")
        s0 = int(first) if first is not None else 0
    result = fn(self, cpu_batch, **kw)
    _calls[0] += 1
    if LOGLOSS and _calls[0] <= LOGLOSS:
        rec["loss"].append([s0 + 1, float(result[0])])
    rec["stamps"].append(time.perf_counter())
    if ARM == "G":
        rec["graph"] = {"replays": gs.replays, "fallbacks": gs.fallbacks}
    if KILL_AFTER and _calls[0] >= KILL_AFTER:
        _dump()
        os._exit(137)
    return result


def _dump():
    rec["max_mem_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
    rec["max_mem_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    rec["calls"] = _calls[0]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rec), encoding="utf-8")


FamilyKernel.step = _step
atexit.register(_dump)

if __name__ == "__main__":
    import family_recipe_run
    code = family_recipe_run.main(sys.argv[1:])
    # graph counters are on the kernel instance, which family_recipe_run does not expose; the launcher records them via the step wrapper
    raise SystemExit(code)
