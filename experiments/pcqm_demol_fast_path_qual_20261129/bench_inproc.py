"""In-process decomposition and step-wise equivalence (one data build, arms rebuilt from the same seed).
python bench_inproc.py <out.json> [timing_steps=700] [equiv_steps=100]   (repo python, cwd = worktree root; workers = 0)
Phase L: loader cost per batch (workers=0) and host batch preparation cost.
Phase E: step-wise loss traces on the first `equiv_steps` batches for S, S (repeat), N, G (DropPath off recipe and DropPath 0.10 recipe).
Phase T: step-only timing on pre-fetched batches (loader excluded), steps 100..end, interleaved S N G S N G.
"""
import contextlib
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "platforms" / "ims")); sys.path.insert(0, str(HERE))
import fastpath  # noqa: E402
import family_recipe_run as frr  # noqa: E402
import molgap.training_reproducibility as tr  # noqa: E402
from molgap.family_training_data import load_training_data  # noqa: E402
from molgap.family_training_kernel import ContractSchedule, FamilyKernel  # noqa: E402
from molgap.family_training_loaders import FamilyLoaders  # noqa: E402
from molgap.family_training_policy import mode_policy  # noqa: E402
from molgap.family_training_runner import read_recipe  # noqa: E402
from molgap.gptrans_execution_tuning import ExecutionTuning  # noqa: E402

out_path = Path(sys.argv[1]); T_STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 700; E_STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 100
FIXED = Path("D:/molgap-artifacts/ims_weekend_20261120/local_fixed_root")
WORK = Path("D:/molgap-artifacts/demol_fast_path_qual_20261129/bench"); WORK.mkdir(parents=True, exist_ok=True)
res = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
orig_fill = tr.deterministic_memory_fill_context

def setup(recipe_name, arm):
    """Fresh kernel for one arm; S = deterministic exactly as the runner, N/G = determinism off."""
    import molgap.family_training_kernel as fk
    tr.configure_fp32_determinism(42)
    if arm == "S":
        tr.deterministic_memory_fill_context = orig_fill
    else:
        torch.use_deterministic_algorithms(False)
        tr.deterministic_memory_fill_context = lambda *, enabled: contextlib.nullcontext()
    kernel = FamilyKernel(RECIPES[recipe_name], INITIAL, device="cuda")
    schedule = ContractSchedule(kernel); schedule.before_pass(0, 0)
    step = kernel.step
    if arm == "G":
        step = fastpath.GraphStep(kernel, kernel.step, CAPS)
        kernel._gs = step
        step = lambda b, **kw: kernel._gs(b, **kw)
    return kernel, step

recipes = {n: read_recipe(HERE / "recipes" / f"{n}.recipe.json")[1] for n in ("droppath010", "nodroppath")}
RECIPES = recipes
rec0 = recipes["droppath010"]
out = WORK / "run"; out.mkdir(exist_ok=True)
t = time.time()
data = load_training_data(frr._dataset_mount(FIXED, rec0.dataset, out), rec0.dataset)
data = mode_policy(rec0.family, rec0.mode).attach_inputs(FIXED, None, data)
res["data_build_s"] = round(time.time() - t, 1)
CAPS, caps_stats = fastpath.compute_caps(data.train, len(data.train)); res["caps"], res["caps_stats"] = CAPS, caps_stats
INITIAL = out / "initial_state_placeholder.pt"
tr.atomic_torch_save(INITIAL, {"unused_standalone_model_builds_from_seed": torch.zeros(1)})
loaders = FamilyLoaders(rec0, data, ExecutionTuning(independent_models=1, training_workers=0, total_cpu_budget=4))

# ---- Phase L
n_batches = max(T_STEPS, E_STEPS)
t = time.perf_counter(); it = iter(loaders.training); batches = [next(it) for _ in range(n_batches)]; load_s = time.perf_counter() - t
res["loader_s_per_batch_workers0"] = round(load_s / n_batches, 4)
kernel, _ = setup("droppath010", "S")
torch.cuda.synchronize(); t = time.perf_counter()
for b in batches[:100]:
    kernel._gptrans_batch(b, training=True)
torch.cuda.synchronize(); res["host_prepare_and_h2d_s_per_batch"] = round((time.perf_counter() - t) / 100, 4)

# ---- Phase E
def trace(recipe_name, arm, steps):
    kernel, step = setup(recipe_name, arm)
    losses = []
    for b in batches[:steps]:
        loss, _, _ = step(b, check_finite=False)
        losses.append(float(loss))
    return losses
res["equiv"] = {}
for recipe_name in ("nodroppath", "droppath010"):
    tr_ = {arm: trace(recipe_name, arm, E_STEPS) for arm in ("S", "N", "G")}
    tr_["S_repeat"] = trace(recipe_name, "S", E_STEPS)
    S = torch.tensor(tr_["S"], dtype=torch.float64)
    def rel(a): return ((torch.tensor(a, dtype=torch.float64) - S).abs() / S.abs())
    res["equiv"][recipe_name] = {
        "S_repeat_bitwise_equal": tr_["S"] == tr_["S_repeat"],
        **{f"{arm}_vs_S": {"step1_rel": float(rel(tr_[arm])[0]), "max_rel": float(rel(tr_[arm]).max()), "max_rel_at_step": int(rel(tr_[arm]).argmax()) + 1,
                           "rel_at_10": float(rel(tr_[arm])[9]), "rel_at_50": float(rel(tr_[arm])[min(49, E_STEPS - 1)]), "rel_at_end": float(rel(tr_[arm])[-1])} for arm in ("N", "G")},
        "G_vs_N_max_rel": float(((torch.tensor(tr_["G"], dtype=torch.float64) - torch.tensor(tr_["N"], dtype=torch.float64)).abs() / torch.tensor(tr_["N"], dtype=torch.float64).abs()).max()),
        "traces": tr_}
    print("equiv", recipe_name, {k: v for k, v in res["equiv"][recipe_name].items() if k != "traces"}, flush=True)
    out_path.write_text(json.dumps(res), encoding="utf-8")

# ---- Phase T
def timed(arm):
    torch.cuda.reset_peak_memory_stats()
    kernel, step = setup("droppath010", arm)
    marks = []
    for i, b in enumerate(batches[:T_STEPS]):
        step(b, check_finite=False)
        if i == 99:
            torch.cuda.synchronize(); marks.append(time.perf_counter())
    torch.cuda.synchronize(); marks.append(time.perf_counter())
    mem = torch.cuda.max_memory_reserved() / 2**30
    extra = {"replays": kernel._gs.replays, "fallbacks": kernel._gs.fallbacks} if arm == "G" else {}
    del kernel, step
    torch.cuda.empty_cache()
    return {"step_s": (marks[1] - marks[0]) / (T_STEPS - 100), "max_mem_reserved_gib": round(mem, 3), **extra}
res["timing"] = []
for rep in range(2):
    for arm in ("S", "N", "G"):
        r = timed(arm); r.update(arm=arm, rep=rep); res["timing"].append(r)
        print("timing", r, flush=True)
        out_path.write_text(json.dumps(res), encoding="utf-8")
med = {a: sorted(r["step_s"] for r in res["timing"] if r["arm"] == a) for a in ("S", "N", "G")}
res["step_s_median"] = {a: (v[0] + v[1]) / 2 for a, v in med.items()}
res["speedup_vs_S"] = {a: res["step_s_median"]["S"] / res["step_s_median"][a] for a in ("N", "G")}
out_path.write_text(json.dumps(res), encoding="utf-8")
print(json.dumps({k: v for k, v in res.items() if k not in ("equiv",)}, indent=1))
