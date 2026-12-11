"""Step A qualification gate (zero training): params, spectral gradcheck + stress, equivariance, pure-2D, strict-FP32 latency.

Writes step_a_report.json (experiment dir) with PASS/KILL. Run on the idle RTX 5060: batch 256, TF32 off, FP32.
`--skip-latency` runs the correctness sections only. No protected role is read (dev rows [500000, 550000) only).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch, Data

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spectralpath as sp  # noqa: E402
import spectral  # noqa: E402
import topo_prep  # noqa: E402
import bench  # noqa: E402
import data  # noqa: E402
from sidecar import to_device  # noqa: E402
from molgap.gptrans_execution_backend import prepare_layout  # noqa: E402

KILL_PARAMS, KILL_DEV_MS, KILL_N50_MS = 2_200_000, 0.080, 1.00
STRETCH_DEV_MS, STRETCH_N50_MS = 0.0598, 0.65
GATE2A_DEV_MS, GATE2A_N50_MS = 0.120, 2.179
ARTIFACTS = Path("D:/molgap-artifacts/spectralpath-gramnet-500k-20261211")


# ------------------------------------------------------------------------------------------------- spectral stress
def prescribed(lams, dtype=torch.float64, seed=0):
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(len(lams), len(lams), dtype=dtype, generator=g))
    return (q * torch.tensor(lams, dtype=dtype)) @ q.T


def k3_of(x, mask=None, **kw):
    a = 0.5 * (x + x.transpose(1, 2))
    if mask is not None:
        a = a * (mask[:, :, None] * mask[:, None, :])
    return spectral.spectral_k3(a, **kw)[0]


def spectral_suite():
    out, ok = {}, True
    cases = {  # prescribed spectra with the taper ACTIVE: lam_3 inside (tau, tau + delta)
        "taper_active_distinct": [3, 2, 1.05, 1.0, 0.2, -0.5, -1, -1.5],
        "taper_active_mid": [3, 2.0, 1.0258, 1.0, 0.5, 0.1, -0.5],
        "benzene_tie_lam1_eq_lam2": [2.5, 2.5, 1.5, 0.5, 0.1, -0.3, -1, -2],
        "benzene_tie_with_active_taper": [2.0, 2.0, 1.03, 1.0, 0.1, -0.5, -1],
    }
    for name, lams in cases.items():
        a = prescribed(lams)[None].requires_grad_(True)
        passed = bool(torch.autograd.gradcheck(k3_of, (a,), eps=1e-6, atol=1e-6, rtol=1e-5))
        out[name] = dict(gradcheck=passed)
        ok &= passed
    # (a) random symmetric N <= 8, mixed real sizes with zero padding
    g = torch.Generator().manual_seed(1)
    mask = torch.tensor([[1] * n + [0] * (8 - n) for n in (4, 6, 8, 5)], dtype=torch.float64)
    x = torch.randn(4, 8, 8, dtype=torch.float64, generator=g).requires_grad_(True)
    passed = bool(torch.autograd.gradcheck(lambda t: k3_of(t, mask), (x,), eps=1e-6, atol=1e-6, rtol=1e-5))
    out["random_n_le_8_padded"] = dict(gradcheck=passed)
    ok &= passed
    # (c) exact cutoff tie lam_3 = lam_4: finite + permutation consistent (non-differentiable point, no gradcheck)
    a = prescribed([2, 1.02, 1, 1, 0, -1])[None]
    perm = torch.randperm(6, generator=g)
    grads = []
    for mat in (a, a[:, perm][:, :, perm]):
        t = mat.clone().requires_grad_(True)
        (k3_of(t) ** 2).sum().backward()
        grads.append(t.grad)
    finite = bool(torch.isfinite(grads[0]).all() & torch.isfinite(grads[1]).all())
    consistent = float((grads[1] - grads[0][:, perm][:, :, perm]).abs().max())
    out["cutoff_tie_2_1.02_1_1_0_-1"] = dict(finite=finite, permutation_grad_max_abs_diff=consistent)
    ok &= finite and consistent < 1e-9
    # (d) A = 0 startup
    t = torch.zeros(1, 6, 6, dtype=torch.float64, requires_grad=True)
    (k3_of(t) ** 2).sum().backward()
    out["A_zero_startup"] = dict(finite=bool(torch.isfinite(t.grad).all()), max_abs_grad=float(t.grad.abs().max()))
    ok &= out["A_zero_startup"]["finite"]
    # (e) width 32 vs 33 route equivalence (forward + backward), real molecules of 20..30 atoms
    out["route_32_vs_33"] = route_equivalence()
    ok &= out["route_32_vs_33"]["passed"]
    # rr_stp fallback flag runs and differs from the exact adjoint
    a = prescribed(cases["taper_active_distinct"])[None]
    cot = torch.randn(1, 8, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
    grads = []
    for rr in (False, True):
        t = a.clone().requires_grad_(True)
        (k3_of(t, rr_stp=rr) * cot).sum().backward()
        grads.append(t.grad)
    out["rr_stp_flag"] = dict(runs=True, differs_from_exact=float((grads[0] - grads[1]).abs().max()) > 1e-6)
    out["gamma_exceed_40_count"] = int(spectral.STATS["exceed"])
    return out, bool(ok)


def route_equivalence():
    if not torch.cuda.is_available():
        return dict(passed=False, reason="no cuda")
    g = torch.Generator().manual_seed(7)
    counts = [20, 25, 30, 32, 17, 28]
    res = {}
    for dtype in (torch.float32, torch.float64):
        mats = {}
        for width, route in ((32, "auto"), (33, "auto"), (33, "cpu"), (32, "cpu")):
            base = torch.zeros(len(counts), 33, 33, dtype=torch.float64)
            for k, n in enumerate(counts):
                r = torch.randn(n, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(100 + k)) * 2
                gram = r @ r.T - 0.3 * torch.eye(n, dtype=torch.float64)
                gram = gram - gram.mean(0) - gram.mean(1, keepdim=True) + gram.mean()
                base[k, :n, :n] = gram
            a = base[:, :width, :width].to(dtype).cuda().requires_grad_(True)
            counts_t = torch.tensor(counts).cuda()
            k3 = spectral.spectral_k3(a, False, route, counts_t)[0]
            (k3.square() * torch.linspace(0.5, 1.5, 33, device="cuda", dtype=dtype)[None, :width, None]).sum().backward()
            mats[(width, route)] = (k3.detach()[:, :32, :32].cpu(), a.grad.detach()[:, :32, :32].cpu())
        ref = mats[(32, "auto")]
        tol = 2e-5 if dtype == torch.float32 else 1e-9  # relative to the largest reference entry
        errs = {f"{w}_{r}": dict(k3=float((mats[(w, r)][0] - ref[0]).abs().max() / ref[0].abs().max()),
                                 grad=float((mats[(w, r)][1] - ref[1]).abs().max() / ref[1].abs().max()))
                for (w, r) in mats if (w, r) != (32, "auto")}
        res[str(dtype).split(".")[-1]] = dict(errors=errs, tolerance=tol,
                                               passed=all(max(v.values()) < tol for v in errs.values()))
    # wide molecules (N = 40) go through the split CPU route and stay finite and sorted
    big = torch.zeros(3, 40, 40, dtype=torch.float32)
    for k, n in enumerate((40, 20, 36)):
        r = torch.randn(n, 3, generator=torch.Generator().manual_seed(k))
        big[k, :n, :n] = r @ r.T
    a = big.cuda().requires_grad_(True)
    k3, lam, _ = spectral.spectral_k3(a, False, "auto", torch.tensor([40, 20, 36]).cuda())
    k3.square().sum().backward()
    res["mixed_split_route_finite_sorted"] = bool(torch.isfinite(a.grad).all() and torch.isfinite(k3).all()
                                                  and (lam[:, :-1] >= lam[:, 1:] - 1e-6).all())
    res["passed"] = bool(res["float32"]["passed"] and res["float64"]["passed"] and res["mixed_split_route_finite_sorted"])
    return res


# ------------------------------------------------------------------------------------------------- equivariance
def slice_graphs(cpu):
    ptr, ei = cpu.ptr.numpy(), cpu.edge_index.numpy()
    graphs = []
    for m in range(len(ptr) - 1):
        lo, hi = ptr[m], ptr[m + 1]
        sel = np.flatnonzero((ei[0] >= lo) & (ei[0] < hi))
        graphs.append(Data(x=cpu.x[lo:hi], edge_index=torch.from_numpy(ei[:, sel] - lo).long(), edge_attr=cpu.edge_attr[sel],
                           pos=cpu.pos[lo:hi], y=torch.zeros(1)))
    return graphs


def automorphic_graph(n, bonds, ring, bond_type, conj):
    """OGB-format molecule whose automorphism group makes A exactly degenerate (same feature layout as bench.synthetic_graph)."""
    deg = np.zeros(n, dtype=int)
    for a, b in bonds:
        deg[a] += 1
        deg[b] += 1
    x = [[5, 0, int(deg[k]), 5, max(0, 4 - int(deg[k])), 0, 1 if k in ring else 2, int(k in ring), int(conj)] for k in range(n)]
    ei = torch.tensor([[a for a, b in bonds] + [b for a, b in bonds], [b for a, b in bonds] + [a for a, b in bonds]])
    ea = torch.tensor([[bond_type, 0, int(conj)]] * (2 * len(bonds)))
    return Data(x=torch.tensor(x), edge_index=ei, edge_attr=ea, pos=torch.zeros(n, 3), y=torch.zeros(1))


def tie_graphs():
    ring6 = [(k, (k + 1) % 6) for k in range(6)]
    return dict(benzene=automorphic_graph(6, ring6, set(range(6)), 3, True), cyclohexane=automorphic_graph(6, ring6, set(range(6)), 0, False),
                neopentane=automorphic_graph(5, [(0, k) for k in range(1, 5)], set(), 0, False))


def relabelled(graphs, picks, rng, extra=()):
    """Batch of graphs[picks] + `extra` (padding pressure): atoms permuted, bond list shuffled, molecule order shuffled.
    Returns batch and {pick: (perm, new_index)}; new atom k is original atom perm[k]."""
    order = [(p, graphs[p]) for p in picks] + [(None, g) for g in extra]
    rng.shuffle(order)
    out, mapping = [], {}
    for new_index, (p, g) in enumerate(order):
        n = g.x.shape[0]
        perm, edge_order = rng.permutation(n), rng.permutation(g.edge_index.shape[1])
        inverse = np.argsort(perm)
        local = torch.from_numpy(inverse[g.edge_index[:, edge_order].numpy()]).long()
        out.append(Data(x=g.x[perm], edge_index=local, edge_attr=g.edge_attr[edge_order], pos=g.pos[perm], y=torch.zeros(1)))
        if p is not None:
            mapping[p] = (perm, new_index)
    batch = Batch.from_data_list(out)
    batch.valid_mol = torch.ones(len(out), dtype=torch.bool)
    return topo_prep.attach(prepare_layout(batch)), mapping


def scale_heads(model, factor=6.0):
    """Random init gives near-zero Grams; scale the Gram heads so served distances are a few Angstrom (non-vacuous test)."""
    with torch.no_grad():
        model.score[-1].weight.mul_(factor)
        model.gram_factor.weight.mul_(factor)


def equivariance_pool(cohort):
    """~2 real dev molecules per size 5..18 (padding inside the batch), 3 automorphic near-tie molecules, and padding-pressure extras."""
    from sidecar import Cohort
    sizes = cohort.sizes()
    rows = np.concatenate([np.flatnonzero(sizes == n)[:2] for n in range(5, 19)])
    graphs = slice_graphs(Cohort.make_batch(cohort, rows))
    ties = tie_graphs()
    biggest = np.argsort(sizes, kind="stable")[-3:]
    extra = slice_graphs(Cohort.make_batch(cohort, biggest)) + [bench.synthetic_graph(26)]
    extra[-1].pos = torch.zeros(26, 3)
    return graphs + list(ties.values()), list(range(len(graphs), len(graphs) + len(ties))), list(ties), extra


def equivariance(cohort, dtype, device):
    """Atom order, bond order, molecule order, padding width and exact near-ties through the FULL model (forward and parameter gradients)."""
    torch.manual_seed(0)
    model = sp.SpectralPathGramNet().to(device=device, dtype=dtype).eval()
    scale_heads(model)
    graphs, tie_index, tie_names, extra = equivariance_pool(cohort)
    picks = list(range(len(graphs)))
    runs = []
    for seed, ex in ((1, ()), (2, extra)):
        batch, mapping = relabelled(graphs, picks, np.random.default_rng(seed), extra=ex)
        dev = to_device(batch, device) if device == "cuda" else batch
        model.zero_grad()
        out = model(dev)
        sel = torch.tensor([mapping[p][1] for p in picks], device=out["d2"].device)
        (out["d2"][sel] ** 2).sum().backward()
        runs.append(dict(d2=out["d2"].detach().cpu().double(), lam=out["lam"].detach().cpu().double(), mapping=mapping,
                         width=int(out["d2"].shape[1]), grads={n: p.grad.detach().cpu().double().clone() for n, p in model.named_parameters()}))
    worst_d, worst_d2, ties = 0.0, 0.0, {}
    for p in picks:
        (p0, q0), (p1, q1) = runs[0]["mapping"][p], runs[1]["mapping"][p]
        n = len(p0)
        a, b = torch.empty(n, n, dtype=torch.float64), torch.empty(n, n, dtype=torch.float64)
        a[p0[:, None], p0[None, :]] = runs[0]["d2"][q0, :n, :n]
        b[p1[:, None], p1[None, :]] = runs[1]["d2"][q1, :n, :n]
        off = ~torch.eye(n, dtype=torch.bool)
        d_a, d_b = a.clamp_min(0).sqrt(), b.clamp_min(0).sqrt()
        far = off & (torch.minimum(d_a, d_b) >= 0.5)  # sqrt amplifies float noise at d -> 0 (dd = dd2 / 2d)
        if far.any():
            worst_d = max(worst_d, float((d_a - d_b).abs()[far].max()))
        worst_d2 = max(worst_d2, float((a - b).abs()[off].max()))
        if p in tie_index:
            lam = runs[0]["lam"][q0]
            ties[tie_names[tie_index.index(p)]] = dict(min_gap_top5=float((lam[:5] - lam[1:6]).abs().min()), top_eigenvalues=[float(v) for v in lam[:6]])
    top = max(float(g.abs().max()) for g in runs[0]["grads"].values())  # bias-like parameters have exactly-zero true gradient (double centring)
    grad_diff = max(float((runs[0]["grads"][n] - runs[1]["grads"][n]).abs().max()) for n in runs[0]["grads"]) / top
    return dict(max_abs_distance_diff_A=worst_d, max_abs_squared_distance_diff_A2=worst_d2, param_grad_max_rel_diff=grad_diff,
                width_base=runs[0]["width"], width_shuffled=runs[1]["width"], padded_wider=runs[1]["width"] > runs[0]["width"],
                molecules=len(picks), near_tie_molecules=ties, pairs="off-diagonal, d >= 0.5 A in both copies",
                max_squared_distance_A2=float(max(r["d2"].max() for r in runs)))


def pure_2d(cohort):
    """Served outputs with batch.pos present+random vs absent, deterministic kernels (index_add_ order noise otherwise)."""
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        torch.manual_seed(0)
        model = sp.SpectralPathGramNet().cuda().eval()
        scale_heads(model)
        worst, noise = 0.0, 0.0
        gen = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for cpu, _ in cohort.batches(256)[:3]:
                batch = to_device(cpu)
                ref, again = model(batch), model(batch)
                noise = max(noise, float((ref["d2"] - again["d2"]).abs().max()))
                del batch.pos
                absent = model(batch)
                batch.pos = (torch.randn(cpu.pos.shape, generator=gen) * 10).cuda()
                mutated = model(batch)
                worst = max(worst, float((ref["d2"] - absent["d2"]).abs().max()), float((ref["d2"] - mutated["d2"]).abs().max()),
                            float((ref["x"] - mutated["x"]).abs().max()))
    finally:
        torch.use_deterministic_algorithms(previous)
    return dict(mutated_pos_max_abs_diff=worst, repeat_noise_deterministic=noise)


# ------------------------------------------------------------------------------------------------- latency
def latency(dev_cohort, device="cuda"):
    state_before = bench.gpu_state()
    torch.manual_seed(0)
    model = sp.SpectralPathGramNet().to(device).eval()
    scale_heads(model)
    out = dict(gpu=torch.cuda.get_device_name(), gpu_before=state_before, tf32=dict(matmul=bool(torch.backends.cuda.matmul.allow_tf32),
               cudnn=bool(torch.backends.cudnn.allow_tf32)), batch_size=256, cpu_threads_torch=torch.get_num_threads(),
               cpu_count=os.cpu_count(), cuda_graph="not_needed_eager_encoder_below_0.045")
    batches = dev_cohort.batches(256)
    stride = max(1, len(batches) // 50)
    enc, full, staging, nonfinite = [], [], [], 0
    for cpu, rows in batches[::stride]:
        t = time.perf_counter()
        batch = to_device(cpu, device)
        torch.cuda.synchronize()
        staging.append(1000 * (time.perf_counter() - t) / len(rows))
        with torch.no_grad():
            probe = model(batch)
            nonfinite += int(not (torch.isfinite(probe["d2"]).all() and torch.isfinite(probe["x"]).all()))
        enc.append(1000 * bench.forward_time(lambda: model.encode(batch), repeats=7, warmup=3) / len(rows))
        full.append(1000 * bench.forward_time(lambda: model(batch), repeats=7, warmup=3) / len(rows))
    out["encoder_standalone_eager_median_ms_per_mol"] = float(np.median(enc))
    out["dev_median_ms_per_mol"] = float(np.median(full))
    out["dev_p90_ms_per_mol"] = float(np.percentile(full, 90))
    out["dev_batches_timed"] = len(full)
    out["h2d_staging_median_ms_per_mol"] = float(np.median(staging))
    sweep = {}
    for n in (15, 19, 24, 31, 32, 33, 50):
        cpu, source, unique = bench.sweep_batch(dev_cohort, n)
        batch = to_device(cpu, device)
        copies = []
        for _ in range(5):
            t = time.perf_counter()
            to_device(cpu, device)
            torch.cuda.synchronize()
            copies.append(time.perf_counter() - t)
        with torch.no_grad():
            probe = model(batch)
            nonfinite += int(not (torch.isfinite(probe["d2"]).all() and torch.isfinite(probe["x"]).all()))
        sweep[str(n)] = dict(ms_per_mol=1000 * bench.forward_time(lambda: model(batch), repeats=15, warmup=5) / 256, source=source,
                             dev_unique=unique, encoder_ms_per_mol=1000 * bench.forward_time(lambda: model.encode(batch), 15, 5) / 256,
                             h2d_ms_per_mol=1000 * float(np.median(copies)) / 256,
                             route="gpu_eigh" if n <= 32 else "cpu_eigh_copy_back")
        if n > 32:  # hybrid route: A -> CPU, stock CPU eigh, (lambda, U) -> CUDA, timed separately (median of 7)
            matrix = probe["A"].detach()
            parts = dict(a_to_cpu=[], cpu_eigh=[], eigensystem_to_cuda=[])
            for _ in range(7):
                t = time.perf_counter()
                host = matrix.cpu()
                parts["a_to_cpu"].append(time.perf_counter() - t)
                t = time.perf_counter()
                lam, vec = torch.linalg.eigh(host)
                parts["cpu_eigh"].append(time.perf_counter() - t)
                t = time.perf_counter()
                lam.cuda(), vec.cuda()
                torch.cuda.synchronize()
                parts["eigensystem_to_cuda"].append(time.perf_counter() - t)
            sweep[str(n)]["hybrid_route_ms_per_mol"] = {k: 1000 * float(np.median(v)) / 256 for k, v in parts.items()}
    out["sweep_N"] = sweep
    # one full-model forward+backward on the widest (N = 50, CPU-eigh route) batch: gradients must be finite
    big, _, _ = bench.sweep_batch(dev_cohort, 50)
    model.zero_grad()
    wide = model(to_device(big, device), serve=False)
    (wide["d2"] ** 2).sum().backward()
    out["n50_backward_grads_finite"] = bool(all(torch.isfinite(q.grad).all() for q in model.parameters()))
    out["nonfinite_forward_batches"] = nonfinite
    torch.cuda.synchronize()
    time.sleep(3.0)  # nvidia-smi utilisation is a ~1 s window: let our own last kernels leave it before the idle check
    out["gpu_after"] = bench.gpu_state()
    out["valid"] = bool(state_before.get("busy") is False and out["gpu_after"].get("busy") is False)
    return out


def cold_prep(rows=None):
    """Cold CPU graph-prep wall time over the whole 50K dev cohort (collation without prep, then prep alone)."""
    dev = data.load("development", rows=rows)
    from sidecar import Cohort
    plain_make = Cohort.make_batch
    sizes = dev.sizes()
    order = np.random.default_rng(42).permutation(dev.num_rows)
    order = order[np.argsort(sizes[order], kind="stable")]
    t0 = time.perf_counter()
    plain = [plain_make(dev, order[o:o + 256]) for o in range(0, len(order), 256)]
    collate = time.perf_counter() - t0
    t1 = time.perf_counter()
    overflow = 0
    for batch in plain:
        topo_prep.attach(batch)
        overflow += int(batch.execution_layout["topo"]["overflow"].any(1).sum())
    prep = time.perf_counter() - t1
    n = dev.num_rows
    return dict(rows=n, batches=len(plain), collate_seconds=collate, prep_seconds=prep, prep_ms_per_mol=1000 * prep / n,
                extrapolated_500k_prep_seconds=prep * 500_000 / n, extrapolated_500k_collate_seconds=collate * 500_000 / n,
                numpy_threads_note="single-process numpy; no multiprocessing", torch_threads=torch.get_num_threads(),
                overflow_molecules=overflow, overflow_rate=overflow / n)


IMPLEMENTATION_CHOICES = [
    "SiLU after the 96->32 pair stem (blueprint lists the projection only)",
    "affine-free LayerNorm views (no parameters) before the endpoint/Z projections, the path projection and the final atom state",
    "paths of length 2 and 3 share the 4x8 slot channels with length-4 paths (slot k = k-th bond); per-length mean over paths, summed over lengths",
    "ring-L pair channel = both atoms lie in some chordless L-ring (not necessarily the same ring)",
    "path caps per molecule: 384 / 1024 / 3072 ordered paths for length 2 / 3 / 4; overflow drops the whole slot (and longer slots)",
    "loss weights beyond the bucket weights (3,4,2,4,1) and the unproj schedule 0.15->0.05 over 10% of passes: path 0.5, sqdist 0.25, far 0.25, clash 2.0, overlap 1.0",
    "overlap penalty relu(0.8^2 - d^2)^2 on all pairs; clash relu(1.8^2 - d^2)^2 on SPD>=3 with d_true>=2; unproj = per-molecule relative L1 of (A - G_true)",
    "optimizer: AdamW lr 1e-3, wd 0.05, EMA 0.999, clip 1.0, warmup 2, cosine to 1e-6, 50 passes, seed 42 (not specified by the blueprint)",
    "Gate 2A-v2 prereg KILL rules beyond the blueprint hard gates are copied from the Gate 2A prereg (flagged for commander review)",
    "FP32 equivariance tolerance measured on off-diagonal pairs with d >= 0.5 A in both copies (sqrt amplifies float noise as dd2/2d near d = 0)",
    "served distance sqrt(d2 + 1e-8) in losses: finite at 0 but derivative ~5e3 wrt d2 there; smoke grad norms 12-65 vs clip 1.0, so clipping is always active",
    "graph prep runs once per cohort at collation (numpy, single process) and ships compact int16 path lists; dense 32-channel features are built on the GPU",
    "no CUDA graph: eager encoder 0.0287 ms/mol < 0.045 limit and the full eager forward is already below the 0.0598 stretch target",
]


def smoke_section(directory, probe=False):
    """Smoke / probe numbers computed from the run's own logs (no hand-typed values)."""
    log = Path(directory) / "train_log.jsonl"
    if not log.is_file():
        return dict(status="missing", directory=str(directory))
    logs = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    last = logs[-1]
    batches = -(-last["graphs"] // 256)
    per_batch = last["train_seconds"] / batches
    section = dict(directory=str(directory), passes=len(logs), rows_train=last["graphs"], steady_ms_per_batch=1000 * per_batch,
                   extrapolated_500k_seconds_per_pass=per_batch * 1954, extrapolated_50_pass_hours=(per_batch * 1954 + 1.0) * 50 / 3600,
                   vram_peak_gb=last["vram_peak_gb"], rss_gb=last["rss_gb"],
                   train_dist=[l["train_dist"] for l in logs], train_clash=[l["train_clash"] for l in logs], train_unproj=[l["train_unproj"] for l in logs],
                   dev20_mae_spd1=[l["dev20_mae_spd1"] for l in logs], dev20_mae_spd4=[l["dev20_mae_spd4"] for l in logs],
                   dev20_overlap_mol_rate=[l["dev20_overlap_lt0.3_mol_rate"] for l in logs],
                   nan_inf=not all(np.isfinite([l["train_dist"], l["grad_norm"]]).all() for l in logs),
                   grad_norm=[l["grad_norm"] for l in logs], gamma_exceed_count=logs[-1].get("dev20_gamma_exceed_count"))
    result = Path(directory) / "gate2a_v2.json"
    if not probe and result.is_file():
        g = json.loads(result.read_text(encoding="utf-8"))
        section.update(evaluator_end_to_end_ran=True, evaluator_verdict_untrained_not_a_result=g["verdict"],
                       zero_shot_m2_meV_untrained=g["zero_shot_m2"]["gap_mae_meV"], evaluator_latency_valid=g["latency"].get("valid"),
                       evaluator_dev_median_ms=g["latency"].get("dev_median_ms_per_mol"), mutated_pos_max_abs_diff=g["mutated_pos_max_abs_diff"])
    return section


def train_load_check():
    """Build all 500K-train batches (what Step B does at startup) and report RSS, wall time and path-overflow rate."""
    import psutil
    t = time.perf_counter()
    train = data.load("train")
    loaded = time.perf_counter() - t
    t = time.perf_counter()
    batches = train.batches(256, 42)
    built = time.perf_counter() - t
    overflow = sum(int(b.execution_layout["topo"]["overflow"].any(1).sum()) for b, _ in batches)
    out = dict(rows=train.num_rows, batches=len(batches), cohort_load_seconds=loaded, collate_and_prep_seconds=built,
               rss_gb=psutil.Process().memory_info().rss / 1e9, overflow_molecules=overflow, overflow_rate=overflow / train.num_rows)
    del batches, train
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "step_a_report.json")
    ap.add_argument("--dev-rows", type=int, default=None, help="debug only: first N dev rows")
    ap.add_argument("--skip-latency", action="store_true")
    ap.add_argument("--smoke-dir", type=Path, default=ARTIFACTS / "smoke", help="finished 2-pass smoke run (train_log.jsonl, gate2a_v2.json)")
    ap.add_argument("--probe-dir", type=Path, default=ARTIFACTS / "conv", help="optional short convergence probe (train_log.jsonl)")
    ap.add_argument("--train-load-check", action="store_true", help="build all 500K-train batches and report RSS / wall time / overflow rate")
    args = ap.parse_args(argv)
    sp.strict_fp32()
    report = dict(format="molgap-step-a-report-v1", date=time.strftime("%Y-%m-%d %H:%M:%S"), torch=torch.__version__,
                  data=dict(role="development rows [500000, 550000) only; no protected role read"))
    model = sp.SpectralPathGramNet()
    params = sp.parameter_count(model)
    report["params"] = dict(count=params, blueprint=sp.PARAM_TARGET, exact_match=params == sp.PARAM_TARGET, kill_limit=KILL_PARAMS)
    spectral_report, spectral_ok = spectral_suite()
    report["spectral"] = dict(results=spectral_report, passed=spectral_ok)
    dev = data.load("development", rows=args.dev_rows)
    eq = dict(fp64_cpu=equivariance(dev, torch.float64, "cpu"), fp32_gpu=equivariance(dev, torch.float32, "cuda"))
    eq["passed"] = bool(eq["fp64_cpu"]["max_abs_distance_diff_A"] <= 1e-5 and eq["fp32_gpu"]["max_abs_distance_diff_A"] <= 1e-4
                       and eq["fp64_cpu"]["param_grad_max_rel_diff"] < 1e-6 and eq["fp64_cpu"]["padded_wider"] and eq["fp32_gpu"]["padded_wider"]
                       and len(eq["fp64_cpu"]["near_tie_molecules"]) == 3)
    report["equivariance"] = eq
    report["pure_2d"] = pure_2d(dev)
    report["pure_2d"]["passed"] = report["pure_2d"]["mutated_pos_max_abs_diff"] == 0.0
    report["cold_prep"] = cold_prep(args.dev_rows)
    kills = []
    if params > KILL_PARAMS:
        kills.append("params_gt_2.2M")
    if not spectral_ok:
        kills.append("spectral_gradcheck_or_stress_failed")
    if not eq["passed"]:
        kills.append("permutation_equivariance_failed")
    if not report["pure_2d"]["passed"]:
        kills.append("mutated_pos_not_zero")
    if not args.skip_latency:
        lat = latency(dev)
        report["latency"] = lat
        lat["verdict_inputs"] = dict(dev_median_ms=lat["dev_median_ms_per_mol"], n50_ms=lat["sweep_N"]["50"]["ms_per_mol"],
                                     stretch_dev_ms=STRETCH_DEV_MS, stretch_n50_ms=STRETCH_N50_MS,
                                     gate2a_dev_ms=GATE2A_DEV_MS, gate2a_n50_ms=GATE2A_N50_MS)
        if not lat["valid"]:
            kills.append("latency_invalid_gpu_busy")
        if lat["nonfinite_forward_batches"] or not lat["n50_backward_grads_finite"]:
            kills.append("nan_inf_in_dev_or_sweep_forward_or_n50_backward")
        if lat["dev_median_ms_per_mol"] > KILL_DEV_MS:
            kills.append("dev_median_gt_0.080ms")
        if lat["sweep_N"]["50"]["ms_per_mol"] > KILL_N50_MS:
            kills.append("n50_gt_1.00ms")
    report["smoke"] = smoke_section(args.smoke_dir)
    report["convergence_probe"] = smoke_section(args.probe_dir, probe=True)
    if args.train_load_check:
        report["train_cohort_load"] = train_load_check()
    if report["smoke"].get("nan_inf"):
        kills.append("nan_inf_in_smoke")
    report["nan_inf_seen"] = any(k.startswith("nan_inf") for k in kills)
    report["implementation_choices"] = IMPLEMENTATION_CHOICES
    report["provenance"] = "uncommitted tree on top of 1739b0e89; the commander must set source_commit in prospective/trajectory.json after committing"
    report["verdict"] = "KILL" if kills else "PASS"
    report["kill_reasons"] = kills
    args.out.write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / "step_a_report.json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("params", "verdict", "kill_reasons")}, default=float))
    return 0 if not kills else 1


if __name__ == "__main__":
    sys.exit(main())
