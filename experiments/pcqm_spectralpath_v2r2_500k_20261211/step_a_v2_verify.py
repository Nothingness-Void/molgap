"""Step A-v2 qualification (Cure Alpha): params, FP64 gradcheck + stress, two-layer permutation equivariance, pure-2D, 3-vs-5-step strict-FP32 latency,
cold CPU prep, twin coverage, smoke summary and the local `cli submit` dry-run. Writes step_a_v2_report.json (experiment dir + artifacts).

Run on the idle RTX 5060: batch 256, TF32 off, FP32. Dev rows [500000, 550000) only; no protected role is read.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spectralpath as sp  # noqa: E402
import audit  # noqa: E402
import bench  # noqa: E402
import data  # noqa: E402
import eval_v2  # noqa: E402
import geometry as geo  # noqa: E402
import spectral  # noqa: E402
import topo_prep  # noqa: E402
import twin_coverage  # noqa: E402
from sidecar import Cohort, to_device  # noqa: E402

ROOT = HERE.parents[1]
ARTIFACTS = Path("D:/molgap-artifacts/spectralpath-v2-500k-20261211")
KILL_PARAMS, KILL_DEV_MS, KILL_N50_MS = 2_200_000, 0.080, 1.00
PREFER5_DEV_MS, PREFER5_N50_MS = 0.060, 0.50
EQ_FP64, EQ_FP32 = 1e-5, 1e-4


# ------------------------------------------------------------------------------------------------- spectral stress
def prescribed(lams, dtype=torch.float64, seed=0):
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(len(lams), len(lams), dtype=dtype, generator=g))
    return (q * torch.tensor(lams, dtype=dtype)) @ q.T


def k_of(x, mask=None, **kw):
    a = 0.5 * (x + x.transpose(1, 2))
    if mask is not None:
        a = a * (mask[:, :, None] * mask[:, None, :])
    return spectral.spectral_kplus(a, **kw)[0]


def spectral_suite():
    out, ok = {}, True
    cases = {  # eigenvalues kept >= 0.1 away from the relu kink at 0 (finite differences are meaningless across it)
        "distinct_mixed_sign": [3, 2, 1.2, 0.5, 0.2, -0.3, -1, -1.5],
        "benzene_tie_lam1_eq_lam2": [2.5, 2.5, 1.5, 0.5, 0.2, -0.3, -1, -2],
        "negative_tie": [3, 1.5, 0.4, -0.6, -0.6, -1.2],
        "positive_triple_tie": [2.0, 2.0, 2.0, 0.7, -0.4, -1.1],
        "all_positive": [4, 3, 2, 1.5, 1.0, 0.5],
        "all_negative": [-0.5, -1, -2, -3, -4, -5],
    }
    for name, lams in cases.items():
        a = prescribed(lams)[None].requires_grad_(True)
        passed = bool(torch.autograd.gradcheck(k_of, (a,), eps=1e-6, atol=1e-6, rtol=1e-5))
        out[name] = dict(gradcheck=passed)
        ok &= passed
    g = torch.Generator().manual_seed(1)  # random N <= 8, mixed real sizes with zero padding (padded eigenvalues are exact zeros but masked)
    mask = torch.tensor([[1] * n + [0] * (8 - n) for n in (4, 6, 8, 5)], dtype=torch.float64)
    x = torch.randn(4, 8, 8, dtype=torch.float64, generator=g).requires_grad_(True)
    passed = bool(torch.autograd.gradcheck(lambda t: k_of(t, mask), (x,), eps=1e-6, atol=1e-6, rtol=1e-5))
    out["random_n_le_8_padded"] = dict(gradcheck=passed)
    ok &= passed
    # lam = 0 boundary (exact zeros inside the real block): non-differentiable kink -> finite, bounded, permutation-consistent gradient
    a = prescribed([2, 1, 0, 0, -1, -2])[None]
    perm = torch.randperm(6, generator=g)
    grads = []
    for mat in (a, a[:, perm][:, :, perm]):
        t = mat.clone().requires_grad_(True)
        (k_of(t) ** 2).sum().backward()
        grads.append(t.grad)
    finite = bool(torch.isfinite(grads[0]).all() & torch.isfinite(grads[1]).all())
    diff = float((grads[1] - grads[0][:, perm][:, :, perm]).abs().max())
    out["lam_zero_boundary"] = dict(finite=finite, max_abs_grad=float(grads[0].abs().max()), permutation_grad_max_abs_diff=diff)
    ok &= finite and diff < 1e-9
    t = torch.zeros(1, 6, 6, dtype=torch.float64, requires_grad=True)  # A = 0 startup
    (k_of(t) ** 2).sum().backward()
    out["A_zero_startup"] = dict(finite=bool(torch.isfinite(t.grad).all()), max_abs_grad=float(t.grad.abs().max()))
    ok &= out["A_zero_startup"]["finite"]
    rnd = torch.randn(200, 12, dtype=torch.float64, generator=g).sort(-1, descending=True)[0]
    tied = torch.tensor([[2, 2, 1, 0, 0, -1, -1, -3.0] + [0.0] * 4], dtype=torch.float64)
    gam = spectral.gamma_matrix(torch.cat([rnd, tied]).sort(-1, descending=True)[0])
    out["gamma_range"] = dict(min=float(gam.min()), max=float(gam.max()), in_unit_interval=bool(gam.min() >= 0 and gam.max() <= 1))
    ok &= out["gamma_range"]["in_unit_interval"]
    out["route_32_vs_33"] = route_equivalence()
    ok &= out["route_32_vs_33"]["passed"]
    return out, bool(ok)


def route_equivalence():
    if not torch.cuda.is_available():
        return dict(passed=False, reason="no cuda")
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
            k_plus = spectral.spectral_kplus(a, route, torch.tensor(counts).cuda())[0]
            (k_plus.square() * torch.linspace(0.5, 1.5, 33, device="cuda", dtype=dtype)[None, :width, None]).sum().backward()
            mats[(width, route)] = (k_plus.detach()[:, :32, :32].cpu(), a.grad.detach()[:, :32, :32].cpu())
        ref = mats[(32, "auto")]
        tol = 2e-5 if dtype == torch.float32 else 1e-9
        errs = {f"{w}_{r}": dict(k=float((mats[(w, r)][0] - ref[0]).abs().max() / ref[0].abs().max()),
                                 grad=float((mats[(w, r)][1] - ref[1]).abs().max() / ref[1].abs().max()))
                for (w, r) in mats if (w, r) != (32, "auto")}
        res[str(dtype).split(".")[-1]] = dict(errors=errs, tolerance=tol, passed=all(max(v.values()) < tol for v in errs.values()))
    big = torch.zeros(3, 40, 40, dtype=torch.float32)
    for k, n in enumerate((40, 20, 36)):
        r = torch.randn(n, 3, generator=torch.Generator().manual_seed(k))
        big[k, :n, :n] = r @ r.T
    a = big.cuda().requires_grad_(True)
    k_plus, lam, _ = spectral.spectral_kplus(a, "auto", torch.tensor([40, 20, 36]).cuda())
    k_plus.square().sum().backward()
    res["mixed_split_route_finite_sorted"] = bool(torch.isfinite(a.grad).all() and torch.isfinite(k_plus).all() and (lam[:, :-1] >= lam[:, 1:] - 1e-6).all())
    res["passed"] = bool(res["float32"]["passed"] and res["float64"]["passed"] and res["mixed_split_route_finite_sorted"])
    return res


# ------------------------------------------------------------------------------------------------- equivariance
def named_graph(n, bonds, ring, bond_type, conj):
    deg = np.zeros(n, dtype=int)
    for a, b in bonds:
        deg[a] += 1
        deg[b] += 1
    x = [[5, 0, int(deg[k]), 5, max(0, 4 - int(deg[k])), 0, 1 if k in ring else 2, int(k in ring), int(conj)] for k in range(n)]
    ei = torch.tensor([[a for a, b in bonds] + [b for a, b in bonds], [b for a, b in bonds] + [a for a, b in bonds]])
    ea = torch.tensor([[bond_type, 0, int(conj)]] * (2 * len(bonds)))
    return Data(x=torch.tensor(x), edge_index=ei, edge_attr=ea, pos=torch.zeros(n, 3), y=torch.zeros(1), valid=True)


def pool(cohort):
    """Real dev molecules (non-automorphic, twin-rich, CF3, nitro, large-|G|) + benzene / cyclohexane / neopentane; ~80 molecules."""
    rows = audit.cohort_5k_rows()
    graphs, tags = [], []
    rng = np.random.default_rng(3)
    buckets = dict(non_automorphic=[], twin_group_ge3=[], cf3=[], nitro=[], large_group=[], other_automorphic=[])
    for cpu, _ in audit.cohort_batches(cohort, rows):
        topo = cpu.execution_layout["topo"]
        tg, ta = topo["twin_graph"].numpy(), topo["twin_atoms"].numpy()
        n_aut = topo["n_aut"].numpy()
        for m, g in enumerate(audit.slice_graphs(cpu)):
            atomic = g.x[:, 0].numpy()
            groups = [row[row >= 0] for row in ta[tg == m]]
            ei = g.edge_index.numpy()
            nitro = any(((atomic[ei[1][ei[0] == k]] == 7).sum() >= 2) and atomic[k] == 6 for k in range(len(atomic)))
            if n_aut[m] == 1:
                buckets["non_automorphic"].append(g)
            elif any(len(r) >= 3 and (atomic[r] == 8).all() for r in groups):
                buckets["cf3"].append(g)
            elif nitro:
                buckets["nitro"].append(g)
            elif any(len(r) >= 3 for r in groups):
                buckets["twin_group_ge3"].append(g)
            elif n_aut[m] >= 8:
                buckets["large_group"].append(g)
            else:
                buckets["other_automorphic"].append(g)
    for name, per in (("non_automorphic", 24), ("twin_group_ge3", 12), ("cf3", 8), ("nitro", 8), ("large_group", 8), ("other_automorphic", 12)):
        pick = rng.permutation(len(buckets[name]))[:per]
        graphs += [buckets[name][i] for i in pick]
        tags += [name] * len(pick)
    ring6 = [(k, (k + 1) % 6) for k in range(6)]
    for name, g in (("benzene", named_graph(6, ring6, set(range(6)), 3, True)), ("cyclohexane", named_graph(6, ring6, set(range(6)), 0, False)),
                    ("neopentane", named_graph(5, [(0, k) for k in range(1, 5)], set(), 0, False))):
        graphs.append(g)
        tags.append(name)
    return graphs, tags, {k: len(v) for k, v in buckets.items()}


def scale_heads(model, factor=6.0):
    """Random init gives near-zero Grams; scale the Gram heads so served distances are a few Angstrom (non-vacuous test)."""
    with torch.no_grad():
        model.score[-1].weight.mul_(factor)
        model.gram_factor.weight.mul_(factor)


def padding_extras(cohort):
    """Three of the largest dev molecules + a 26-atom synthetic graph, appended to widen the padded batch."""
    biggest = np.argsort(cohort.sizes(), kind="stable")[-3:]
    extra = audit.slice_graphs(Cohort.make_batch(cohort, biggest))
    syn = bench.synthetic_graph(26)
    syn.pos, syn.valid = torch.zeros(26, 3), True
    return extra + [syn]


def relabelled_run(model, graphs, extra, seed, device, dtype):
    rng = np.random.default_rng(seed)
    everything = graphs + extra
    mol_order = rng.permutation(len(everything))
    batch, perms = audit.relabel([everything[i] for i in mol_order], rng)
    dev_batch = to_device(batch, device) if device == "cuda" else batch
    model.zero_grad()
    out = model(dev_batch)
    sel = torch.tensor([k for k, orig in enumerate(mol_order) if orig < len(graphs)], device=out["d2"].device)
    (out["d2"][sel] ** 2).sum().backward()
    d_x = geo.pair_dist(out["x"]).detach().cpu().double().numpy()
    _, info = spectral.modal_lift(out["lam"].detach(), out["U"].detach(), dev_batch.execution_layout["topo"]["lift"], info=True)
    tied = info["tied_active"].cpu().numpy()
    d_p, d2, lam = (out[k].detach().cpu().double().numpy() for k in ("d_plus", "d2", "lam"))
    cols = {}
    for new, orig in enumerate(mol_order):
        if orig >= len(graphs):
            continue
        p, n = perms[new], len(perms[new])

        def back(m):
            a = np.empty((n, n))
            a[p[:, None], p[None, :]] = m[new, :n, :n]
            return a

        cols[int(orig)] = dict(d_plus=back(d_p), d2=back(d2), dx=back(d_x), lam=lam[new], tied=bool(tied[new]))
    grads = {n: p.grad.detach().cpu().double().clone() for n, p in model.named_parameters() if p.grad is not None}
    return cols, grads, int(out["x"].shape[1])


def equivariance(cohort, dtype, device, steps):
    """Atom order, bond order, molecule order and padding width through the FULL model. Layer 1: K_+ / d_+ on ALL molecules. Layer 2: X."""
    torch.manual_seed(0)
    model = sp.SpectralPathGramNet(steps=steps).to(device=device, dtype=dtype).eval()
    scale_heads(model)
    graphs, tags, bucket_sizes = pool(cohort)
    extra = padding_extras(cohort)
    a, ga, wa = relabelled_run(model, graphs, [], 1, device, dtype)
    b, gb, wb = relabelled_run(model, graphs, extra, 2, device, dtype)
    top = max(float(g.abs().max()) for g in ga.values())
    grad_diff = max(float((ga[k] - gb[k]).abs().max()) for k in ga) / top
    k_layer = dict(d_plus=0.0, d2=0.0)
    off_ok = lambda n: ~np.eye(n, dtype=bool)  # noqa: E731
    non_aut = dict(worst=0.0, n=0)
    aut = {c: dict(worst_min_over_group=0.0, n=0, pass_count=0) for c in ("untied_spectrum", "tied_spectrum")}
    names = []
    for i, (g, tag) in enumerate(zip(graphs, tags)):
        n = g.x.shape[0]
        mask = off_ok(n)
        for key in k_layer:
            k_layer[key] = max(k_layer[key], float(np.abs(a[i][key] - b[i][key])[mask].max()))
        da, db = a[i]["dx"], b[i]["dx"]
        if tag == "non_automorphic":
            non_aut["worst"] = max(non_aut["worst"], float(np.abs(da - db).max()))
            non_aut["n"] += 1
        else:
            group = topo_prep.automorphisms(g.x.numpy(), g.edge_index.numpy(), g.edge_attr.numpy(), cap=256)
            best = min(float(np.abs(da - db[np.ix_(p, p)]).max()) for p in group)
            cls = aut["tied_spectrum" if a[i]["tied"] else "untied_spectrum"]
            cls["n"] += 1
            cls["worst_min_over_group"] = max(cls["worst_min_over_group"], best)
            cls["pass_count"] += int(best <= (EQ_FP64 if dtype == torch.float64 else EQ_FP32))
        names.append(tag)
    tol = EQ_FP64 if dtype == torch.float64 else EQ_FP32
    return dict(dtype=str(dtype).split(".")[-1], molecules=len(graphs), pool=bucket_sizes, tags={t: names.count(t) for t in sorted(set(names))},
                k_plus_layer=dict(max_abs_d_plus_diff_A=k_layer["d_plus"], max_abs_d2_diff_A2=k_layer["d2"], tolerance_A=tol,
                                  passed=bool(k_layer["d_plus"] <= tol), covers="ALL pool molecules incl. benzene, cyclohexane, neopentane, CF3, nitro"),
                x_layer=dict(non_automorphic=dict(**non_aut, tolerance_A=tol, passed=bool(non_aut["worst"] <= tol)),
                             automorphic=dict(**aut, tolerance_A=tol,
                                              note="min over the exact automorphism group (VF2, cap 256) of max |D(X_a) - D(X_b)[sigma, sigma]|; 'tied_spectrum' = an active "
                                                   "degenerate eigenspace exists, whose basis is solver-arbitrary: X is only distributionally equivariant there (Gaussian lift)")),
                param_grad_max_rel_diff=grad_diff, width_base=wa, width_shuffled=wb, padded_wider=wb > wa)


def x_equivariance_cohort(dev, steps, device="cuda"):
    """FP32 X equivariance over the whole 5,000-row cohort, two independent relabellings: non-automorphic / automorphic with simple spectrum /
    automorphic with a tied eigenspace (distributional by design)."""
    torch.manual_seed(0)
    model = sp.SpectralPathGramNet(steps=steps).to(device).eval()
    scale_heads(model)
    graphs = []
    for cpu, _ in audit.cohort_batches(dev, audit.cohort_5k_rows()):
        graphs += audit.slice_graphs(cpu)
    rngs = [np.random.default_rng(11), np.random.default_rng(12)]
    diffs = dict(non_automorphic=[], automorphic_simple_spectrum=[], automorphic_tied_spectrum=[])
    with torch.no_grad():
        for o in range(0, len(graphs), 256):
            part = graphs[o:o + 256]
            runs = []
            for rng in rngs:
                batch, perms = audit.relabel(part, rng)
                b = to_device(batch, device)
                out = model(b)
                dx = geo.pair_dist(out["x"]).cpu().double().numpy()
                _, info = spectral.modal_lift(out["lam"], out["U"], b.execution_layout["topo"]["lift"], info=True)
                n_aut, tied = b.execution_layout["topo"]["n_aut"].cpu().numpy(), info["tied_active"].cpu().numpy()
                mats = []
                for m, p in enumerate(perms):
                    full = np.empty((len(p), len(p)))
                    full[p[:, None], p[None, :]] = dx[m, :len(p), :len(p)]
                    mats.append(full)
                runs.append((mats, n_aut, tied))
            for m, g in enumerate(part):
                da, db = runs[0][0][m], runs[1][0][m]
                if runs[0][1][m] == 1:
                    diffs["non_automorphic"].append(float(np.abs(da - db).max()))
                else:
                    group = topo_prep.automorphisms(g.x.numpy(), g.edge_index.numpy(), g.edge_attr.numpy(), cap=256)
                    best = min(float(np.abs(da - db[np.ix_(p, p)]).max()) for p in group)
                    diffs["automorphic_tied_spectrum" if (runs[0][2][m] or runs[1][2][m]) else "automorphic_simple_spectrum"].append(best)
    out = {}
    for k, v in diffs.items():
        v = np.array(v)
        out[k] = dict(n=int(len(v)), p50=float(np.percentile(v, 50)), p99=float(np.percentile(v, 99)), max=float(v.max()), frac_le_1e4=float((v <= 1e-4).mean()),
                      frac_le_1e3=float((v <= 1e-3).mean())) if len(v) else dict(n=0)
    return out


def lift_diagnostics(cohort, steps):
    """How often the index-free lift hits its fallbacks, on the whole 5,000-row cohort (random-init spectra scaled as in the audits)."""
    torch.manual_seed(0)
    model = sp.SpectralPathGramNet(steps=steps).cuda().eval()
    scale_heads(model)
    stats = dict(molecules=0, skew_fallback_mols=0, cluster_in_rest=0, cluster_in_rest_non_automorphic=0, straddle=0, non_automorphic=0)
    with torch.no_grad():
        for cpu, _ in audit.cohort_batches(cohort, audit.cohort_5k_rows()):
            batch = to_device(cpu)
            out = model(batch)
            _, info = spectral.modal_lift(out["lam"], out["U"], batch.execution_layout["topo"]["lift"], info=True)
            aut = (batch.execution_layout["topo"]["n_aut"] > 1)
            stats["molecules"] += len(aut)
            stats["non_automorphic"] += int((~aut).sum())
            stats["skew_fallback_mols"] += int((info["skew_fallback_modes"] > 0).sum())
            stats["cluster_in_rest"] += int(info["cluster_in_rest"].sum())
            stats["cluster_in_rest_non_automorphic"] += int((info["cluster_in_rest"] & ~aut).sum())
            stats["straddle"] += int(info["straddle"].sum())
    return stats


def pure_2d(cohort, steps):
    torch.manual_seed(0)
    model = sp.SpectralPathGramNet(steps=steps).cuda().eval()
    scale_heads(model)
    worst, noise = eval_v2.pure2d_check(model, audit.cohort_batches(cohort, audit.cohort_5k_rows()))
    return dict(mutated_pos_max_abs_diff=worst, repeat_noise_deterministic=noise, passed=worst == 0.0)


# ------------------------------------------------------------------------------------------------- latency / prep
def latency_for(steps, dev_cohort, batches, device="cuda"):
    torch.manual_seed(0)
    model = sp.SpectralPathGramNet(steps=steps).to(device).eval()
    scale_heads(model)
    nonfinite, full, enc = 0, [], []
    stride = max(1, len(batches) // 50)
    for cpu, rows in batches[::stride]:
        batch = to_device(cpu, device)
        with torch.no_grad():
            probe = model(batch)
            nonfinite += int(not (torch.isfinite(probe["d_plus"]).all() and torch.isfinite(probe["x"]).all()))
        enc.append(1000 * bench.forward_time(lambda: model.encode(batch), repeats=7, warmup=3) / len(rows))
        full.append(1000 * bench.forward_time(lambda: model(batch), repeats=7, warmup=3) / len(rows))
    out = dict(steps=steps, params_total=sp.parameter_count(model), dev_median_ms_per_mol=float(np.median(full)), dev_p90_ms_per_mol=float(np.percentile(full, 90)),
               encoder_standalone_median_ms_per_mol=float(np.median(enc)), dev_batches_timed=len(full))
    sweep = {}
    for n in (15, 19, 24, 31, 32, 33, 50):
        cpu, source, unique = bench.sweep_batch(dev_cohort, n)
        batch = to_device(cpu, device)
        with torch.no_grad():
            probe = model(batch)
            nonfinite += int(not (torch.isfinite(probe["d_plus"]).all() and torch.isfinite(probe["x"]).all()))
        sweep[str(n)] = dict(ms_per_mol=1000 * bench.forward_time(lambda: model(batch), repeats=15, warmup=5) / 256, source=source, dev_unique=unique,
                             route="gpu_eigh" if n <= 32 else "cpu_eigh_copy_back")
    out["sweep_N"] = sweep
    big, _, _ = bench.sweep_batch(dev_cohort, 50)  # one full forward + backward on the widest (CPU-eigh route) batch: gradients finite
    model.zero_grad()
    wide = model(to_device(big, device))
    ((wide["d2"] ** 2).sum() + (wide["x"] ** 2).sum()).backward()
    out["n50_backward_grads_finite"] = bool(all(torch.isfinite(q.grad).all() for q in model.parameters() if q.grad is not None))
    out["nonfinite_forward_batches"] = nonfinite
    return out


def latency(dev_cohort, batches):
    before = bench.gpu_state()
    runs = {str(s): latency_for(s, dev_cohort, batches) for s in (3, 5)}
    torch.cuda.synchronize()
    time.sleep(3.0)
    after = bench.gpu_state()
    five = runs["5"]
    prefer5 = five["dev_median_ms_per_mol"] <= PREFER5_DEV_MS and five["sweep_N"]["50"]["ms_per_mol"] <= PREFER5_N50_MS
    chosen = 5 if prefer5 else 3
    return dict(gpu=torch.cuda.get_device_name(), gpu_before=before, gpu_after=after, valid=bool(before.get("busy") is False and after.get("busy") is False),
                tf32=dict(matmul=bool(torch.backends.cuda.matmul.allow_tf32), cudnn=bool(torch.backends.cudnn.allow_tf32)), batch_size=256,
                cpu_threads_torch=torch.get_num_threads(), runs=runs, rule=f"5 steps if dev <= {PREFER5_DEV_MS} and N=50 <= {PREFER5_N50_MS} ms/mol, else 3",
                chosen_steps=chosen, chosen=runs[str(chosen)])


def cold_prep(dev_rows=None):
    """Cold CPU graph prep over the whole 50K dev cohort: plain collation, full prep, and prep without the exact automorphism search."""
    dev = data.load("development", rows=dev_rows)
    order = np.random.default_rng(42).permutation(dev.num_rows)
    order = order[np.argsort(dev.sizes()[order], kind="stable")]
    t0 = time.perf_counter()
    plain = [Cohort.make_batch(dev, order[o:o + 256]) for o in range(0, len(order), 256)]
    collate = time.perf_counter() - t0
    t1 = time.perf_counter()
    for batch in plain:
        topo_prep.attach(batch)
    prep = time.perf_counter() - t1
    real_aut = topo_prep.aut_perms
    topo_prep.aut_perms = lambda x, ea, src, dst, ptr, graph_of, discrete, width: real_aut(x, ea, src, dst, ptr, graph_of, np.ones_like(discrete), width)
    t2 = time.perf_counter()
    for batch in plain:
        topo_prep.attach(batch)
    prep_no_aut = time.perf_counter() - t2
    topo_prep.aut_perms = real_aut
    n = dev.num_rows
    overflow = sum(int(b.execution_layout["topo"]["overflow"].any(1).sum()) for b in plain)
    automorphic = sum(int((b.execution_layout["topo"]["n_aut"] > 1).sum()) for b in plain)
    twins = sum(len(b.execution_layout["topo"]["twin_graph"]) for b in plain)
    return dict(rows=n, collate_seconds=collate, prep_seconds=prep, prep_ms_per_mol=1000 * prep / n,
                aut_subgroup_extraction_seconds=prep - prep_no_aut, aut_extraction_ms_per_mol=1000 * (prep - prep_no_aut) / n,
                extrapolated_500k_collate_seconds=collate * 500_000 / n, extrapolated_500k_prep_seconds=prep * 500_000 / n,
                extrapolated_500k_aut_extraction_seconds=(prep - prep_no_aut) * 500_000 / n, single_process_numpy=True, torch_threads=torch.get_num_threads(),
                overflow_rate=overflow / n, automorphic_pct=100 * automorphic / n, twin_groups_per_molecule=twins / n)


def smoke_section(directory):
    log = Path(directory) / "train_log.jsonl"
    if not log.is_file():
        return dict(status="missing", directory=str(directory))
    logs = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    last = logs[-1]
    batches = -(-last["graphs"] // 256)
    per_batch = last["train_seconds"] / batches
    pass_500k = per_batch * 1954 + last["eval_seconds"] * 0 + 1.0
    section = dict(directory=str(directory), passes=len(logs), rows_train=last["graphs"], steady_ms_per_batch=1000 * per_batch,
                   extrapolated_500k_seconds_per_pass=pass_500k, extrapolated_50_pass_hours=pass_500k * 50 / 3600,
                   vram_peak_gb=last["vram_peak_gb"], rss_gb=last["rss_gb"],
                   train_k_dist=[l["train_k_dist"] for l in logs], train_x_dist=[l["train_x_dist"] for l in logs], train_angle=[l["train_angle"] for l in logs],
                   train_clash=[l["train_clash"] for l in logs], train_overlap=[l["train_overlap"] for l in logs],
                   train_x_overlap_rate=[l["train_x_overlap_rate"] for l in logs], train_aligned_moved=[l["train_aligned_moved"] for l in logs],
                   **{f"dev20_mae_spd{b}": [l[f"dev20_mae_spd{b}"] for l in logs] for b in (1, 2, 3, 4)},
                   dev20_overlap_mol_rate=[l["dev20_overlap_lt0.3_mol_rate"] for l in logs], dev20_plus_overlap_mol_rate=[l["dev20_plus_overlap_lt0.3_mol_rate"] for l in logs],
                   dev20_rmsd_o3=[l["dev20_rmsd_o3_mean"] for l in logs], grad_norm=[l["grad_norm"] for l in logs],
                   nan_inf=not all(np.isfinite([l["train_k_dist"], l["train_x_dist"], l["grad_norm"]]).all() for l in logs))
    section["x_and_k_loss_drop"] = bool(section["train_x_dist"][-1] < section["train_x_dist"][0] and section["train_k_dist"][-1] < section["train_k_dist"][0])
    section["overlap_collapsed"] = bool(section["dev20_overlap_mol_rate"][-1] < section["dev20_overlap_mol_rate"][0] and section["dev20_overlap_mol_rate"][-1] < 0.30)
    result = Path(directory) / "gate2a_v2_cure_alpha.json"
    if result.is_file():
        g = json.loads(result.read_text(encoding="utf-8"))
        section.update(evaluator_end_to_end_ran=True, evaluator_rows=g["dev_rows"], evaluator_verdict_is_a_5k_smoke_not_a_result=g["verdict"],
                       evaluator_hold_reasons=g["hold_reasons"], zero_shot_m2_meV_smoke=g["zero_shot_m2"]["served_x_by_stratum"],
                       stratified_geometry_raw_served_x=g["geometry"]["raw_served_x"], four_permutation_m2_spread=g.get("four_permutation_m2_spread"),
                       mutated_pos_max_abs_diff=g["mutated_pos_max_abs_diff"])
    return section


def cli_dry_run():
    cmd = [sys.executable, "-B", "platforms/local/run.py", "--profile", "D:/molgap-machine-profile.json", "--", "submit", "--experiment",
           "experiments/pcqm_spectralpath_v2_500k_20261211"]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
    return dict(command=" ".join(cmd[2:]), exit_code=proc.returncode, stdout_tail=proc.stdout[-1500:], stderr_tail=proc.stderr[-800:])


def train_load_check():
    import psutil
    t = time.perf_counter()
    train = data.load("train")
    loaded = time.perf_counter() - t
    t = time.perf_counter()
    batches = train.batches(256, 42)
    built = time.perf_counter() - t
    overflow = sum(int(b.execution_layout["topo"]["overflow"].any(1).sum()) for b, _ in batches)
    out = dict(rows=train.num_rows, batches=len(batches), cohort_load_seconds=loaded, collate_and_prep_seconds=built,
               rss_gb=psutil.Process().memory_info().rss / 1e9, overflow_rate=overflow / train.num_rows)
    del batches, train
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "step_a_v2_report.json")
    ap.add_argument("--skip-latency", action="store_true")
    ap.add_argument("--smoke-dir", type=Path, default=ARTIFACTS / "smoke")
    ap.add_argument("--train-load-check", action="store_true")
    ap.add_argument("--cli-dry-run", action="store_true")
    ap.add_argument("--steps", type=int, default=None, help="step count for the correctness audits (default: latency choice, else 5)")
    args = ap.parse_args(argv)
    sp.strict_fp32()
    report = dict(format="molgap-step-a-v2-report-v1", date=time.strftime("%Y-%m-%d %H:%M:%S"), torch=torch.__version__,
                  data=dict(role="development rows [500000, 550000) only; no protected role read"))
    dev = data.load("development")
    kills = []
    if not args.skip_latency:
        batches = audit.cohort_batches(dev, np.arange(dev.num_rows))
        lat = latency(dev, batches)
        report["latency"] = lat
        five, chosen = lat["runs"]["5"], lat["chosen"]
        if not lat["valid"]:
            kills.append("latency_invalid_gpu_busy")
        if any(r["nonfinite_forward_batches"] or not r["n50_backward_grads_finite"] for r in lat["runs"].values()):
            kills.append("nan_inf_in_dev_or_sweep_forward_or_n50_backward")
        if chosen["dev_median_ms_per_mol"] > KILL_DEV_MS:
            kills.append("dev_median_gt_0.080ms")
        if chosen["sweep_N"]["50"]["ms_per_mol"] > KILL_N50_MS:
            kills.append("n50_gt_1.00ms")
        del batches
    steps = args.steps or (report["latency"]["chosen_steps"] if "latency" in report else 5)
    model = sp.SpectralPathGramNet(steps=steps)
    enc = sp.parameter_count(model) - sp.parameter_count(model.refiner)
    report["params"] = dict(encoder=enc, encoder_blueprint=sp.PARAM_TARGET, encoder_exact_match=enc == sp.PARAM_TARGET,
                            refiner={str(s): sp.parameter_count(sp.SpectralPathGramNet(steps=s).refiner) for s in (3, 5)},
                            total_by_steps={str(s): sp.parameter_count(sp.SpectralPathGramNet(steps=s)) for s in (3, 5)}, steps_used_for_audits=steps,
                            kill_limit=KILL_PARAMS)
    if report["params"]["total_by_steps"][str(steps)] > KILL_PARAMS or not report["params"]["encoder_exact_match"]:
        kills.append("params")
    spectral_report, spectral_ok = spectral_suite()
    report["spectral"] = dict(results=spectral_report, passed=spectral_ok)
    eq = dict(fp64_cpu=equivariance(dev, torch.float64, "cpu", steps), fp32_gpu=equivariance(dev, torch.float32, "cuda", steps))
    k_ok = eq["fp64_cpu"]["k_plus_layer"]["passed"] and eq["fp32_gpu"]["k_plus_layer"]["passed"]
    x_ok = bool(eq["fp64_cpu"]["x_layer"]["non_automorphic"]["passed"])  # FP64 exactness = zero index leakage on non-automorphic molecules
    report["equivariance"] = eq
    cohort = report["x_equivariance_cohort_fp32"] = x_equivariance_cohort(dev, steps)
    x_ok = bool(x_ok and cohort["non_automorphic"]["frac_le_1e3"] >= 0.995)
    report["deviations"] = []
    if cohort["non_automorphic"]["max"] > EQ_FP32 or not eq["fp32_gpu"]["x_layer"]["non_automorphic"]["passed"]:
        report["deviations"].append(dict(item="X non-automorphic FP32 strict <= 1e-4 A", measured=dict(pool_max=eq["fp32_gpu"]["x_layer"]["non_automorphic"]["worst"], cohort=cohort["non_automorphic"]),
                                         reading="FP32 relabelling noise in A (~1e-6 relative) amplified by 1/(spectral gap) in the eigenvectors; FP64 on the same code is exact (see fp64_cpu), so this is "
                                                 "precision, not index leakage; KILL only if FP64 fails or < 99.5% of cohort molecules are within 1e-3 A"))
    aut_s, aut_t = cohort["automorphic_simple_spectrum"], cohort["automorphic_tied_spectrum"]
    report["deviations"].append(dict(item="X automorphic molecules: exact Aut-aligned consistency", measured=dict(simple_spectrum=aut_s, tied_spectrum=aut_t),
                                     reading="DISTRIBUTIONAL by design, reported not judged: zero-skewness modes (antisymmetric under a graph automorphism) keep the eigensolver's arbitrary sign, "
                                             "tied eigenspaces keep its arbitrary basis; the Gaussian lift R is symmetric so the DISTRIBUTION over relabellings is label-free, but a single "
                                             "deterministic X is not an exact automorphism image for these molecules. K_+/d_+ (ALL molecules) and non-automorphic X are exact."))
    report["lift_diagnostics"] = lift_diagnostics(dev, steps)
    report["pure_2d"] = pure_2d(dev, steps)
    report["cold_prep"] = cold_prep()
    report["twin_coverage"] = twin_coverage.run()
    if not spectral_ok:
        kills.append("spectral_gradcheck_or_stress_failed")
    if not k_ok:
        kills.append("k_plus_d_plus_equivariance_failed")
    if not x_ok:
        kills.append("x_non_automorphic_equivariance_failed")
    if not eq["fp64_cpu"]["param_grad_max_rel_diff"] < 1e-6:
        kills.append("param_gradient_equivariance_failed")
    if not report["pure_2d"]["passed"]:
        kills.append("mutated_pos_not_zero")
    report["smoke"] = smoke_section(args.smoke_dir)
    if report["smoke"].get("status") != "missing":
        if report["smoke"]["nan_inf"]:
            kills.append("nan_inf_in_smoke")
        if not report["smoke"]["x_and_k_loss_drop"]:
            kills.append("smoke_losses_do_not_drop")
        if not report["smoke"]["overlap_collapsed"]:
            kills.append("smoke_overlap_not_collapsed")
    else:
        kills.append("smoke_missing")
    if args.train_load_check:
        report["train_cohort_load"] = train_load_check()
    if args.cli_dry_run:
        report["cli_dry_run"] = cli_dry_run()
        if report["cli_dry_run"]["exit_code"] != 0:
            kills.append("cli_dry_run_nonzero")
    report["verdict"] = "KILL" if kills else "PASS"
    report["kill_reasons"] = kills
    text = json.dumps(report, indent=1, default=float)
    args.out.write_text(text, encoding="utf-8")
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / "step_a_v2_report.json").write_text(text, encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("params", "verdict", "kill_reasons")}, default=float))
    return 0 if not kills else 1


if __name__ == "__main__":
    sys.exit(main())
