"""ACC-1 step 1: per-member 2D predictions on selection rows [600000,650000) and dev rows [500000,550000).

  $env:CUDA_VISIBLE_DEVICES='-1'   # CPU runs; '' does NOT hide the GPU on Windows
  python predict_members.py --members members.json --only all --rows both --device cpu --check-dev [--limit 256]

Pure 2D: only MODEL_FIELDS reach the model. No pos, no DFT sidecar, no tail rows, no official valid.
Output: <out>/<member>/<rows>.npz (source_idx, pred_eV, truth_eV) + <rows>.meta.json. Resumable.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import acc1_common as C


def atomic_json(path, payload):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def valid_npz(path, rowset, n):
    if not Path(path).exists():
        return False
    try:
        z = np.load(path)
        start = C.ALLOWED[rowset][0]
        return (len(z["pred_eV"]) == n and np.isfinite(z["pred_eV"]).all() and np.isfinite(z["truth_eV"]).all()
                and np.array_equal(z["source_idx"], np.arange(start, start + n)))
    except Exception:
        return False


def ram_guard(minimum_gb):
    import psutil
    free = psutil.virtual_memory().available / 2 ** 30
    if free < minimum_gb:
        raise MemoryError(f"free RAM {free:.1f} GB < --min-free-ram-gb {minimum_gb}")
    return free


def pick(members, only):
    usable = [m for m in members if not m.get("secondary") and "front" in m]
    if only == ["all"]:
        return usable
    names = {m["name"]: m for m in usable}
    missing = [n for n in only if n not in names]
    if missing:
        raise SystemExit(f"unknown or secondary member(s): {missing}")
    return [names[n] for n in only]


def build(member, device):
    front = C.load_front(member["front"]["ckpt"], device, member["front"]["arch"])
    back, mean, std = C.load_back(member["back"]["ckpts"], device)
    return front, back, mean, std


def run_rows(member, parts, shard, batches, device):
    import torch
    from sidecar import pair_index, to_device_pure2d
    front, back, mean, std = parts
    pred = np.full(shard.num_rows, np.nan, dtype=np.float64)
    with torch.no_grad():
        for cpu, rows in batches:
            assert "pos" not in cpu, "pos reached the batch"
            batch = to_device_pure2d(cpu, device)
            assert "pos" not in batch, "pos reached the model"
            indices = pair_index(batch, only_valid=False)
            probs = front(batch, *indices)
            gap, _ = back(batch, delta=back.dist_in(probs, batch.execution_layout["mask"], indices))
            pred[rows] = gap.float().cpu().numpy() * std + mean  # float32 maths, as c1_eval.py
    return pred


def reference_errors(reference, n):
    """Recorded per-row |error| (eV) in dev order: a scores/*.npy name, or {file, key} of a dev_predictions.npz."""
    if isinstance(reference, str):
        return np.load(Path(C.RECORDED) / reference)[:n]
    z = np.load(reference["file"])
    assert np.array_equal(z["source_idx"][:n], np.arange(500_000, 500_000 + n))
    return np.abs(z[reference["key"]].astype(np.float64)[:n] - z["truth_eV"].astype(np.float64)[:n])


def run_family(member, rowset, args, out_dir):
    """One subprocess per member and row set (its own module namespace). Returns (pred, extras)."""
    import subprocess
    tmp = out_dir / f"{rowset}.family.tmp.npz"
    cmd = [sys.executable, str(C.HERE / "family_runner.py"), "--family", member["family"], "--member", member["name"],
           "--members", args.members, "--rows", rowset, "--device", args.device, "--batch", str(args.batch),
           "--threads", str(args.threads), "--max-vram-gb", str(args.max_vram_gb), "--out-npz", str(tmp)]
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    done = subprocess.run(cmd, cwd=str(C.HERE))
    if done.returncode:
        raise RuntimeError(f"{member['name']} {rowset}: family runner failed ({done.returncode})")
    with np.load(tmp) as z:
        extras = dict(seconds=float(z["seconds"]), load_seconds=float(z["load_seconds"]), peak_vram_gb=float(z["peak_vram_gb"]),
                      code=json.loads(str(z["code_json"])), flags=json.loads(str(z["flags_json"])), params=int(z["params"]))
        pred = z["pred"].astype(np.float64)
    tmp.unlink()
    return pred, extras


def check_dev(member, out, merged):
    """Compare new dev predictions with the recorded per-row absolute errors (reference members only)."""
    z = np.load(Path(out) / member["name"] / "dev.npz")
    new = np.abs(z["pred_eV"] - z["truth_eV"])
    n = len(new)
    entry = dict(n=n, finite=bool(np.isfinite(new).all()), reference=member.get("reference"))
    if member.get("reference"):
        ref = reference_errors(member["reference"], n)
        entry.update(new_mae_meV=float(new.mean() * 1000), ref_mae_meV=float(ref.mean() * 1000),
                     delta_mae_meV=float((new.mean() - ref.mean()) * 1000),
                     max_abs_diff_eV=float(np.abs(new - ref).max()), mean_abs_diff_eV=float(np.abs(new - ref).mean()))
        entry["passed"] = bool(entry["finite"] and abs(entry["delta_mae_meV"]) <= 0.05)
    else:
        entry.update(new_mae_meV=float(new.mean() * 1000), passed=None if entry["finite"] else False,
                     flag="no reference")
    merged[member["name"]] = entry
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--members", default=str(C.HERE / "members.json"))
    parser.add_argument("--only", nargs="+", default=["all"])
    parser.add_argument("--rows", choices=("sel", "dev", "both"), default="both")
    parser.add_argument("--limit", type=int, default=None, help="smoke: first N rows of each shard")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--max-vram-gb", type=float, default=6.0)
    parser.add_argument("--min-free-ram-gb", type=float, default=4.0)
    parser.add_argument("--threads", type=int, default=6, help="CPU threads (keeps the PC usable)")
    parser.add_argument("--check-dev", action="store_true")
    parser.add_argument("--load-only", action="store_true", help="build every member strictly, no data, no forward")
    args = parser.parse_args()

    import torch
    torch.set_num_threads(args.threads)
    C.guard_cpu(args.device)
    if args.device == "cuda":
        assert torch.cuda.is_available(), "cuda requested but not available"
        total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.max_vram_gb / total))
    # c1_eval.py / c1_soup.py set no TF32 flag: matmul stays full fp32 (torch default), cudnn default (no convs here).
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    out = args.out or (C.DEFAULT_OUT if args.limit is None else C.DEFAULT_OUT.with_name("preds_smoke"))
    out.mkdir(parents=True, exist_ok=True)
    if args.limit is None and args.out is not None and "smoke" in str(out):
        raise SystemExit("a full run must not write into a smoke folder")
    members = pick(json.loads(Path(args.members).read_text(encoding="utf-8"))["members"], args.only)
    first = ["soup@fine", "c1@fine"]  # the reference members run first; a failed full-dev check aborts the whole run
    members.sort(key=lambda m: first.index(m["name"]) if m["name"] in first else len(first))

    if args.load_only:
        report = {}
        for m in members:
            try:
                if m.get("family"):
                    import subprocess
                    done = subprocess.run([sys.executable, str(C.HERE / "family_runner.py"), "--family", m["family"], "--member", m["name"],
                                           "--members", args.members, "--device", args.device, "--load-only"], cwd=str(C.HERE),
                                          capture_output=True, text=True)
                    if done.returncode:
                        raise RuntimeError(done.stderr[-400:])
                    report[m["name"]] = dict(ok=True, **json.loads(done.stdout.split("LOADED ")[-1]))
                    print(m["name"], report[m["name"]], flush=True)
                    continue
                front, back, *_ = build(m, args.device)
                report[m["name"]] = dict(ok=True, arch=front.arch, front_params=sum(p.numel() for p in front.model.parameters()),
                                         back_params=sum(p.numel() for p in back.parameters()))
            except Exception as error:  # report, do not hide
                report[m["name"]] = dict(ok=False, error=repr(error)[:400])
            print(m["name"], report[m["name"]], flush=True)
        atomic_json(out / "load_check.json", report)
        return 0 if all(r["ok"] for r in report.values()) else 1

    rowsets = ["dev", "sel"] if args.rows == "both" else [args.rows]
    n = args.limit or C.SHARD_ROWS
    shards, batches = {}, {}
    for rs in rowsets:
        t = time.time()
        shards[rs] = C.TopologyShard(rs, limit=args.limit)
        batches[rs] = shards[rs].batches(args.batch)
        print(f"{rs}: {shards[rs].path.name} sha256 {shards[rs].sha256[:12]} rows {n} batches {len(batches[rs])} "
              f"({time.time() - t:.1f}s)", flush=True)
    checks_path = out / "checks.json"
    merged = json.loads(checks_path.read_text(encoding="utf-8")) if checks_path.exists() else {}
    status = 0
    for m in members:
        free = ram_guard(args.min_free_ram_gb)
        todo = [rs for rs in rowsets if not valid_npz(out / m["name"] / f"{rs}.npz", rs, n)]
        parts, load_seconds = None, None
        if todo and not m.get("family"):
            t = time.time()
            parts = build(m, args.device)
            load_seconds = time.time() - t
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
        for rs in todo:
            shard = shards[rs]
            t = time.time()
            folder = out / m["name"]
            folder.mkdir(parents=True, exist_ok=True)
            if m.get("family"):
                pred, extra = run_family(m, rs, args, folder)
                seconds, load_seconds = extra["seconds"], extra["load_seconds"]
            else:
                extra = {}
                pred = run_rows(m, parts, shard, batches[rs], args.device)
                seconds = time.time() - t
            if not np.isfinite(pred).all():
                raise ValueError(f"{m['name']} {rs}: non-finite predictions")
            peak = (extra.get("peak_vram_gb") if m.get("family") else torch.cuda.max_memory_allocated() / 2 ** 30) \
                if args.device == "cuda" else None
            if peak is not None and peak > args.max_vram_gb:
                raise MemoryError(f"{m['name']}: peak VRAM {peak:.2f} GB > {args.max_vram_gb}")
            tmp = folder / f"{rs}.tmp.npz"
            np.savez(tmp, source_idx=shard.source_idx[:n], pred_eV=pred, truth_eV=shard.labels[:n].astype(np.float64))
            os.replace(tmp, folder / f"{rs}.npz")
            import molgap
            code = extra.get("code") or C.code_manifest()  # after the first build: every imported source file is loaded by now
            atomic_json(folder / f"{rs}.meta.json", dict(
                member=m["name"], rows=rs, n=n, limit=args.limit, device=args.device, seconds=seconds,
                seconds_per_256=seconds / n * 256, load_seconds=load_seconds, torch=torch.__version__,
                threads=args.threads, peak_vram_gb=peak, free_ram_gb_before=free,
                front_sha256=m["front"]["sha256"], back_sha256=m["back"]["sha256"], front_arch=m["front"]["arch"],
                source_file=str(shard.path), source_sha256=shard.sha256, molgap=str(Path(molgap.__file__).resolve()),
                code=code, family=m.get("family"), family_flags=extra.get("flags"), params=extra.get("params")))
            print(f"{m['name']:22s} {rs}: n={n} {seconds:7.1f}s ({seconds / n * 256:.2f}s/256 rows) "
                  f"MAE {np.abs(pred - shard.labels[:n]).mean() * 1000:.3f} meV", flush=True)
        if args.check_dev and "dev" in rowsets and valid_npz(out / m["name"] / "dev.npz", "dev", n):
            entry = check_dev(m, out, merged)
            atomic_json(checks_path, merged)
            print(f"{m['name']:22s} check: {entry}", flush=True)
            status |= entry.get("passed") is False
            if m["name"] in first and entry.get("passed") is False and n == C.SHARD_ROWS:
                print(f"ABORT: {m['name']} failed the full-dev reproduction check; the reference members must pass first.", flush=True)
                return 3
        del parts
    return int(status)


if __name__ == "__main__":
    sys.exit(main())
