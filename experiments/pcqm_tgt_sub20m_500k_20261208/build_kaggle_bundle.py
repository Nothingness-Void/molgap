"""Stage a Dual-T4 Kaggle kernel for one preset (wave1a, wave1b, wave1c, wave2_s3). Never contacts Kaggle.

The fixed 500K topology and the DFT sidecar are account-owned, read-only datasets and are mounted, never rebuilt here.
Stage 3 presets also mount a small checkpoint dataset (`ckpt_manifest.json` + one file per checkpoint) that you create from
retrieved wave-1 outputs. --check-imports builds in a temp dir and only runs the embedded import probe."""
import sub20m_models as sm

import argparse
import base64
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from molgap.distillation import atomic_json_write
from molgap.source_dependencies import discover_source_dependencies
from sidecar import FIXED_SHA

HERE, ROOT, BASELINE = sm.HERE, sm.ROOT, sm.BASELINE
EXPERIMENT = HERE.relative_to(ROOT).as_posix()
M2_SHA = "00165a4ebf9dfad9b41bc61e38769d4bd91c3b24867e9035ab50093829616e68"  # accepted M2_sigma015 final_ema.pt
SIDECAR_SHA = "7de5ad0338b0d8bb45fa7f9c9033bf49bed99b3c6289fba809792612d3242f8f"
SIDECAR_MANIFEST = Path("D:/molgap-artifacts/tgt-neural-dist-500k-20261204/kaggle_stage2/dataset/sidecar_manifest.json")
FILES = [f"{EXPERIMENT}/{n}" for n in ("sub20m_models.py", "amp_engine.py", "train_sub20m.py", "kaggle_runner.py",
                                       "train_config.json", "protocol.md", "trajectory.json")]
FILES += [f"{BASELINE.relative_to(ROOT).as_posix()}/{n}" for n in (
    "sidecar.py", "noise.py", "models.py", "engine.py", "eval_gates.py", "stage2_train.py")]
FILES.append("src/molgap/pcqm_wedge.py")  # fixed-shard loader dependency


def jobs_for(preset, s3_arms):
    stage3 = lambda arm, arms: dict(  # noqa: E731
        mode="stage3_exrbf", arm=arm, front_ckpt=f"{arms[arm]['front']}.pt", back_ckpt=f"{arms[arm]['back']}.pt")
    arms = json.loads((HERE / "train_config.json").read_text())["arms"]
    table = {
        "wave1a": [dict(mode="stage1", arm="A1_bigA_tri"), dict(mode="stage1", arm="A2_bigA_tri_share")],
        "wave1b": [dict(mode="unified", arm="U1_unified_loop"), dict(mode="stage1", arm="S1_smallA")],
        "wave1c": [dict(mode="stage2", arm="S2_bigB"), dict(mode="stage2", arm="S2_bigB_sigma020")],
    }
    if preset == "wave2_s3":
        if len(s3_arms) != 2 or any(arms.get(a, {}).get("kind") != "stage3" for a in s3_arms):
            raise SystemExit("--s3-arms needs two stage3 arms from train_config.json")
        return [stage3(a, arms) for a in s3_arms]
    return table[preset]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def build_archive():
    closure = discover_source_dependencies(ROOT, FILES).source_files
    names = sorted(set(closure) | set(FILES))
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz", compresslevel=9) as bundle:
        for name in names:
            data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
            info = tarfile.TarInfo(name)
            info.size, info.mtime = len(data), 0
            bundle.addfile(info, io.BytesIO(data))
    return buffer.getvalue(), names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", help="new directory for kernel/ and build_receipt.json")
    parser.add_argument("--preset", choices=("wave1a", "wave1b", "wave1c", "wave2_s3"))
    parser.add_argument("--owner", help="Kaggle account that owns the mounted datasets (e.g. kaseichou or nvoid912)")
    parser.add_argument("--s3-arms", nargs=2, default=("S3_A1_M2", "S3_A2_M2"))
    parser.add_argument("--ckpt-dataset", default="molgap-tgt-sub20m-ckpts-500k-v1", help="slug; required by wave2_s3")
    parser.add_argument("--resume-from-kernel", help="owner/slug of the previous kernel whose output holds last_checkpoint.pt files")
    parser.add_argument("--ckpt-manifest", type=Path, help="ckpt_manifest.json of the checkpoint dataset; required by wave2_s3")
    parser.add_argument("--sidecar-manifest", type=Path, default=SIDECAR_MANIFEST)
    parser.add_argument("--allow-dirty", action="store_true", help="dry-run staging from an uncommitted tree")
    parser.add_argument("--check-imports", action="store_true")
    args = parser.parse_args()
    if not args.check_imports and not (args.output and args.preset and args.owner):
        parser.error("output, --preset and --owner are required unless --check-imports")
    if git("status", "--porcelain") and not (args.allow_dirty or args.check_imports):
        raise SystemExit("Commit the experiment before staging; the kernel pins the source commit (or use --allow-dirty)")
    preset, owner = args.preset or "wave1a", args.owner or "OWNER"
    jobs = jobs_for(preset, args.s3_arms)
    sidecar_sha = hashlib.sha256(args.sidecar_manifest.read_bytes()).hexdigest() if args.sidecar_manifest.is_file() else None
    if sidecar_sha != SIDECAR_SHA and not args.check_imports:
        raise SystemExit(f"Sidecar manifest missing or not the accepted one ({SIDECAR_SHA[:8]}): {args.sidecar_manifest}")
    ckpt_sha = None
    if preset == "wave2_s3" and not args.check_imports:
        if not args.ckpt_manifest:
            raise SystemExit("wave2_s3 requires --ckpt-manifest")
        listed = json.loads(args.ckpt_manifest.read_bytes())["checkpoints"]
        needed = {j[k] for j in jobs for k in ("front_ckpt", "back_ckpt") if j.get(k)}
        if needed - listed.keys():
            raise SystemExit(f"Checkpoint manifest lacks {sorted(needed - listed.keys())}")
        if "M2_sigma015.pt" in needed and listed["M2_sigma015.pt"] != M2_SHA:
            raise SystemExit("M2_sigma015.pt in the manifest is not the accepted Stage 2 checkpoint")
        ckpt_sha = hashlib.sha256(args.ckpt_manifest.read_bytes()).hexdigest()
    archive, names = build_archive()
    datasets = [f"{owner}/pcqm4mv2-ogb-fixed-500k-scnet-v1", f"{owner}/molgap-tgt-dft-sidecar-500k-v1"]
    ckpt = f"{owner}/{args.ckpt_dataset}" if preset == "wave2_s3" else None
    release = dict(owner=owner, preset=preset, datasets=datasets + ([ckpt] if ckpt else []), ckpt_dataset=ckpt, jobs=jobs,
                   experiment=EXPERIMENT, payload=base64.b85encode(archive).decode("ascii"),
                   archive_sha256=hashlib.sha256(archive).hexdigest(), source_commit=git("rev-parse", "HEAD"),
                   source_dirty=bool(git("status", "--porcelain")), fixed_manifest_sha256=FIXED_SHA,
                   sidecar_manifest_sha256=sidecar_sha, ckpt_manifest_sha256=ckpt_sha, m2_sha256=M2_SHA, seed=42)
    kernel = (HERE / "kaggle_runner.py").read_bytes().replace(b"\r\n", b"\n") + \
        f"\n\nRELEASE = {release!r}\n\nif __name__ == '__main__':\n    run()\n".encode()
    compile(kernel, "kernel.py", "exec")
    with tempfile.TemporaryDirectory(prefix="sub20m-kernel-") as temporary:
        probe_path = Path(temporary) / "kernel.py"
        probe_path.write_bytes(kernel)
        probe = subprocess.run([sys.executable, "-I", str(probe_path), "--check-imports"], capture_output=True, text=True)
    if probe.returncode:
        raise RuntimeError(f"Embedded source failed its import check:\n{probe.stdout[-800:]}\n{probe.stderr[-2000:]}")
    print(probe.stdout.strip())
    if args.check_imports:
        return
    slug = f"molgap-tgt-sub20m-{preset.replace('_', '-')}-t4x2-500k-s42"
    metadata = dict(id=f"{owner}/{slug}", title=slug, code_file="kernel.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True, dataset_sources=release["datasets"],
                    competition_sources=[], kernel_sources=[args.resume_from_kernel] if args.resume_from_kernel else [],
                    model_sources=[])
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite {args.output}")
    (args.output / "kernel").mkdir(parents=True)
    atomic_json_write(metadata, args.output / "kernel" / "kernel-metadata.json")
    (args.output / "kernel" / "kernel.py").write_bytes(kernel)
    atomic_json_write(dict(status="HELD_FOR_PI", pushed=False, kernel=metadata["id"], preset=preset, jobs=jobs,
                           kernel_py_bytes=len(kernel), kernel_py_sha256=hashlib.sha256(kernel).hexdigest(),
                           archive_sha256=release["archive_sha256"], source_commit=release["source_commit"],
                           sidecar_manifest_sha256=sidecar_sha, ckpt_manifest_sha256=ckpt_sha,
                           source_dirty=release["source_dirty"], embedded_files=names, import_check=probe.stdout.strip(),
                           accelerator="NvidiaTeslaT4", wall_cap_h=11.0), args.output / "build_receipt.json")
    print(json.dumps(json.loads((args.output / "build_receipt.json").read_text()), indent=1)[:1500])


if __name__ == "__main__":
    main()
