"""Train one independent full-scale member: M2' (stage 2) then C1 (stage 3), the registered recipe with a new backbone init seed.

  python train_member.py --config member1.json --gpu A100        # Colab: paths come from the config
  ... --data-root D --output-root O                              # local override
Rerun the same command to resume (the registered trainer checks the run identity). Exit: 0 complete, 2 paused
(--stop-after-pass / --wall-seconds / SIGTERM; the checkpoint is on disk), 3 wrong GPU (never T4), 1 failure.
Markers in <output_root>: completion.json, PAUSED.json, FAILED.json. Stage outputs: stage2_m2/, stage3_c1/.
Smoke only: --rows --batch-size --passes2 --passes3 --sanity-rows (they change the identity, so use a scratch output root).
"""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import tarfile
import time

HERE = Path(__file__).resolve().parent
BUNDLE = HERE / "colab_code.tar.gz"
if BUNDLE.is_file():  # Colab: the code bundle carries molgap and the registered files
    unpacked = Path(os.environ.get("MEMBER_CODE_DIR", "/content/molgap_code"))
    if not unpacked.is_dir():  # extract beside, then rename, so an interrupted extract is never half-used
        part = unpacked.with_name(unpacked.name + ".part")
        with tarfile.open(BUNDLE) as archive:
            archive.extractall(part, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
        part.rename(unpacked)
    sys.path[:0] = [str(unpacked), str(unpacked / "experiments" / HERE.name)]
    HERE = unpacked / "experiments" / HERE.name
else:
    sys.path.insert(0, str(HERE))

import tgt_compat  # noqa: E402
import train_325m_tgt as T  # noqa: E402  (registered trainer, byte for byte)
import torch  # noqa: E402

GPU_TAGS = ("A100", "L4")
STAGES = (("stage2", "stage2_m2"), ("stage3_c1", "stage3_c1"))


def atomic_marker(path, payload):
    path.write_text(json.dumps(payload, indent=1, sort_keys=True), encoding="utf-8")


def check_gpu(tag):
    name = torch.cuda.get_device_name(0)
    if "T4" in name or (tag and tag not in name):
        print(json.dumps({"status": "wrong_gpu", "device": name, "expected": tag or "A100|L4"}), flush=True)
        return None
    return name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gpu", choices=GPU_TAGS, help="expected card; any other card (and any T4) exits 3")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--stop-after-pass", type=int, help="pause stage 2 after this pass (segment boundary)")
    parser.add_argument("--wall-seconds", type=float, help="pause cleanly at the next step boundary after this wall time")
    parser.add_argument("--rows", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--passes2", type=int)
    parser.add_argument("--passes3", type=int)
    parser.add_argument("--sanity-rows", type=int, default=10_000)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_bytes())
    seed = config["backbone_init_seed"]
    if seed == tgt_compat.REGISTERED_INIT_SEED:
        parser.error("A member needs a backbone init seed other than the registered 42")
    data = args.data_root or Path(config["data_root"])
    root = args.output_root or Path(config["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    device = check_gpu(args.gpu)
    if device is None:
        return 3
    (root / "PAUSED.json").unlink(missing_ok=True)
    tgt_compat.install(seed)
    original_train = T.train

    def train_with_init_seed(train_args, cfg, store, stop):
        cfg["backbone_init_seed"] = seed  # enters the run identity, so a resume cannot mix init seeds
        return original_train(train_args, cfg, store, stop)

    T.train = train_with_init_seed
    started = time.perf_counter()
    stage_args = {
        "stage2": ["--passes", args.passes2],
        "stage3_c1": ["--passes", args.passes3],
    }
    common = ["--store", data / config["store"], "--manifest", data / config["manifest"],
              "--sanity-rows", args.sanity_rows]
    for flag, value in (("--rows", args.rows), ("--batch-size", args.batch_size)):
        common += [flag, value] if value is not None else []
    try:
        for stage, directory in STAGES:
            output = root / directory
            output.mkdir(parents=True, exist_ok=True)
            argv_stage = ["--stage", stage, "--output", output, *common]
            if stage_args[stage][1] is not None:
                argv_stage += stage_args[stage]
            if stage == "stage3_c1":
                argv_stage += ["--m1", data / config["m1"], "--m2", root / "stage2_m2" / "final_ema.pt"]
            else:
                if args.stop_after_pass is not None:
                    argv_stage += ["--stop-after-pass", args.stop_after_pass]
            if args.wall_seconds is not None:
                argv_stage += ["--wall-seconds", max(1.0, args.wall_seconds - (time.perf_counter() - started))]
            code = T.main([str(item) for item in argv_stage])
            gc.collect()
            torch.cuda.empty_cache()
            if code != 0:
                atomic_marker(root / "PAUSED.json", {"status": "PAUSED", "stage": stage, "device": device,
                                                     "reason": "segment_limit", "member": config["member"]})
                return code
        manifests = {directory: json.loads((root / directory / "completion_manifest.json").read_bytes())
                     for _, directory in STAGES}
        atomic_marker(root / "completion.json", {
            "status": "COMPLETE", "member": config["member"], "backbone_init_seed": seed, "device": device,
            "stages": {name: {"completed_passes": m["completed_passes"], "artifacts": m["artifacts"]}
                       for name, m in manifests.items()}})
        (root / "PAUSED.json").unlink(missing_ok=True)
        print(json.dumps({"status": "member_complete", "member": config["member"]}), flush=True)
        return 0
    except BaseException as error:  # a failed run is quarantined: the marker says why, nothing is retried here
        atomic_marker(root / "FAILED.json", {"status": "FAILED", "member": config["member"],
                                             "error": f"{type(error).__name__}: {error}"[:500]})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
