"""Dev predictions of one C1 back behind the c1@fine front (pure 2D), through ACC-1's predict_members.py unchanged.

Writes <out>/<name>/dev.npz (source_idx, pred_eV, truth_eV) for dev rows [500000,550000); no other rows are read.
Needs the acc1-20261212 and ceiling-push-20261211 worktrees, which own the loader and the fine front code.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ACC1 = Path("D:/molgap-worktrees/acc1-20261212/experiments/pcqm_acc1_ensemble_20261212")
NAME = "c1prime@fine"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--back", required=True, type=Path, help="C1 back final_ema.pt")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--name", default=NAME)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--limit", type=int, help="check only: first N dev rows")
    args = parser.parse_args(argv)
    members = json.loads((ACC1 / "members.json").read_text(encoding="utf-8"))["members"]
    if any(m["name"] == args.name for m in members):
        raise SystemExit(f"--name {args.name} belongs to a stored ACC-1 member; its predictions must not be replaced")
    member = dict(next(m for m in members if m["name"] == "c1@fine"), name=args.name, reference=None)
    member["back"] = dict(kind="c1", ckpts=[args.back.resolve().as_posix()],
                          sha256=[hashlib.sha256(args.back.read_bytes()).hexdigest()])
    args.out.mkdir(parents=True, exist_ok=True)
    spec = args.out / f"members_{args.name}.json"
    spec.write_text(json.dumps(dict(members=[member]), indent=1), encoding="utf-8")
    (args.out / args.name / "dev.npz").unlink(missing_ok=True)  # predict_members would keep an older file
    command = [sys.executable, "-B", str(ACC1 / "predict_members.py"), "--members", str(spec), "--only", args.name,
               "--rows", "dev", "--device", args.device, "--out", str(args.out), "--threads", "2"]
    command += ["--limit", str(args.limit)] if args.limit else []
    env = dict(os.environ, **({"CUDA_VISIBLE_DEVICES": "-1"} if args.device == "cpu" else {}))
    return subprocess.call(command, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
