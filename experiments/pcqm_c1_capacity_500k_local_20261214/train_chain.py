"""Serial chain: big arm, then control arm, then the paired scorer. Rerun the same command to resume.

Exit code: 0 done, 2 paused (a trainer stopped at a pass boundary), anything else is a failure. Arm outputs go to
<root>/big and <root>/control; the scorer writes <root>/result.json. Proof flags (--rows, --passes, --dev-rows) pass through.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = ("big", "control")


def done(directory):
    marker = directory / "completion.json"
    return marker.is_file() and json.loads(marker.read_bytes()).get("status") == "COMPLETE"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--accum", type=int, default=1)
    parser.add_argument("--seed", type=int, help="pass-through to both arms; default is the recipe seed (42)")
    parser.add_argument("--rows", type=int)
    parser.add_argument("--passes", type=int)
    parser.add_argument("--dev-rows", type=int)
    parser.add_argument("--wall-seconds", type=float, default=0)
    parser.add_argument("--time-steps", action="store_true")
    args = parser.parse_args(argv)
    args.root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.setdefault("TGT_VRAM_LIMIT_GB", "7.6")  # watchdog: abort when the whole card is above 7.6 GB; host RAM > 85% is checked too
    py = [sys.executable, "-B"]
    option = lambda flag, value: [] if value is None else [flag, str(value)]  # noqa: E731
    for shape in ORDER:
        if done(args.root / shape):
            continue
        command = py + [str(HERE / "train_c1_arm.py"), "--shape", shape, "--out", str(args.root / shape), "--accum", str(args.accum),
                        *option("--seed", args.seed), *option("--rows", args.rows), *option("--passes", args.passes), *option("--dev-rows", args.dev_rows),
                        *(["--time-steps"] if args.time_steps else []), "--wall-seconds", str(args.wall_seconds)]
        code = subprocess.call(command, env=env)
        if code:
            return code
    if not (args.root / "result.json").is_file():
        return subprocess.call(py + [str(HERE / "score_c1_capacity.py"), "--root", str(args.root), *option("--seed", args.seed), *option("--dev-rows", args.dev_rows)], env=env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
