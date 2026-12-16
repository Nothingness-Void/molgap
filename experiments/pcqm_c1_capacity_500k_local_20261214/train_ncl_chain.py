"""Serial NCL chain: arm J0 (lam 0), arm JN (--lam), member predictions, then the G1/G2 scorer. Rerun the same command to resume.

Exit code: 0 done, 2 paused (a trainer stopped at a pass boundary), anything else is a failure. Arms go to <root>/J0 and <root>/JN,
predictions to <root>/preds, the verdict to <root>/ncl_result.json. Proof flags (--rows, --passes, --dev-rows) pass through.
Replication (only after PASS): --init-seeds 44 45 --seed 44.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ("J0", "JN")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--lam", required=True, type=float, help="NCL weight of arm JN (J0 is always 0)")
    parser.add_argument("--init-seeds", type=int, nargs="+")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--accum", type=int, default=1)
    parser.add_argument("--rows", type=int)
    parser.add_argument("--passes", type=int)
    parser.add_argument("--dev-rows", type=int)
    parser.add_argument("--wall-seconds", type=float, default=0)
    args = parser.parse_args(argv)
    env = dict(os.environ)
    env.setdefault("TGT_VRAM_LIMIT_GB", "7.6")  # watchdog: abort when the whole card is above 7.6 GB; host RAM > 85% is checked too
    py = [sys.executable, "-B"]
    option = lambda flag, value: [] if value is None else [flag, *map(str, value if isinstance(value, list) else [value])]  # noqa: E731
    for arm in ARMS:
        marker = args.root / arm / "completion.json"
        if marker.is_file() and json.loads(marker.read_bytes()).get("status") == "COMPLETE":
            continue
        code = subprocess.call(py + [str(HERE / "train_ncl_pair.py"), "--lam", str(args.lam if arm == "JN" else 0), "--out", str(args.root / arm), "--accum", str(args.accum),
                                     *option("--init-seeds", args.init_seeds), *option("--seed", args.seed), *option("--rows", args.rows),
                                     *option("--passes", args.passes), *option("--dev-rows", args.dev_rows), "--wall-seconds", str(args.wall_seconds)], env=env)
        if code:
            return code
    dev = option("--dev-rows", args.dev_rows)
    if not (args.root / "preds" / "predict_report.json").is_file():
        code = subprocess.call(py + [str(HERE / "c1cap_predict_members.py"), "--out", str(args.root / "preds"), *dev,
                                     *[x for arm in ARMS for x in ("--pair", arm, str(args.root / arm))]], env=env)
        if code:
            return code
    if args.dev_rows:  # proof run: the scorer needs the full dev rows
        return 0
    return subprocess.call(py + [str(HERE / "c1cap_ensemble_score.py"), "--ncl", str(args.root / "preds"), "--out", str(args.root / "ncl_result.json")], env=env)


if __name__ == "__main__":
    raise SystemExit(main())
