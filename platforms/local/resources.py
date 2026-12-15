"""What each platform can run right now: one read-only view; the tools run in parallel and each prints its own table.

  resources.py          local GPU and scheduler, Kaggle quota per account
  resources.py --ims    also IMS through check_queue.py: a LIVE ssh query, up to 45 s (IMS is never contacted otherwise)
  resources.py route --hours H [--resumable] [--gpus N] [--vram-gb G] [--internet]
                        which platforms pass the hard limits in platforms/PLATFORM_FACTS.json

route only rejects, with the reason; it never ranks, the agent decides. A limit the facts file leaves null is listed as
unchecked, not guessed; so is a quota reading that failed. Busy GPUs and queues are shown, not judged.
A new platform adds an entry to the facts file and, if it has a read-only status tool, one line to TOOLS."""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PLATFORMS = Path(__file__).resolve().parents[1]
FACTS = PLATFORMS / "PLATFORM_FACTS.json"
TOOLS = {"local": ["local/gpu_status.py"], "kaggle": ["kaggle/check_quota.py"], "ims": ["ims/check_queue.py"],
         "quota": ["kaggle/check_quota.py", "--json"]}


def ask(name):
    """Run one read-only tool; a failure becomes text, so one broken tool never hides the others."""
    script, *flags = TOOLS[name]
    try:  # a non-zero exit still carries its report (an alarm, one bad account)
        run = subprocess.run([sys.executable, str(PLATFORMS / script), *flags], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=90, check=False)
        return (run.stdout.strip() or f"no output (exit {run.returncode})").encode("ascii", "replace").decode()
    except Exception as error:
        return f"UNKNOWN: {type(error).__name__}"


def best_quota():
    """Most GPU hours left on any Kaggle account, or None when the reading failed."""
    try:
        return max(a["remaining_hours"] for a in json.loads(ask("quota"))["accounts"] if a.get("remaining_hours") is not None)
    except (ValueError, KeyError, TypeError):
        return None


def table(ims):
    names = ["local", "kaggle", *(["ims"] if ims else [])]
    with ThreadPoolExecutor(len(names)) as pool:
        for name, text in zip(names, pool.map(ask, names)):
            print(f"== {name}\n" + "\n".join(text.splitlines()[:14]))
    print("" if ims else "== ims\nnot asked: it is a live ssh query; add --ims")


def route(args):
    best = best_quota()
    for name, f in json.loads(FACTS.read_text(encoding="utf-8"))["platforms"].items():
        cap = f["wall_cap_h"]
        need = min(args.hours, cap) if cap and args.resumable else args.hours
        bad = [f"{f[k]:g} {unit} there, needs {getattr(args, a):g}" for k, a, unit in (("gpus", "gpus", "GPUs"), ("vram_gb", "vram_gb", "GB per GPU"))
               if f[k] is not None and getattr(args, a) > f[k]]
        if cap and args.hours > cap and not args.resumable:
            bad.append(f"one run is capped at {cap:g} h; add --resumable if the job pauses and resumes")
        if args.internet and f["internet"] is False:
            bad.append("no internet on its compute nodes")
        if name == "kaggle" and best is not None and best < need:
            bad.append(f"the best account has {best:.1f} h of quota left, needs {need:g}")
        unchecked = [k for k in ("gpus", "vram_gb", "wall_cap_h", "internet") if f[k] is None] + (["quota"] if name == "kaggle" and best is None else [])
        print(f"{name:8}{'REJECT' if bad else 'OK':7}{f['gpu']}" + "".join(f"; {b}" for b in bad) + (f"  (unchecked: {', '.join(unchecked)})" if unchecked else ""))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ims", action="store_true", help="also ask IMS (live ssh, up to 45 s)")
    verb = parser.add_subparsers(dest="verb").add_parser("route", help="reject platforms that cannot run the experiment")
    verb.add_argument("--hours", type=float, required=True, help="hours of the longest run (one Kaggle run is at most its cap)")
    verb.add_argument("--resumable", action="store_true", help="the job pauses and resumes, so it may be longer than the run cap")
    verb.add_argument("--gpus", type=int, default=1, help="GPUs needed at once (default 1)")
    verb.add_argument("--vram-gb", type=float, default=0, help="memory needed per GPU")
    verb.add_argument("--internet", action="store_true", help="the run needs internet (pip install, downloads)")
    args = parser.parse_args(argv)
    route(args) if args.verb == "route" else table(args.ims)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
