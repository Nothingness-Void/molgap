"""Run without arguments once to get all default sources as one JSON object.
Read alerts first. Exit 3 means the JSON contains alerts. Use that output even when a probe fails.
Each alert identifies the rule, target and detail. Optional probes stay off unless requested.
Use route --hours H to reject incompatible platforms without ranking the rest."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from molgap.platform_registry import collect_resources, resource_monitor

FACTS = {p.parent.name: json.loads(p.read_bytes()) for p in sorted((ROOT / "platforms").glob("*/resources.json"))}


def collect(enabled=()):
    return collect_resources(FACTS, enabled)


def route(args):
    for name, f in FACTS.items():
        cap = f["wall_cap_h"]
        need = min(args.hours, cap) if cap and args.resumable else args.hours
        bad = [f"{f[k]:g} {unit} there, needs {getattr(args, a):g}" for k, a, unit in (("gpus", "gpus", "GPUs"), ("vram_gb", "vram_gb", "GB per GPU"))
               if f[k] is not None and getattr(args, a) > f[k]]
        if cap and args.hours > cap and not args.resumable:
            bad.append(f"one run is capped at {cap:g} h; add --resumable if the job pauses and resumes")
        if args.internet and f["internet"] is False:
            bad.append("no internet on its compute nodes")
        unchecked = [k for k in ("gpus", "vram_gb", "wall_cap_h", "internet") if f[k] is None]
        if f.get("quota"):
            try:
                best = resource_monitor(name).quota_hours()
            except Exception:  # a monitor outage leaves the offline constraints usable
                best = None
            if best is None:
                unchecked.append("quota")
            elif best < need:
                bad.append(f"the best account has {best:.1f} h of quota left, needs {need:g}")
        print(f"{name:8}{'REJECT' if bad else 'OK':7}{f['gpu']}" + "".join(f"; {b}" for b in bad) + (f"  (unchecked: {', '.join(unchecked)})" if unchecked else ""))


def main(argv=None):
    defaults = [name for name, facts in FACTS.items() if facts.get("monitor") and not facts.get("opt_in")]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="Default sources: " + ", ".join(defaults))
    parser.set_defaults(enabled=[])
    for name, facts in FACTS.items():
        if facts.get("opt_in"):
            parser.add_argument("--" + name, dest="enabled", action="append_const", const=name, help=facts["opt_in"])
    verb = parser.add_subparsers(dest="verb").add_parser("route", help="reject platforms that cannot run the experiment")
    verb.add_argument("--hours", type=float, required=True, help="hours of the longest run")
    verb.add_argument("--resumable", action="store_true", help="the job pauses and resumes, so it may be longer than the run cap")
    verb.add_argument("--gpus", type=int, default=1, help="GPUs needed at once (default 1)")
    verb.add_argument("--vram-gb", type=float, default=0, help="memory needed per GPU")
    verb.add_argument("--internet", action="store_true", help="the run needs internet (pip install, downloads)")
    args = parser.parse_args(argv)
    if args.verb == "route":
        route(args)
        return 0
    state = collect(args.enabled)
    print(json.dumps(state, indent=1))
    return 3 if state["alerts"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
