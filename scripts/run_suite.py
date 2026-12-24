"""Run the CPU test suite in N parallel pytest processes, balanced by recorded times.

A full run also records what each test reaches; ``--changed [BASE]`` then runs only the tests a change can affect
(BASE defaults to the merge base with molgap-desktop; uncommitted and untracked files count).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import suite_select

ROOT = Path(__file__).resolve().parents[1]
TIMES = ROOT / ".pytest_cache" / "suite_times.json"
RECORDER = ROOT / "scripts" / "suite_record"


def shards(costs, count):
    """Longest first into the lightest shard."""
    groups = [[0.0, []] for _ in range(count)]
    for name in sorted(costs, key=costs.get, reverse=True):
        group = min(groups, key=lambda g: g[0])
        group[0] += costs[name]
        group[1].append(name)
    return [names for _, names in groups if names]


def run(jobs, scratch, env):
    """Run one pytest process per (files, extra environment); return exit code, failures and per-file times."""
    runs, times, failed, codes = [], {}, [], []
    for index, (names, extra) in enumerate(jobs):
        out = Path(scratch, f"{index}.log")
        command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "suite_plugin",
                   f"--basetemp={Path(scratch, f'tmp{index}')}", f"--junitxml={Path(scratch, f'{index}.xml')}", *names]
        runs.append((index, out, subprocess.Popen(command, cwd=ROOT, env={**env, **extra}, stdout=out.open("wb"),
                                                  stderr=subprocess.STDOUT)))
    for index, out, process in runs:
        codes.append(process.wait())
        lines = out.read_text("utf-8", "replace").strip().splitlines()
        failed += [line for line in lines if line.startswith(("FAILED ", "ERROR "))]
        print(f"shard {index}: {lines[-1] if lines else 'no output'}")
        report = Path(scratch, f"{index}.xml")
        for case in ET.parse(report).iter("testcase") if report.is_file() else []:
            name = next((p for p in case.get("classname", "").split(".") if p.startswith("test_")), None)
            if name:
                times[name + ".py"] = times.get(name + ".py", 0.0) + float(case.get("time", 0))
    print("\n".join(failed))
    return max((0 if c == 5 else c for c in codes), default=0), failed, times


def full(args, scratch, env):
    """Every test; record the map unless --no-record."""
    known = json.loads(TIMES.read_text("utf-8")) if TIMES.is_file() else {}
    files = sorted((ROOT / "tests").rglob("test_*.py"))
    costs = {f.relative_to(ROOT).as_posix(): known.get(f.name, f.stat().st_size / 4000) for f in files}
    records = Path(scratch, "records")
    records.mkdir()
    if not args.no_record:
        commit = suite_select.git("stash", "create").strip() or suite_select.git("rev-parse", "HEAD").strip()
        env = {**env, "MOLGAP_SUITE_RECORD": str(records)}
    code, _, times = run([(names, {}) for names in shards(costs, args.n)], scratch, env)
    TIMES.parent.mkdir(exist_ok=True)
    TIMES.write_text(json.dumps(times), "utf-8")
    if not args.no_record:
        if code in (0, 1):
            suite_select.git("update-ref", "refs/molgap/suite-map", commit)
            target = suite_select.build(records, commit)
            print(f"test map: {target} ({target.stat().st_size / 1e6:.1f} MB)")
        else:
            print(f"test map not written: a shard ended with exit code {code}")
    return code


def changed(args, scratch, env):
    """Only the tests the change can affect."""
    try:
        data = suite_select.load()
        base = args.changed or suite_select.git("merge-base", "HEAD", "molgap-desktop").strip()
        keep, fresh, notes = suite_select.select(base, data)
    except (OSError, ValueError, KeyError, EOFError, subprocess.CalledProcessError) as error:
        keep, notes = None, [f"no usable test map or base ({type(error).__name__}: {error})"]
    print("\n".join(notes))
    if keep is None:
        print("running the full suite")
        return 0 if args.list else full(args, scratch, env)
    # One extra part per file that may hold cases the map has never seen.
    costs = {case: data["cases"][case] + 0.01 for case in keep}
    costs.update({name: 2.0 for name in fresh})
    total = sum(costs.values())
    print(f"{len(keep)} of {len(data['cases'])} recorded tests, {len(fresh)} files checked for new ones, "
          f"about {total:.0f} s of test time")
    if args.list:
        print("\n".join(sorted(costs)))
        return 0
    if sum(data["cases"][case] for case in keep) > 0.8 * sum(data["cases"].values()):
        print("most of the suite is selected: running all of it, which is faster")
        args.no_record = True
        return full(args, scratch, env)
    # A file stays in one process, or its fixtures are built again in each; only one above a whole share is cut.
    count, chunks, sizes = min(args.n, int(total // 20) + 1), {}, {}
    for name in sorted(costs):
        file = name.split("::")[0]
        chunks.setdefault((file, int(sizes.get(file, 0) * count // total)), []).append(name)
        sizes[file] = sizes.get(file, 0) + costs[name]
    weights = {key: sum(costs[name] for name in names) for key, names in chunks.items()}
    jobs = []
    for index, keys in enumerate(shards(weights, count)):
        parts = [name for key in keys for name in chunks[key]]
        plan = Path(scratch, f"keep{index}.json")
        plan.write_text(json.dumps({"keep": [p for p in parts if p in keep], "known": list(data["cases"]),
                                    "fresh": [p for p in parts if p in fresh]}), "utf-8")
        names = sorted({p.split("::")[0] for p in parts})
        jobs.append((names, {"MOLGAP_SUITE_KEEP": str(plan)}))
    return run(jobs, scratch, env)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-n", type=int, default=5, help="parallel processes (default 5)")
    ap.add_argument("--changed", nargs="?", const="", metavar="BASE", help="run only tests the change can affect")
    ap.add_argument("--list", action="store_true", help="with --changed: print the selection and run nothing")
    ap.add_argument("--no-record", action="store_true", help="full run without recording the test map")
    args = ap.parse_args()
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1",
           "PYTHONPATH": os.pathsep.join(filter(None, [str(RECORDER), os.environ.get("PYTHONPATH")]))}
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="molgap-suite-", ignore_cleanup_errors=True) as scratch:
        code = (full if args.changed is None else changed)(args, scratch, env)
    print(f"exit {code}, {time.monotonic() - started:.0f} s")
    return code


if __name__ == "__main__":
    sys.exit(main())
