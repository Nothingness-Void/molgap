"""Run the CPU test suite in N parallel pytest processes, balanced by the last run's per-file times."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TIMES = ROOT / ".pytest_cache" / "suite_times.json"


def shards(files, count):
    """Longest first into the lightest shard; a file without a timing counts by its size."""
    known = json.loads(TIMES.read_text("utf-8")) if TIMES.is_file() else {}
    cost = {f: known.get(f.name, f.stat().st_size / 4000) for f in files}
    groups = [[0.0, []] for _ in range(count)]
    for file in sorted(files, key=cost.get, reverse=True):
        group = min(groups, key=lambda g: g[0])
        group[0] += cost[file]
        group[1].append(str(file.relative_to(ROOT)))
    return [names for _, names in groups if names]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-n", type=int, default=5, help="parallel processes (default 5)")
    args = ap.parse_args()
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
    started, runs = time.monotonic(), []
    with tempfile.TemporaryDirectory(prefix="molgap-suite-", ignore_cleanup_errors=True) as scratch:
        for index, names in enumerate(shards(sorted((ROOT / "tests").rglob("test_*.py")), args.n)):
            out = Path(scratch, f"{index}.log")
            command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                       f"--basetemp={Path(scratch, f'tmp{index}')}", f"--junitxml={Path(scratch, f'{index}.xml')}", *names]
            runs.append((index, out, subprocess.Popen(command, cwd=ROOT, env=env, stdout=out.open("wb"),
                                                      stderr=subprocess.STDOUT)))
        times, failed, codes = {}, [], []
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
    TIMES.parent.mkdir(exist_ok=True)
    TIMES.write_text(json.dumps(times), "utf-8")
    print("\n".join(failed))
    print(f"{len(failed)} failing, {time.monotonic() - started:.0f} s")
    return max(codes, default=1)


if __name__ == "__main__":
    sys.exit(main())
