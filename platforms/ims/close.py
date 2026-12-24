"""Close prep for a retrieved IMS run: the closure package pair.py close writes for Kaggle, from retrieval.json and training/completion.json.

Without --execute it only checks. --judgement is the JSON you write for a real run (keys: see `pair.py close --help`); a cpu_test experiment
(run_spec.json top-level cpu_test true) needs none, its judgement, decision.md and RML trajectory are generated and marked cpu_test.
Wall hours come from training/completion.json elapsed_s; a run without it is refused (a close never invents a wall time).
Then run the printed `cli close` line: its --execute registers and commits locally; --execute --push merges, archives and pushes, only with the user's yes."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # this checkout's code, not the primary's
from molgap.closure_prep import check_judgement, cpu_test_judgement, is_cpu_test, write_package  # noqa: E402


def close(args) -> int:
    repo = args.repo_root.resolve()
    exp = (repo / args.experiment).resolve()
    cpu, spec = is_cpu_test(exp), json.loads((exp / "run_spec.json").read_text(encoding="utf-8"))
    if not args.judgement and not cpu:
        raise ValueError("close needs --judgement: the conclusion of a real run is yours to write; only a cpu_test experiment gets one generated")
    jd = json.loads(args.judgement.read_text(encoding="utf-8")) if args.judgement else cpu_test_judgement(repo, exp, spec["run_id"])
    if (exp / "rml_closure").exists():
        raise ValueError("this experiment already has an rml_closure folder; a closure is never overwritten")
    obs = json.loads((args.retrieved / "retrieval.json").read_text(encoding="utf-8"))["observation"]
    done_file = args.retrieved / "training/completion.json"
    completion = json.loads(done_file.read_text(encoding="utf-8")) if done_file.is_file() else {}
    done = completion.get("status") == "COMPLETE"
    if not isinstance(completion.get("elapsed_s"), (int, float)):
        raise ValueError(f"{done_file}: no elapsed_s, so no wall time was measured (a cpu_test job writes it from now on; this run predates it: run and retrieve again)")
    check_judgement(jd, done, cpu)
    roles = jd.get("roles") or ({"role_use": {r: "untouched" for r in ("official_validation", "test_dev", "test_challenge")}, "events": []}
                                if spec.get("sealed_roles") and not any(spec["sealed_roles"].values()) else None)
    if roles is None:
        raise ValueError("the run_spec does not show every protected role sealed (sealed_roles all false); declare roles in the judgement")
    hours, none = completion["elapsed_s"] / 3600, {"value": None, "status": "measurement_missing"}
    costs = {"events": [{"attempt_id": obs["submission"]["training_job"], "platform": "IMS", "hardware": "CPU only" if not spec["resources"].get("ngpus") else "A100",
                         "category": "training", "measurement": {"wall_hours": {"value": hours, "status": "measured"}, "device_hours": {"value": hours, "status": "estimated"},
                                                                 "cpu_hours": none, "queue_hours": none}}]}
    command = (f"cli close --experiment {exp.relative_to(repo).as_posix()} --verdict {jd['verdict']}" + (" --route archive" if jd["verdict"] == "INCONCLUSIVE" else "")
               + f" --retrieved-root {args.retrieved} --trajectory {jd['trajectory']} --terminal {exp.relative_to(repo).as_posix()}/rml_closure/terminal.json")
    if not args.execute:
        print(json.dumps({"status": "DRY_RUN", "run_id": spec["run_id"], "wall_hours": round(hours, 4), "judgement": "given" if args.judgement else "generated: cpu_test experiment",
                          "next": f"rerun with --execute; then run: {command}"}, indent=1))
        return 0
    made = write_package(repo, exp, jd, roles, costs, {"retrieval.json": {"observation": obs}, "completion.json": completion})
    print(json.dumps({"status": "PACKAGE_WRITTEN", **made, "next": command}, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--experiment", required=True, help="experiments/<q> holding run_spec.json")
    ap.add_argument("--retrieved", type=Path, required=True, help="the retrieved run folder (retrieval.json, training/completion.json)")
    ap.add_argument("--judgement", type=Path, help="your judgement file; omit only for a cpu_test experiment")
    ap.add_argument("--repo-root", type=Path, default=Path.cwd(), help="checkout holding the experiment (default: cwd)")
    ap.add_argument("--execute", action="store_true", help="write the closure package")
    try:
        return close(ap.parse_args(argv))
    except Exception as error:
        print(json.dumps({"status": "BLOCKED", "error": type(error).__name__, "reason": str(error)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
