"""Pair any two experiment arms on one Dual-T4 Kaggle kernel: plan, push, status, retrieve, close, upload-dataset.

A lane is an arm.json beside an experiment's script. Keys: arm_id (default: the folder name), entry, args, env,
pythonpath, resume, stages, est_hours, compare_key, data_preset, datasets, extra_source_files, pip_packages;
other keys are rejected. args may use {out} {arm_out} {wall_seconds} {ready_file} {source} {dataset:alias}.
data_preset (pcqm100k, pcqm500k, pcqm500k-dft) mounts the fixed read-only datasets as {dataset:fixed} (and {dataset:sidecar}).
resume: {"kernel": "owner/slug"} (same account, nothing uploaded) or {"dataset": "owner/name", "local_dir": ...}
(uploaded at push); required_files default to last_checkpoint.pt and train_log.jsonl.
"stages": [{"name": "A", "args": [...]}, ...] run in order on the lane's own card. {arm_out} is then <arm>/<stage>;
read an earlier stage at {arm_out}/../A/... A paused stage resumes at the next push (a new commit, or --new-push at the same one); list in resume.required_files
every file a later run needs from earlier ones (they are restored for each stage).
A pair file names the kernel and its lanes (a lane is a path, or {"arm": path, "id": new arm_id}):
  {"owner": "me", "slug": "my-kernel", "lanes": ["experiments/a/arm.json", {"arm": "experiments/b/arm.json", "id": "b2"}]}
push stages the clean checkout at HEAD, checks the quota and pushes once; a rerun never pushes twice."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # this checkout's code, not the primary's
from adapter_core import _git_clean_head, _has_protected_path, tail_holdout_config, tail_holdout_file, tail_holdout_token  # noqa: E402
from kernel_download import kernel_verdict, retrieve_kernels  # noqa: E402
from molgap.kaggle_unified import (DATA_PRESETS, DEFAULT_PROFILE, STARTUP_SECONDS, stage_dual_t4_bundle,  # noqa: E402
                                   submit_dual_t4_bundle, upload_private_dataset)

LANE_KEYS = {"arm_id", "entry", "args", "env", "pythonpath", "resume", "stages", "est_hours", "compare_key", "data_preset",
             "datasets", "extra_source_files", "pip_packages"}
QUOTA_MARGIN_HOURS = 1.0  # estimates are rough
EPILOG = """examples:
  pair.py plan experiments/a/pair.json                  check the pair and print lanes, hours and closure; writes nothing
  pair.py push experiments/a/pair.json --execute        stage at HEAD, check the quota, push once
  pair.py status experiments/a/pair.json --remote
  pair.py retrieve experiments/a/pair.json --destination D:/molgap-artifacts/<run>/out
exit codes: 0 ok, 1 push or verification failure, 2 blocked or invalid input. Inside the kernel a lane script that exits 2 has paused, not failed."""


def load(args):
    """Read the pair file and its lanes; return (pair, manifest for stage_dual_t4_bundle, lanes)."""
    pair = json.loads(args.pair.read_text(encoding="utf-8"))
    if pair.get("title") and re.sub(r"[^a-z0-9]+", "-", pair["title"].lower()).strip("-") != pair["slug"]:  # Kaggle names the kernel from the title, and answers 409 otherwise
        raise ValueError(f"title {pair['title']!r} makes the kernel name {re.sub('[^a-z0-9]+', '-', pair['title'].lower()).strip('-')!r}, not slug {pair['slug']!r}")
    manifest = {k: pair[k] for k in ("owner", "slug", "title", "wall_cap_hours", "slack_seconds", "startup_seconds") if k in pair}
    manifest.update(datasets={}, extra_source_files=[], pip_packages=[], arms=[])
    lanes = []
    for n, item in enumerate(pair["lanes"], 1):
        spec = item if isinstance(item, dict) else {"arm": item}
        lane = json.loads((args.repo_root / spec["arm"]).read_text(encoding="utf-8"))
        if lane.get("entry") == "platforms/ims/family_recipe_run.py":
            from lanes import SHARED_ENTRY
            lane["entry"] = SHARED_ENTRY
        if set(lane) - LANE_KEYS:
            raise ValueError(f"{spec['arm']}: unknown keys {sorted(set(lane) - LANE_KEYS)}")
        lane["arm_id"] = spec.get("id") or lane.get("arm_id") or Path(spec["arm"]).parent.name
        text = json.dumps(lane)
        for alias, ds in {**DATA_PRESETS.get(lane.get("data_preset"), {}), **lane.get("datasets", {})}.items():
            new = alias if manifest["datasets"].setdefault(alias, ds) == ds else f"{alias}{n}"  # a clash: this lane gets its own alias
            manifest["datasets"][new] = ds
            text = text.replace("{dataset:%s}" % alias, "{dataset:%s}" % new)
        embedded = lane.get("extra_source_files", [])
        outgoing = [*(args.repo_root / x for x in embedded), *(args.repo_root / d for d in [(lane.get("resume") or {}).get("local_dir")] if d)]
        if bad := (tail_holdout_config(json.loads(text)) or tail_holdout_token([*lane.get("args", []), *(x for s in lane.get("stages", []) for x in s.get("args", [])), *embedded], args.repo_root)
                   or next(filter(None, map(tail_holdout_file, outgoing)), None)):
            raise ValueError(f"{spec['arm']}: {bad!r} reaches the tail holdout (rows 3,250,000..3,378,605, shards 0065-0067): never train on it or upload it")
        manifest["arms"].append(json.loads(text))
        for key in ("extra_source_files", "pip_packages"):
            manifest[key] += [x for x in lane.get(key, []) if x not in manifest[key]]
        lanes.append(lane)
    return pair, manifest, lanes


def staged(base, slug):
    return [p for p in base.glob(slug + "-*") if re.fullmatch(r"[0-9a-f]{8}", p.name[len(slug) + 1:])]


def unconfirmed(stage, slug):
    """The stage holding this kernel's latest push attempt when it is not `stage` and its outcome is not confirmed, else None."""
    notes = sorted((p / "push_intent.json" for p in staged(stage.parent, slug) if (p / "push_intent.json").is_file()), key=lambda n: n.stat().st_mtime)
    if notes and notes[-1].parent != stage and json.loads(notes[-1].read_text(encoding="utf-8"))["state"] != "SUBMITTED":
        return notes[-1].parent


def stage_dir(args, pair, latest=False, resuming=False):
    """push stages into <artifact root>/kaggle/<owner>/<slug>-<HEAD>; status and retrieve use the newest of those.
    A pair whose lanes resume stages beside, not into, the first push's folder at the same HEAD (its kernel differs)."""
    base = Path(args.artifact_root or json.loads(Path(args.profile).read_text(encoding="utf-8"))["artifact_root"]) / "kaggle" / pair["owner"]
    if not latest:
        head = subprocess.check_output(["git", "-C", str(args.repo_root), "rev-parse", "--short=8", "HEAD"], text=True, encoding="utf-8").strip()
        return base / f"{pair['slug']}-{hashlib.sha1((head + 'resume').encode()).hexdigest()[:8] if resuming else head}"
    found = staged(base, pair["slug"])
    if not found:
        raise ValueError(f"Nothing staged for {pair['slug']} yet; run push first")
    return max(found, key=lambda p: p.stat().st_mtime)


def creds(args):
    return [x for flag, value in (("--credentials", args.credentials), ("--profile", args.profile), ("--key-dir", args.key_dir))
            if value for x in (flag, str(value))]


def lane_hours(lane):
    """Estimated hours of one card's work: the sum over its stages, else the lane's own est_hours; None when unknown."""
    stages = lane.get("stages") or ()
    return sum(s["est_hours"] for s in stages) if stages and all(s.get("est_hours") for s in stages) else lane.get("est_hours")


def plan(args):
    _, manifest, lanes = load(args)
    with tempfile.TemporaryDirectory() as tmp:  # a throwaway stage: it proves the import closure and the path arguments
        receipt = stage_dual_t4_bundle(manifest, Path(tmp) / "stage", repo_root=args.repo_root,
                                       allow_idle_gpu=args.allow_idle_gpu, check_imports=False, cpu=args.cpu)
    hours = [lane_hours(lane) for lane in lanes]
    cap, known = receipt["wall_cap_hours"], all(hours)
    print(json.dumps({"kernel": receipt["kernel"], "wall_cap_hours": cap,
                      "embedded_files": [n for n in receipt["embedded_files"] if not n.startswith("src/molgap/")],
                      "embedded_molgap_files": sum(n.startswith("src/molgap/") for n in receipt["embedded_files"]),
                      "lanes": [{"arm_id": a["arm_id"], "stages": [s["name"] for s in lane.get("stages", [])] or ["main"], "est_hours": h,
                                 "compare_key": lane.get("compare_key"), "resume": (lane.get("resume") or {}).get("kernel") or (lane.get("resume") or {}).get("dataset")} for a, lane, h in zip(manifest["arms"], lanes, hours)],
                      "fits_one_run": max(hours) <= receipt["lane_hours"] if known else None,
                      "idle_share_of_shorter_lane": round(1 - min(hours) / max(hours), 2) if known and len(hours) == 2 else None,
                      "lanes_not_comparable": len({json.dumps(lane.get("compare_key")) for lane in lanes}) > 1,
                      "note": "import closure and path arguments are complete; that is not a promise the run succeeds"}, indent=1))
    return 0


def push(args):
    pair, manifest, lanes = load(args)
    if _git_clean_head(args.repo_root) is None:  # checked before an old stage is reused: it holds HEAD's files, not this tree's
        raise ValueError("Commit the experiment and push from a clean git worktree")
    quota_h, hours = args.min_quota_hours, [lane_hours(lane) for lane in lanes]
    if quota_h is None and all(hours):  # one lane without an estimate leaves the default: the wall cap
        quota_h = min(max(hours) + manifest.get("startup_seconds", STARTUP_SECONDS) / 3600 + QUOTA_MARGIN_HOURS, manifest.get("wall_cap_hours", 11.0))
    stage = stage_dir(args, pair, resuming=any(lane.get("resume") for lane in lanes))
    if args.execute and not args.new_push and (lost := unconfirmed(stage, pair["slug"])):  # a lost response at another commit
        print(json.dumps({"status": "PUSH_STATE_UNKNOWN", "stage_dir": str(lost), "next": "run status; check the kernel, then --new-push"}, indent=1))
        return 1
    if not (stage / "build_receipt.json").is_file():  # a rerun at the same commit reuses its stage, so its push record
        stage_dual_t4_bundle(manifest, stage, repo_root=args.repo_root, allow_idle_gpu=args.allow_idle_gpu, cpu=args.cpu)
    result, code = submit_dual_t4_bundle(stage, credentials=args.credentials, profile_path=args.profile, key_dir=args.key_dir,
                                         min_quota_hours=quota_h, execute=args.execute, new_push=args.new_push)
    print(json.dumps({"stage_dir": str(stage), **result}, indent=1, sort_keys=True))
    return code


def status(args):
    stage = stage_dir(args, json.loads(args.pair.read_text(encoding="utf-8")), latest=True)
    print(json.dumps({"stage_dir": str(stage), **{n: json.loads((stage / f"{n}.json").read_text(encoding="utf-8"))
          for n in ("push_intent", "push_receipt") if (stage / f"{n}.json").is_file()}}, indent=1, sort_keys=True))
    kernel = json.loads((stage / "build_receipt.json").read_text(encoding="utf-8"))["kernel"]  # asks even when a push is unconfirmed
    return retrieve_kernels(["--kernel", kernel, *creds(args)]) if args.remote else 0


def retrieve(args):
    stage = stage_dir(args, json.loads(args.pair.read_text(encoding="utf-8")), latest=True)
    return retrieve_kernels(["--stage-dir", str(stage), "--destination", str(args.destination), "--summarize", *creds(args)])


def mount_problems(prov):
    """Why the run's provenance cannot show the protected roles untouched; empty when every dataset is the kernel owner's own copy of a fixed mirror."""
    from molgap.kaggle_fixed_mirror import FIXED_MIRRORS
    digest = {m["slug"]: m["manifest_sha256"] for m in FIXED_MIRRORS.values()}
    foreign = lambda d: (d["ref"].split("/")[0] != prov.get("owner") or d["ref"].split("/")[-1] not in digest  # noqa: E731
                         or d.get("witness_digest") not in (None, digest[d["ref"].split("/")[-1]]))
    bad = [f"{a}={d['ref']}" for a, d in (prov.get("datasets") or {}).items() if foreign(d)]
    files = [f for arm in prov.get("arms") or [] for k in ("required_files", "optional_files") for f in (arm.get("resume") or {}).get(k) or []]
    return (bad + [f"resume file {f}" for f in files if Path(f).suffix not in (".pt", ".json", ".jsonl")]) or ([] if prov.get("datasets") else ["no dataset record"])


def pair_arms(repo, exp, kernel):
    """An experiment without experiment.json: the arm ids its lanes carry in the pair file(s) that name this kernel."""
    arms = {}
    for path in sorted((repo / "experiments").glob("*/*.json")):
        text = path.read_text(encoding="utf-8", errors="replace")
        if '"lanes"' not in text or f'"{kernel.split("/")[-1]}"' not in text:
            continue
        pair, _, lanes = load(argparse.Namespace(pair=path, repo_root=repo))
        if f"{pair['owner']}/{pair['slug']}" != kernel:
            continue
        for item, lane in zip(pair["lanes"], lanes):
            if (repo / (item["arm"] if isinstance(item, dict) else item)).resolve().is_relative_to(exp):
                arms[lane["arm_id"]] = None
    return list(arms)


def close(args):
    from molgap.closure_prep import check_judgement, cpu_test_judgement, is_cpu_test, write_package
    from molgap.research_memory.roles import TERMINAL_AUDIT_ROLES
    repo, jd = args.repo_root.resolve(), json.loads(args.judgement.read_text(encoding="utf-8")) if args.judgement else None
    ref = args.experiment or (jd or {}).get("decision_ref")
    if not ref:
        raise ValueError("close needs --experiment experiments/<q>, or a judgement that names decision_ref; see close --help")
    exp = (repo / ref).resolve() if args.experiment else (repo / ref).resolve().parent  # resolved, so a ../ path cannot lead a write out of the checkout
    cpu = is_cpu_test(exp)
    if jd is None and not cpu:
        raise ValueError("close needs --judgement: the conclusion of a real run is yours to write; only a cpu_test experiment gets one generated")
    if _has_protected_path(args.retrieved):
        raise ValueError("the retrieved folder must not sit under protected data")
    run, kernel = kernel_verdict(args.retrieved)
    if (exp / "rml_closure").exists():
        raise ValueError("this experiment already has an rml_closure folder; a closure is never overwritten")
    retrieval = json.loads((run.parent / "_kernel_retrieval.json").read_text(encoding="utf-8"))
    spec = json.loads((exp / "experiment.json").read_text(encoding="utf-8")) if (exp / "experiment.json").is_file() else {}
    arms = [a["arm_id"] for a in spec["arms"]] if spec else pair_arms(repo, exp, retrieval["kernel"])
    if not arms or not set(arms) <= set(kernel):
        raise ValueError("no status.json in the retrieved folder for this experiment's arms (without experiment.json they come from the pair file naming this kernel)")
    jd = jd or cpu_test_judgement(repo, exp, spec.get("logical_run_id") or exp.name)
    done, facts, others = all(kernel[a].get("complete") for a in arms), jd.get("facts") or {}, sorted(set(kernel) - set(arms))
    check_judgement(jd, done, cpu)
    prov = json.loads((run / "run_provenance.json").read_text(encoding="utf-8")) if (run / "run_provenance.json").is_file() else {}
    problems = mount_problems(prov)
    roles = jd.get("roles") or ({"role_use": {r: "untouched" for r in TERMINAL_AUDIT_ROLES}, "events": []} if not problems else None)
    if roles is None:
        raise ValueError("the protected roles cannot be shown untouched (" + "; ".join(problems) + "); declare roles in the judgement")
    if any(v not in ("untouched", "consumed", "not_applicable") for v in roles["role_use"].values()):
        raise ValueError("each protected role is untouched, consumed or not_applicable")
    hours = json.loads((run / "status.json").read_text(encoding="utf-8"))["elapsed_s"] / 3600  # the kernel's wall time, shared by its arms
    measure = lambda value, status: {"value": value, "status": status}  # noqa: E731
    costs = {"events": [{"attempt_id": f"{retrieval['kernel'].split('/')[-1]}-v{retrieval['version']}", "platform": "KAGGLE", "hardware": "CPU only" if cpu else "T4",
                         "category": "training", "measurement": {"wall_hours": measure(hours, "measured") if i == 0 else measure(None, "not_applicable"),
                         "device_hours": measure(hours, "estimated"), "cpu_hours": measure(None, "measurement_missing"),
                         "queue_hours": measure(None, "measurement_missing")}} for i in range(len(arms))]}
    rel = lambda p: p.relative_to(repo).as_posix()  # noqa: E731
    command = (f"cli close --experiment {rel(exp)} --verdict {jd['verdict']}" + (" --route archive" if jd["verdict"] == "INCONCLUSIVE" else "")
               + f" --retrieved-root {run} --trajectory {jd['trajectory']} --terminal {rel(exp)}/rml_closure/terminal.json  # --execute registers and commits locally; adding --push merges, archives and pushes: only with the user's yes")
    note = {"shared_kernel_with": others, "note": "wall hours are the whole kernel's; each experiment closing from it records them"} if others else {}
    weightless = [a for a in arms if not any(f.name.startswith(("selected_model", "best_model", "ema")) for f in (run / a).rglob("*")) if not cpu]
    if not args.execute:
        print(json.dumps({"status": "DRY_RUN", "roles": "declared in the judgement" if jd.get("roles") else "untouched: every mounted dataset is the kernel owner's own fixed mirror "
                          "(checked by owner, name and, where the kernel recorded one, content digest)", "arms": arms, "wall_hours": round(hours, 2), **note,
                          **({"judgement": "generated: cpu_test experiment"} if cpu and not args.judgement else {}),
                          **({"no_final_weight": weightless, "weights_note": "cli close will refuse these arms: retrieve the final weight (selected_model.pt) outside cleanup scopes first"} if weightless else {}),
                          "next": f"rerun close with --execute; then run: {command}"}, indent=1))
        return 0
    evidence = {"pair_run.json": {"retrieval": {k: retrieval.get(k) for k in ("kernel", "version", "scheduler_status", "total_bytes", "files")},
                                  "status": json.loads((run / "status.json").read_text(encoding="utf-8")),
                                  "provenance": {k: prov.get(k) for k in ("owner", "slug", "run_name", "source_commit", "source_dirty", "datasets", "gpus")}}}
    made = write_package(repo, exp, jd, roles, costs, evidence)
    print(json.dumps({"status": "PACKAGE_WRITTEN", **made, **note, "next": command}, indent=1))
    return 0


def upload(args):
    for root in [*args.source, *(Path(m.split("=", 1)[-1]) for m in args.mount)]:
        if bad := tail_holdout_file(root):
            raise ValueError(f"{bad} is tail holdout or protected data: it is never uploaded")
    result, code = upload_private_dataset(
        slug=args.slug, title=args.title, sources=args.source, mounts=args.mount, includes=args.include, wrapper=args.wrapper,
        require_paths=args.require_path, credentials=args.credentials, profile_path=args.profile, key_dir=args.key_dir,
        stage_dir=args.stage_dir, update=args.update, version_notes=args.version_notes, poll_seconds=args.poll_seconds,
        execute=args.execute)
    print(json.dumps(result, indent=1, sort_keys=True))
    return code


CLOSE_HELP = """Close a finished pair run in the research memory. This is the legacy closure: it records metadata (CONTEXT_ONLY), not a strict acceptance.
Without --execute it only checks. --judgement is a JSON file you write; the command invents no conclusion. A cpu_test experiment
(top-level cpu_test true) needs none: give --experiment and close generates a judgement, decision.md and RML trajectory marked cpu_test (INFRASTRUCTURE_ONLY, no effect, roles not_applicable). Keys: trajectory, action_id,
run_id (frozen in that trajectory), evidence_id, scope, outcome (a trajectory outcome), v5_outcome (the 7 status keys), facts {effect_meV, ci_meV,
failure_mode, search_terms, source}, next_allowed_actions, reopen_conditions, decision_ref (experiments/<q>/decision.md), verdict (KEEP, STOP,
INCONCLUSIVE; improved but below the line, POSITIVE_BELOW_GATE, is STOP), gate {batch_size, passes, precision}; optional finalized_at and roles {"role_use": {role: untouched|consumed|not_applicable}, "events": [...]}.
A positive outcome needs every arm finished plus effect_meV and ci_meV, and an unfinished arm needs facts.failure_mode; KEEP needs a positive outcome. The protected roles are set to
untouched only when every mounted dataset is the kernel owner's own copy of a fixed mirror (owner, name, and witness digest where recorded) and resumes carry only weights and logs; otherwise give roles.
An experiment without experiment.json takes its arms from the pair file that names the retrieved kernel.
It writes closure_in/, evidence/pair_run.json, rml_closure/ and, if absent, train_config.json, then prints the cli close command. That command's --execute only
registers (RML and a local commit); --execute --push merges or archives and pushes: only with the user's yes."""


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, epilog=EPILOG, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--repo-root", type=Path, default=Path.cwd(), help="checkout holding the lanes (default: cwd)")
    common.add_argument("--artifact-root", type=Path, help="where stages live (default: the machine profile's artifact_root)")
    common.add_argument("--credentials", type=Path, help="explicit kaggle.json (default: resolved by owner)")
    common.add_argument("--profile", type=Path, default=DEFAULT_PROFILE, help="machine profile for credentials and artifact root")
    common.add_argument("--key-dir", type=Path, help="override the Kaggle key directory")
    sub = parser.add_subparsers(dest="verb", required=True)
    verbs = {}
    for name, text in (("plan", "check the pair and print lanes, hours and closure; writes nothing"),
                       ("push", "stage at HEAD, check the quota, push once (a dry run without --execute)"),
                       ("status", "print the push record of the newest stage; --remote also asks Kaggle"),
                       ("retrieve", "download the pushed version's outputs into a new directory and summarize them")):
        verbs[name] = sub.add_parser(name, parents=[common], help=text, description=text)
        verbs[name].add_argument("pair", type=Path, help="pair file (see the top of --help)")
    for name in ("plan", "push"):
        verbs[name].add_argument("--allow-idle-gpu", action="store_true", help="authorize a single lane leaving one T4 idle")
        verbs[name].add_argument("--cpu", action="store_true", help="route test: one or two lanes, no accelerator, no GPU quota check, short slack and startup")
    verbs["push"].add_argument("--min-quota-hours", type=float, help="block below this GPU quota (default: longest lane's est_hours + startup + 1 h, at most the wall cap; the wall cap when a lane has no estimate; 0 skips)")
    verbs["push"].add_argument("--new-push", action="store_true", help="push another version of a pushed stage, e.g. to resume a pause (refused while one runs; the quota and owner checks stay on)")
    verbs["push"].add_argument("--execute", action="store_true", help="really push")
    verbs["status"].add_argument("--remote", action="store_true", help="also read the kernel's state on Kaggle")
    verbs["retrieve"].add_argument("--destination", type=Path, required=True, help="new or empty directory")
    cl = sub.add_parser("close", help="close a finished run in the research memory (checks only without --execute)",
                        description=CLOSE_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    cl.add_argument("--repo-root", type=Path, default=Path.cwd(), help="checkout holding the experiment (default: cwd)")
    cl.add_argument("--retrieved", type=Path, required=True, help="the destination you gave retrieve, or the run folder inside it")
    cl.add_argument("--experiment", help="experiments/<q>; with no --judgement, only a cpu_test experiment is accepted (its judgement is generated)")
    cl.add_argument("--judgement", type=Path, help="your judgement file (keys in the description)")
    cl.add_argument("--execute", action="store_true", help="write the closure package")
    up = sub.add_parser("upload-dataset", parents=[common], help="create or version a private dataset; verifies nested paths")
    for flag, kw in (("--slug", {"required": True, "help": "owner/name (name 6-50 chars)"}), ("--title", {"help": "default: the name"}),
                     ("--source", {"type": Path, "action": "append", "default": [], "help": "directory uploaded with its relative paths (repeatable)"}),
                     ("--mount", {"action": "append", "default": [], "help": "SUBDIR=PATH placed under SUBDIR/ (repeatable)"}),
                     ("--include", {"action": "append", "default": [], "help": "keep only files with this name (repeatable)"}),
                     ("--wrapper", {"help": "extra outer directory around all files"}),
                     ("--require-path", {"action": "append", "default": [], "help": "remote path that must exist (repeatable)"}),
                     ("--stage-dir", {"type": Path, "help": "empty staging dir (default: a temp dir on the same drive)"}),
                     ("--update", {"action": "store_true", "help": "new version of an existing dataset"}),
                     ("--version-notes", {"default": "Update private dataset"}),
                     ("--poll-seconds", {"type": float, "default": 300.0, "help": "longest wait for ready (default 300)"}),
                     ("--execute", {"action": "store_true", "help": "upload; default prints the plan"})):
        up.add_argument(flag, **kw)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return {"plan": plan, "push": push, "status": status, "retrieve": retrieve, "close": close, "upload-dataset": upload}[args.verb](args)
    except Exception as error:
        print(json.dumps({"status": "BLOCKED", "error": type(error).__name__,
                          "reason": str(error)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
