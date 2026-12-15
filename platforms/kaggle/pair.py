"""Pair any two experiment arms on one Dual-T4 Kaggle kernel: plan, push, status, retrieve, upload-dataset.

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
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # this checkout's code, not the primary's
from kernel_download import retrieve_kernels  # noqa: E402
from molgap.kaggle_unified import (DATA_PRESETS, DEFAULT_PROFILE, stage_dual_t4_bundle, submit_dual_t4_bundle,  # noqa: E402
                                   upload_private_dataset)

LANE_KEYS = {"arm_id", "entry", "args", "env", "pythonpath", "resume", "stages", "est_hours", "compare_key", "data_preset",
             "datasets", "extra_source_files", "pip_packages"}
EPILOG = """examples:
  pair.py plan experiments/a/pair.json                  check the pair and print lanes, hours and closure; writes nothing
  pair.py push experiments/a/pair.json --execute        stage at HEAD, check the quota, push once
  pair.py status experiments/a/pair.json --remote
  pair.py retrieve experiments/a/pair.json --destination D:/molgap-artifacts/<run>/out
exit codes: 0 ok, 1 push or verification failure, 2 blocked or invalid input. Inside the kernel a lane script that exits 2 has paused, not failed."""


def load(args):
    """Read the pair file and its lanes; return (pair, manifest for stage_dual_t4_bundle, lanes)."""
    pair = json.loads(args.pair.read_text(encoding="utf-8"))
    manifest = {k: pair[k] for k in ("owner", "slug", "title", "wall_cap_hours") if k in pair}
    manifest.update(datasets={}, extra_source_files=[], pip_packages=[], arms=[])
    lanes = []
    for n, item in enumerate(pair["lanes"], 1):
        spec = item if isinstance(item, dict) else {"arm": item}
        lane = json.loads((args.repo_root / spec["arm"]).read_text(encoding="utf-8"))
        if set(lane) - LANE_KEYS:
            raise ValueError(f"{spec['arm']}: unknown keys {sorted(set(lane) - LANE_KEYS)}")
        lane["arm_id"] = spec.get("id") or lane.get("arm_id") or Path(spec["arm"]).parent.name
        text = json.dumps(lane)
        for alias, ds in {**DATA_PRESETS.get(lane.get("data_preset"), {}), **lane.get("datasets", {})}.items():
            new = alias if manifest["datasets"].setdefault(alias, ds) == ds else f"{alias}{n}"  # a clash: this lane gets its own alias
            manifest["datasets"][new] = ds
            text = text.replace("{dataset:%s}" % alias, "{dataset:%s}" % new)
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


def stage_dir(args, pair, latest=False):
    """push stages into <artifact root>/kaggle/<owner>/<slug>-<HEAD>; status and retrieve use the newest of those."""
    base = Path(args.artifact_root or json.loads(Path(args.profile).read_text(encoding="utf-8"))["artifact_root"]) / "kaggle" / pair["owner"]
    if not latest:
        head = subprocess.check_output(["git", "-C", str(args.repo_root), "rev-parse", "--short=8", "HEAD"], text=True).strip()
        return base / f"{pair['slug']}-{head}"
    found = staged(base, pair["slug"])
    if not found:
        raise ValueError(f"Nothing staged for {pair['slug']} yet; run push first")
    return max(found, key=lambda p: p.stat().st_mtime)


def creds(args):
    return [x for flag, value in (("--credentials", args.credentials), ("--profile", args.profile), ("--key-dir", args.key_dir))
            if value for x in (flag, str(value))]


def plan(args):
    _, manifest, lanes = load(args)
    with tempfile.TemporaryDirectory() as tmp:  # a throwaway stage: it proves the import closure and the path arguments
        receipt = stage_dual_t4_bundle(manifest, Path(tmp) / "stage", repo_root=args.repo_root, allow_dirty=True,
                                       allow_idle_gpu=args.allow_idle_gpu, check_imports=False)
    hours = [lane.get("est_hours") or sum(s.get("est_hours", 0) for s in lane.get("stages", ())) for lane in lanes]
    cap, known = receipt["wall_cap_hours"], all(hours)
    print(json.dumps({"kernel": receipt["kernel"], "wall_cap_hours": cap,
                      "embedded_files": [n for n in receipt["embedded_files"] if not n.startswith("src/molgap/")],
                      "embedded_molgap_files": sum(n.startswith("src/molgap/") for n in receipt["embedded_files"]),
                      "lanes": [{"arm_id": a["arm_id"], "stages": [s["name"] for s in lane.get("stages", [])] or ["main"], "est_hours": h,
                                 "compare_key": lane.get("compare_key")} for a, lane, h in zip(manifest["arms"], lanes, hours)],
                      "fits_one_run": max(hours) <= cap if known else None,
                      "idle_share_of_shorter_lane": round(1 - min(hours) / max(hours), 2) if known and len(hours) == 2 else None,
                      "lanes_not_comparable": len({json.dumps(lane.get("compare_key")) for lane in lanes}) > 1,
                      "note": "import closure and path arguments are complete; that is not a promise the run succeeds"}, indent=1))
    return 0


def push(args):
    pair, manifest, _ = load(args)
    stage = stage_dir(args, pair)
    if args.execute and not args.new_push and (lost := unconfirmed(stage, pair["slug"])):  # a lost response at another commit
        print(json.dumps({"status": "PUSH_STATE_UNKNOWN", "stage_dir": str(lost), "next": "run status; check the kernel, then --new-push"}, indent=1))
        return 1
    if not (stage / "build_receipt.json").is_file():  # a rerun at the same commit reuses its stage, so its push record
        stage_dual_t4_bundle(manifest, stage, repo_root=args.repo_root, allow_idle_gpu=args.allow_idle_gpu)
    result, code = submit_dual_t4_bundle(stage, credentials=args.credentials, profile_path=args.profile, key_dir=args.key_dir,
                                         min_quota_hours=args.min_quota_hours, execute=args.execute, new_push=args.new_push)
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


def upload(args):
    result, code = upload_private_dataset(
        slug=args.slug, title=args.title, sources=args.source, mounts=args.mount, includes=args.include, wrapper=args.wrapper,
        require_paths=args.require_path, credentials=args.credentials, profile_path=args.profile, key_dir=args.key_dir,
        stage_dir=args.stage_dir, update=args.update, version_notes=args.version_notes, poll_seconds=args.poll_seconds,
        execute=args.execute)
    print(json.dumps(result, indent=1, sort_keys=True))
    return code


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
    verbs["push"].add_argument("--min-quota-hours", type=float, help="block below this GPU quota (default: the wall cap; 0 skips)")
    verbs["push"].add_argument("--new-push", action="store_true", help="push another version of a pushed stage, e.g. to resume a pause (refused while one runs; the quota and owner checks stay on)")
    verbs["push"].add_argument("--execute", action="store_true", help="really push")
    verbs["status"].add_argument("--remote", action="store_true", help="also read the kernel's state on Kaggle")
    verbs["retrieve"].add_argument("--destination", type=Path, required=True, help="new or empty directory")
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
        return {"plan": plan, "push": push, "status": status, "retrieve": retrieve, "upload-dataset": upload}[args.verb](args)
    except Exception as error:
        print(json.dumps({"status": "BLOCKED", "error": type(error).__name__,
                          **({"reason": str(error)} if isinstance(error, (ValueError, RuntimeError)) else {})}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
