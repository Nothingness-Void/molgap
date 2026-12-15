"""Unified Kaggle Dual-T4 operations for any model script: stage, upload-dataset, submit, retrieve.

Every command is a local dry run unless --execute is passed (retrieve always downloads when given a destination)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from molgap.kaggle_unified import (DEFAULT_PROFILE, stage_dual_t4_bundle, submit_dual_t4_bundle,
                                   summarize_retrieved_tree, upload_private_dataset)
from molgap.training_reproducibility import atomic_json

EPILOG = """common commands:
  experiment_ops.py stage --manifest arms.json --output D:/molgap-artifacts/<run>/stage
  experiment_ops.py submit --stage-dir D:/molgap-artifacts/<run>/stage --execute
  experiment_ops.py upload-dataset --slug owner/name --mount ARM=DIR --include last_checkpoint.pt --execute
  experiment_ops.py retrieve --stage-dir D:/molgap-artifacts/<run>/stage --destination D:/molgap-artifacts/<run>/out
safety: datasets are always private; manifests need exactly 2 arms unless --allow-idle-gpu is authorized;
submit checks the quota by default and pushes a stage once (a rerun reports ALREADY_PUSHED).
exit codes: 0 ok, 1 verification/layout/push failure, 2 blocked or invalid input."""


def _credential_flags(parser):
    parser.add_argument("--credentials", type=Path, help="Explicit kaggle.json (default: resolved by owner)")
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE, help="Machine profile for credential lookup")
    parser.add_argument("--key-dir", type=Path, help="Override the default Kaggle key directory")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, epilog=EPILOG, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    stage = sub.add_parser("stage", help="Build kernel.py + metadata + build_receipt.json from a JSON manifest")
    stage.add_argument("--manifest", type=Path, required=True, help="JSON: owner, slug, arms[2], data_preset, datasets, ...")
    stage.add_argument("--output", type=Path, required=True, help="New or empty staging directory")
    stage.add_argument("--repo-root", type=Path, default=Path.cwd(), help="Checkout holding the arm entries (default: cwd)")
    stage.add_argument("--allow-dirty", action="store_true", help="Stage from an uncommitted tree (dry runs only)")
    stage.add_argument("--allow-idle-gpu", action="store_true", help="Authorize a single arm leaving one T4 idle")
    stage.add_argument("--skip-import-check", action="store_true", help="Skip the embedded --check-imports probe")

    upload = sub.add_parser("upload-dataset", help="Create/version a private dataset with anti-flatten verification")
    upload.add_argument("--slug", required=True, help="owner/name (name 6-50 chars)")
    upload.add_argument("--title", help="Dataset title (default: name)")
    upload.add_argument("--source", type=Path, action="append", default=[], help="Directory staged with relative paths")
    upload.add_argument("--mount", action="append", default=[], help="Repeatable SUBDIR=PATH placed under SUBDIR/")
    upload.add_argument("--include", action="append", default=[], help="Repeatable basename filter")
    upload.add_argument("--wrapper", help="Extra outer directory enclosing all files")
    upload.add_argument("--require-path", action="append", default=[], help="Remote relative path that must exist")
    upload.add_argument("--stage-dir", type=Path, help="Empty staging dir (default: same-drive temp dir)")
    upload.add_argument("--update", action="store_true", help="New version of an existing dataset (fails if missing)")
    upload.add_argument("--version-notes", default="Update private dataset")
    upload.add_argument("--poll-seconds", type=float, default=300.0, help="Max wait for ready + version (default 300)")
    upload.add_argument("--execute", action="store_true", help="Upload and verify; default prints the plan")
    _credential_flags(upload)

    submit = sub.add_parser("submit", help="Verify a staged bundle, upload resume datasets, push on Dual T4")
    submit.add_argument("--stage-dir", type=Path, required=True, help="Directory written by 'stage'")
    submit.add_argument("--min-quota-hours", type=float, help="Block when GPU quota is below this (default: the kernel's wall cap; 0 skips)")
    submit.add_argument("--new-push", action="store_true", help="Push another version of an already pushed stage (refused while one runs)")
    submit.add_argument("--execute", action="store_true", help="Push; default prints the verified plan")
    _credential_flags(submit)

    retrieve = sub.add_parser("retrieve", help="Status or download kernel outputs, then write _summary.json")
    retrieve.add_argument("--kernel", action="append", default=[], help="owner/slug (repeatable)")
    retrieve.add_argument("--stage-dir", type=Path, help="Staged bundle: download the version its push receipt names")
    retrieve.add_argument("--version", type=int, help="Pin this kernel version (one --kernel; default: the latest)")
    retrieve.add_argument("--destination", type=Path, help="New/empty dir (single --kernel)")
    retrieve.add_argument("--destination-root", type=Path, help="Parent dir for parallel multi-kernel download")
    retrieve.add_argument("--workers", type=int, default=3, help="Parallel downloads (default 3)")
    retrieve.add_argument("--summarize-only", type=Path, help="Summarize an already downloaded tree; no Kaggle call")
    _credential_flags(retrieve)
    for item in (stage, upload, submit):
        item.add_argument("--receipt", type=Path, help="Also write the JSON result here")
    return parser


def _retrieve(args) -> int:
    if args.summarize_only is not None:
        print(json.dumps(summarize_retrieved_tree(args.summarize_only, write=True), indent=1, sort_keys=True))
        return 0
    if not args.kernel and args.stage_dir is None:
        print(json.dumps({"status": "BLOCKED", "reason": "Pass --kernel, --stage-dir or --summarize-only"}))
        return 2
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from kernel_download import retrieve_kernels
    argv = [item for kernel in args.kernel for item in ("--kernel", kernel)] + ["--summarize"]
    for flag, value in (("--stage-dir", args.stage_dir), ("--version", args.version), ("--destination", args.destination), ("--destination-root", args.destination_root),
                        ("--credentials", args.credentials), ("--profile", args.profile), ("--key-dir", args.key_dir),
                        ("--workers", args.workers)):
        if value is not None:
            argv += [flag, str(value)]
    return retrieve_kernels(argv)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "retrieve":
        return _retrieve(args)
    try:
        if args.command == "stage":
            result, code = stage_dual_t4_bundle(json.loads(args.manifest.read_text(encoding="utf-8")), args.output,
                                                repo_root=args.repo_root, allow_dirty=args.allow_dirty,
                                                allow_idle_gpu=args.allow_idle_gpu,
                                                check_imports=not args.skip_import_check), 0
            result = {k: v for k, v in result.items() if k != "embedded_files"} | {"embedded_files": len(result["embedded_files"])}
        elif args.command == "upload-dataset":
            result, code = upload_private_dataset(
                slug=args.slug, title=args.title, sources=args.source, mounts=args.mount, includes=args.include,
                wrapper=args.wrapper, require_paths=args.require_path, credentials=args.credentials,
                profile_path=args.profile, key_dir=args.key_dir, stage_dir=args.stage_dir, update=args.update,
                version_notes=args.version_notes, poll_seconds=args.poll_seconds, execute=args.execute)
        else:
            result, code = submit_dual_t4_bundle(args.stage_dir, credentials=args.credentials, profile_path=args.profile,
                                                 key_dir=args.key_dir, min_quota_hours=args.min_quota_hours,
                                                 execute=args.execute, new_push=args.new_push)
    except Exception as error:
        result, code = {"status": "BLOCKED", "error": type(error).__name__,
                        **({"reason": str(error)} if isinstance(error, (ValueError, RuntimeError)) else {})}, 2
    if args.receipt is not None:
        atomic_json(args.receipt, result)
    print(json.dumps(result, indent=1, sort_keys=True))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
