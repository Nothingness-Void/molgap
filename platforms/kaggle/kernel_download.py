"""Download any Kaggle kernel's output: status only, or a pinned-version download with a sha256 manifest.

Generic for every route; it knows nothing about registered runs. `--help` lists the flags."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "src"), str(Path(__file__).resolve().parents[1])]  # this checkout's code
from adapter_core import _is_reparse  # noqa: E402
from molgap.kaggle_output_retrieval import _list_selected_urls, retrieve_pinned_exact_files
from molgap.common.io import file_digest


def kernel_verdict(base: Path) -> tuple[Path, dict]:
    """A retrieved pair run keeps the kernel's own per-arm verdict in <run>/status.json beside <run>/<arm>/; accept the run folder or its parent."""
    hits = [p for p in (base / "status.json", *sorted(base.glob("*/status.json"))) if p.is_file() and not _is_reparse(p)]
    if len(hits) != 1:
        return base, {}
    try:
        verdict = json.loads(hits[0].read_text(encoding="utf-8")).get("status")
    except (OSError, ValueError, AttributeError):
        verdict = None
    return hits[0].parent, verdict if isinstance(verdict, dict) else {}


class _FiniteParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's message may echo a credential-bearing argument.
        raise ValueError("Invalid retrieval arguments")


def _fetch_one_kernel(kernel: str, credentials: Path, destination: Path | None, summarize: bool = False,
                      version: int | None = None) -> dict:
    import json
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from molgap.common.kaggle import connect_kaggle, kernel_source
    from molgap.common.atomic import atomic_write
    owner = kernel.partition("/")[0]
    api = connect_kaggle(credentials)
    meta = kernel_source(api, kernel).metadata
    status = api.kernels_status(kernel)
    result = {"kernel": kernel, "scheduler_status": str(status.status).split(".")[-1],
              "failure_message": status.failure_message, "latest_version": meta.current_version_number,
              "scope": "latest", "scientific_acceptance": False,
              "observed_at": datetime.now(timezone.utc).isoformat()}
    if destination is not None:
        latest = meta.current_version_number
        version = latest if version is None else int(version)
        if version != latest:  # Kaggle lists the files and the log for the latest version only
            raise ValueError(f"version {version} is not the latest version {latest}; its files can no longer be listed")
        if result["scheduler_status"] in {"QUEUED", "RUNNING"}:
            raise ValueError("kernel is " + result["scheduler_status"] + ", not finished")
        if destination.exists() and next(destination.iterdir(), None) is not None:
            raise ValueError("destination is not empty: " + str(destination))
        context = SimpleNamespace(account=owner, run_reference=kernel, platform_version=version)
        names = _list_selected_urls(api, context, None)
        if names.keys() & {"_kernel_retrieval.json", "_kernel_log.json"}:
            raise ValueError("remote output already has reserved file name(s): " + ", ".join(sorted(names.keys() & {"_kernel_retrieval.json", "_kernel_log.json"})))
        from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
        request = ApiListKernelSessionOutputRequest()
        request.user_name, request.kernel_slug, request.page_size = owner, kernel.split("/")[1], 1
        with api.build_kaggle_client() as client:  # the scheduler log, the only output of a failed run
            log = client.kernels.kernels_api_client.list_kernel_session_output(request).log or ""
        destination.mkdir(parents=True, exist_ok=True)
        atomic_write(destination / "_kernel_log.json", log.encode())
        files = [{"path": "_kernel_log.json"}] + (retrieve_pinned_exact_files(api, context=context,
            remote_manifest_path="log", files={name: (name, None) for name in names},
            destination=destination, observe=True)["files"] if names else [])
        total_bytes = 0
        for item in files:
            local_file = destination / item["path"]
            item["sha256"] = file_digest(local_file)
            item["bytes"] = local_file.stat().st_size
            total_bytes += item["bytes"]
        result.update(version=version, files=files, total_bytes=total_bytes, destination=str(destination))
        atomic_write(destination / "_kernel_retrieval.json", json.dumps(result, indent=1, sort_keys=True).encode())
        if summarize:
            from molgap.kaggle_unified import summarize_retrieved_tree
            result["summary"] = summarize_retrieved_tree(destination, write=True)
    return result


def retrieve_kernels(argv):
    """Status, or parallel download of one or more kernels with sha256 manifests."""
    from concurrent.futures import ThreadPoolExecutor
    import json
    from molgap.kaggle_credentials import DEFAULT_PROFILE, resolve_owner_credentials
    parser = _FiniteParser(allow_abbrev=False)
    parser.add_argument("--kernel", action="append", default=[], help="owner/slug (repeatable)")
    parser.add_argument("--stage-dir", type=Path, help="Staged bundle: its push receipt names the kernel and version (overrides --kernel and --version)")
    parser.add_argument("--version", type=int, help="Expect this version (single --kernel); it must be the latest, as Kaggle lists files for no other")
    parser.add_argument("--credentials", type=Path, help="Explicit kaggle.json (auto-resolved by owner when omitted)")
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--key-dir", type=Path)
    parser.add_argument("--destination", type=Path, help="New/empty dir (single --kernel only)")
    parser.add_argument("--destination-root", type=Path, help="Parent dir for parallel multi-kernel download (<root>/<slug>)")
    parser.add_argument("--workers", type=int, default=3, help="Max parallel kernel downloads (default 3)")
    parser.add_argument("--summarize", action="store_true", help="Write a compact _summary.json into each download")
    try:
        args = parser.parse_args(argv)
        kernels, version = list(args.kernel), args.version
        if args.stage_dir is not None:
            receipt = json.loads((args.stage_dir / "push_receipt.json").read_text(encoding="utf-8"))
            if not receipt.get("version_number") or receipt.get("reconciliation_required") or receipt.get("identity_conflicts"):
                raise ValueError("The push is unconfirmed; check Kaggle, then pass --kernel and --version")
            kernels, version = [receipt["requested_kernel"]], int(receipt["version_number"])
        if not kernels:
            raise ValueError("Pass --kernel or --stage-dir")
        if version is not None and len(kernels) != 1:
            raise ValueError("--version needs exactly one kernel")
        if args.destination is not None and args.destination_root is not None:
            raise ValueError("Pass at most one of --destination or --destination-root")
        if len(kernels) > 1 and args.destination is not None:
            raise ValueError("Use --destination-root when passing multiple --kernel arguments")
        if len(kernels) == 1 and args.destination_root is None:
            owner = kernels[0].partition("/")[0]
            cred = resolve_owner_credentials(owner, args.credentials, profile_path=args.profile, key_dir=args.key_dir)
            result = _fetch_one_kernel(kernels[0], cred, args.destination, args.summarize, version)
            print(json.dumps(result, sort_keys=True))
            return 0
        if args.credentials is not None and len({k.partition("/")[0] for k in kernels}) > 1:
            raise ValueError("Omit --credentials for multi-account batch retrieval so each owner resolves its own key")
        seen_slugs: set[str] = set()
        jobs = []
        for kernel in kernels:
            owner, sep, slug = kernel.partition("/")
            if not sep or not owner or not slug:
                raise ValueError("Invalid kernel ref (expected owner/slug): " + kernel)
            if args.destination_root is not None and slug in seen_slugs:
                raise ValueError("Duplicate kernel slug under --destination-root: " + slug)
            seen_slugs.add(slug)
            cred = resolve_owner_credentials(owner, args.credentials, profile_path=args.profile, key_dir=args.key_dir)
            dest = (args.destination_root / slug) if args.destination_root is not None else None
            jobs.append((kernel, cred, dest))
        def run_one(job):
            kernel, cred, dest = job
            try:
                return _fetch_one_kernel(kernel, cred, dest, args.summarize, version), True
            except Exception as error:
                return {"kernel": kernel, "status": "BLOCKED", "error": type(error).__name__,
                        **({"reason": str(error)} if isinstance(error, ValueError) else {})}, False
        with ThreadPoolExecutor(max_workers=max(1, min(args.workers, len(jobs)))) as pool:
            outcomes = list(pool.map(run_one, jobs))
        results = [item for item, _ in outcomes]
        ok = all(flag for _, flag in outcomes)
        payload = {"status": "RETRIEVED" if ok else "PARTIAL_OR_BLOCKED", "kernels": results,
                   "total_bytes": sum(r.get("total_bytes", 0) for r in results)}
        if args.destination_root is not None:
            from molgap.common.atomic import atomic_write
            args.destination_root.mkdir(parents=True, exist_ok=True)
            atomic_write(args.destination_root / "_batch_retrieval.json",
                         json.dumps(payload, indent=1, sort_keys=True).encode())
        print(json.dumps(payload, sort_keys=True))
        return 0 if ok else 2
    except Exception as error:
        print(json.dumps({"status": "BLOCKED", "error": type(error).__name__, **({"reason": str(error)} if isinstance(error, ValueError) else {})}))
        return 2

if __name__ == "__main__":
    import sys
    raise SystemExit(retrieve_kernels(sys.argv[1:]))
