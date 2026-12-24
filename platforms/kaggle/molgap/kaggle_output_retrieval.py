"""Shared bounded retrieval of pinned Kaggle output files.

The platform adapters decide which files are allowed by their own manifest
validators.  This module owns only the transport boundary: authenticate the
exact account, list one kernel's output pages, and stream the selected files
with atomic publication and hash checks.  It never falls back to a bulk
download and never returns signed URLs in an error or result.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .common.transport import download_pinned_files as _download_selected
from .experiment_launch import _safe_local
from .experiment_terminal import _path
from .research_memory.paths import repo_local_path
from .research_memory.trace import file_digest


def _need(ok, exc, *args):
    if not ok:
        raise exc(*args)


def _digest(value: Any, label: str) -> str:
    from .experiment_spec import _digest as validate_digest

    validate_digest(value, label)
    return value


def _selected_files(files: Mapping[str, Any], *, observe: bool = False) -> dict[str, tuple[str, str | None]]:
    _need(isinstance(files, Mapping) and files, ValueError, "Selected output files must be a non-empty mapping")
    selected: dict[str, tuple[str, str]] = {}
    local_paths: set[str] = set()
    for remote, value in files.items():
        _path(remote)
        _need(isinstance(value, (tuple, list)) and len(value) == 2 and type(value[0]) is str, ValueError, "Selected output binding must contain a local path and SHA256")
        local, digest = value
        _path(local)
        if digest is not None or not observe:
            _digest(digest, str(local))
        _need(remote not in selected and local.casefold() not in local_paths, ValueError, "Selected output paths are aliased")
        selected[remote] = (local, digest)
        local_paths.add(local.casefold())
    return selected


def _kernel_reference(api, context) -> tuple[str, str, str]:
    _need(api.get_config_value(api.CONFIG_NAME_USER) == context.account, ValueError, "Authenticated account does not match owning run")
    owner, separator, slug = context.run_reference.partition("/")
    _need(separator and "/" not in slug and owner == context.account, ValueError, "Expected exact owner/kernel reference")
    return owner, slug, context.run_reference


def _list_selected_urls(api, context, required: Mapping[str, tuple[str, str]]) -> dict[str, str]:
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

    owner, slug, _ = _kernel_reference(api, context)
    urls: dict[str, str] = {}
    seen_tokens: set[str] = set()
    with api.build_kaggle_client() as client:
        token = None
        for _ in range(1000):
            request = ApiListKernelSessionOutputRequest()
            request.user_name, request.kernel_slug = owner, slug
            request.page_size, request.page_token = 100, token
            response = client.kernels.kernels_api_client.list_kernel_session_output(request)
            for item in response.files:
                if required is None or item.file_name in required:
                    _need(item.file_name not in urls, ValueError, "Duplicate remote output path")
                    urls[item.file_name] = item.url
            token = response.next_page_token
            if not token:
                break
            _need(token not in seen_tokens, ValueError, "Repeated output pagination token")
            seen_tokens.add(token)
        else:
            raise ValueError("Unbounded output listing")
    _need(required is None or set(urls) == set(required), ValueError, "Required remote output files are missing; no bulk fallback")
    return urls


def retrieve_pinned_exact_files(api, *, context, remote_manifest_path: str,
                               files: Mapping[str, Any], destination: Path,
                               http_session=None, sizes=None, on_plan=None, _plan=None,
                               observe: bool = False) -> dict:
    """Stream manifest-bound files at one physical version, without directory scans.

    A retained environment can contain thousands of unrelated files; enumerating
    it wastes requests and can exhaust the listing endpoint's rate limit.
    The caller still owns manifest and actual run-identity qualification.
    """
    from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputRequest
    _path(remote_manifest_path)
    owner, slug, _ = _kernel_reference(api, context)
    version = context.platform_version
    if isinstance(version, str) and version.isascii() and version.isdecimal():
        version = int(version)
    _need(type(version) is int and version >= 1, ValueError, "Exact artifact retrieval requires a physical version number")
    required = _selected_files(files, observe=observe)
    _need(len(required) <= 4096, ValueError, "Exact artifact allowlist exceeds the bounded request budget")
    # Only the synchronous adapter can supply its already checked plan.
    # Independent calls always inspect the retained bytes again.
    plan = _plan if _plan is not None else plan_pinned_files(required, destination, sizes=sizes, observe=observe)
    if on_plan is not None:
        on_plan(plan)
    reused = {row["remote_path"] for row in plan["files"] if row["state"] == "ALREADY_RETAINED"}
    retained = []
    with api.build_kaggle_client() as client:
        for remote, (local, pin) in required.items():
            target = repo_local_path(Path(destination).absolute(), local)
            _safe_local(target)
            if remote in reused:
                retained.append(dict(path=local, sha256=pin, state="ALREADY_RETAINED"))
                continue
            request = ApiDownloadKernelOutputRequest()
            request.owner_slug, request.kernel_slug = owner, slug
            request.version_number, request.file_path = version, remote
            try:
                redirect = client.kernels.kernels_api_client.download_kernel_output(request)
            except Exception:
                raise RuntimeError("Exact artifact redirect failed; no list/bulk fallback") from None
            retained.extend(_download_selected(urls={remote: redirect.url}, required={remote: (local, pin)},
                destination=destination, http_session=http_session, observe=observe))
    downloaded = sum(item["state"] != "ALREADY_RETAINED" for item in retained)
    return dict(kernel=context.run_reference, receipt_version=context.platform_version, files=retained,
        retrieval_plan=plan,
        transport="version_specific_manifest_pinned_files", unselected_outputs_downloaded=False,
        downloaded_files=downloaded, network_accessed=bool(downloaded),
        platform_version_verified_by_output_api=bool(downloaded))


def plan_pinned_files(files, destination, *, sizes=None, observe=False):
    """Exact allowlist and known/unknown transfer bytes, before payload requests."""
    rows = []
    for remote, (local, pin) in _selected_files(files, observe=observe).items():
        target = repo_local_path(Path(destination).absolute(), local)
        _safe_local(target)
        present = target.is_file()
        _need(not target.exists() or present and (pin is None or file_digest(target) == pin), ValueError, "Retained exact output conflicts with pinned artifact")
        size = target.stat().st_size if present else (sizes or {}).get(remote)
        _need(size is None or type(size) is int and size >= 0, ValueError, "Invalid pinned artifact byte size")
        rows.append(dict(remote_path=remote, local_path=local, sha256=pin, size_bytes=size,
                         state="ALREADY_RETAINED" if present else "DOWNLOAD"))
    missing = [row for row in rows if row["state"] == "DOWNLOAD"]
    return {"files": rows,
        "reused_bytes": sum(row["size_bytes"] for row in rows if row["state"] == "ALREADY_RETAINED"),
        "known_download_bytes": sum(row["size_bytes"] or 0 for row in missing),
        "unknown_size_files": sum(row["size_bytes"] is None for row in missing)}


