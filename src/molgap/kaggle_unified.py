"""Model-agnostic Kaggle Dual-T4 engine: private dataset upload, two-arm staging, submit, retrieval summary.

Any repo script runs as an arm (no family registry). The bootstrap functions below are stdlib-only and are
copied verbatim into the generated kernel.py, so they are unit-testable on CPU.
"""
from __future__ import annotations

import base64
import contextlib
from datetime import datetime, timezone
import gzip
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time

from . import package_check

DEFAULT_PROFILE = Path("D:/molgap-machine-profile.json")
DEFAULT_KEY_DIR = Path(os.environ.get("MOLGAP_KAGGLE_KEY_DIR", "D:/\u4e0b\u8f7d/Key"))
DEFAULT_KEY_FILES = (".kaggle1_default/kaggle.json", ".kaggle2_cli/kaggle.json", ".kaggle3_cli/kaggle.json")
LAYOUT_MANIFEST, METADATA_FILE = "_dataset_layout.json", "dataset-metadata.json"
ACCELERATOR = "NvidiaTeslaT4"
_FIXED_500K = {"ref": "pcqm4mv2-ogb-fixed-500k-scnet-v1", "witness": "manifest.json",
               "witness_digest": "630d30046d6cdc1f91fb169cd1eb4720bd5b352dc1ebeb641a11ead1ebae9751"}
DATA_PRESETS = {"pcqm100k": {"fixed": {"ref": "pcqm4mv2-ogb-fixed-100k-v1", "witness": "manifest.json"}},
    "pcqm500k": {"fixed": _FIXED_500K},
    "pcqm500k-dft": {"fixed": _FIXED_500K,
    "sidecar": {"ref": "molgap-tgt-dft-sidecar-500k-v1", "witness": "sidecar_manifest.json",
    "witness_digest": "7de5ad0338b0d8bb45fa7f9c9033bf49bed99b3c6289fba809792612d3242f8f"}}}
# The fixed shards pickle a project class that no import scan shows. Shards found under the profile's data_root (DATASET_SHARDS) are
# read with pickletools and name their own classes; DATASET_SOURCES is what a mirror with no local copy still brings.
DATASET_SOURCES = {ref: ["src/molgap/pcqm_wedge.py"] for ref in ("pcqm4mv2-ogb-fixed-100k-v1", _FIXED_500K["ref"].split("/")[-1])}
DATASET_SHARDS = {"pcqm4mv2-ogb-fixed-100k-v1": "pcqm_fixed_100k_v1", "pcqm4mv2-ogb-fixed-500k-scnet-v1": "pcqm_fixed_500k_v1"}
# The image's packages are the public list platforms/kaggle/image_packages.txt (see molgap.package_check); these are known to be absent.
KAGGLE_MISSING = {"torch_geometric": "torch-geometric==2.6.1", "ogb": "ogb==1.3.6", "rdkit": "rdkit==2025.3.5"}
TEXT_SUFFIXES = {".py", ".json", ".md"}
_DATASET_RE = re.compile(r"^[A-Za-z0-9_-]+/[A-Za-z0-9_-]{6,50}$")
_SLUG_RE, _ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,50}$"), re.compile(r"^[A-Za-z0-9_.-]+$")
_PLACEHOLDER = re.compile(r"\{(out|arm_out|wall_seconds|ready_file|source|dataset:[A-Za-z0-9_.-]+)\}")
_POLL_FIRST_S, _POLL_MAX_S, _MAX_LIST_PAGES = 5.0, 60.0, 50
_sleep, _clock = time.sleep, time.perf_counter


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _local_shards(slug: str) -> list[Path]:
    try:
        root = Path(json.loads(DEFAULT_PROFILE.read_text(encoding="utf-8"))["data_root"]) / DATASET_SHARDS[slug]
    except (KeyError, OSError, ValueError):
        return []
    return sorted(root.rglob("*.pt")) if root.is_dir() else []


def _clean_rel(raw: str, label: str) -> str:
    text = str(raw).replace("\\", "/").strip("/")
    parts = PurePosixPath(text).parts
    if not text or ":" in text or not parts or any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"Unsafe {label}: {raw!r}")
    return "/".join(parts)


def resolve_owner_credentials(owner: str, explicit: Path | None = None, *, profile_path: Path | None = DEFAULT_PROFILE,
                              key_dir: Path | None = None) -> Path:
    """Return a credential file whose username equals owner; never returns or prints the key."""
    if explicit is not None:
        if json.loads(Path(explicit).read_text(encoding="utf-8")).get("username") != owner:
            raise ValueError(f"Credential username does not match requested owner {owner!r}")
        return Path(explicit)
    profile = json.loads(Path(profile_path).read_text(encoding="utf-8")) if profile_path and Path(profile_path).is_file() else {}
    mapped = (profile.get("kaggle_credentials") or {}).get(owner)
    candidates = ([Path(mapped)] if isinstance(mapped, str) and mapped else [])
    candidates += [(key_dir or DEFAULT_KEY_DIR) / rel for rel in DEFAULT_KEY_FILES]
    for path in candidates:
        try:
            raw = json.loads(path.expanduser().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if raw.get("username") == owner and isinstance(raw.get("key"), str) and raw["key"]:
            return path.expanduser()
    raise ValueError(f"No Kaggle credential file found for owner {owner!r}; pass --credentials")


# ---------------------------------------------------------------- private dataset upload
def collect_entries(*, sources=(), mounts=(), includes=None, wrapper=None) -> dict[str, Path]:
    """Map dataset-relative POSIX paths to local files (sources keep relative paths; mounts are SUBDIR=PATH)."""
    allowed, prefix, entries = set(includes or ()), _clean_rel(wrapper, "wrapper") if wrapper else "", {}

    def add(rel, src):
        if allowed and src.name not in allowed:
            return
        rel = _clean_rel(f"{prefix}/{rel}" if prefix else rel, "relative path")
        if rel in {METADATA_FILE, LAYOUT_MANIFEST} or rel in entries:
            raise ValueError(f"Reserved or duplicate dataset path: {rel}")
        entries[rel] = src

    def walk(root, target):
        for path in sorted(Path(root).rglob("*")):
            if path.is_file() and path.name != METADATA_FILE:
                add(f"{target}/{path.relative_to(root).as_posix()}".lstrip("/"), path)

    for root in sources:
        if not Path(root).is_dir():
            raise ValueError(f"--source must be a directory: {root}")
        walk(root, "")
    for spec in mounts:
        target, sep, raw = spec.partition("=")
        src = Path(raw)
        if not sep or not (src.is_file() or src.is_dir()):
            raise ValueError(f"--mount expects SUBDIR=PATH with an existing path, got {spec!r}")
        target = _clean_rel(target, "mount target")
        add(f"{target}/{src.name}", src) if src.is_file() else walk(src, target)
    if not entries:
        raise ValueError("No files matched; provide --source DIR or --mount SUBDIR=PATH")
    return dict(sorted(entries.items()))


def _stage_dataset(stage: Path, slug: str, title: str, license_name: str, entries: dict[str, Path],
                   version: int, layout_manifest: bool) -> tuple[dict[str, int], dict[str, int]]:
    """Hardlink (fallback copy) into an empty stage dir; add a root layout file whenever a subdirectory exists."""
    if stage.exists() and next(stage.iterdir(), None) is not None:
        raise ValueError(f"Staging directory is not empty: {stage}")
    stats, sizes = {"hardlinked": 0, "copied": 0}, {}
    for rel, src in entries.items():
        (stage / rel).parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, stage / rel)
            stats["hardlinked"] += 1
        except OSError:
            shutil.copy2(src, stage / rel)
            stats["copied"] += 1
        sizes[rel] = src.stat().st_size
    if layout_manifest and any("/" in rel for rel in entries):
        body = (json.dumps({"slug": slug, "expected_version": version, "files": [
            {"path": rel, "bytes": size} for rel, size in sorted(sizes.items())]}, indent=2, sort_keys=True) + "\n").encode()
        (stage / LAYOUT_MANIFEST).write_bytes(body)
        sizes[LAYOUT_MANIFEST] = len(body)
    (stage / METADATA_FILE).write_text(json.dumps({"title": title, "id": slug, "licenses": [{"name": license_name}]}),
                                       encoding="utf-8")
    return dict(sorted(sizes.items())), stats


def _wait_dataset_ready(api, slug: str, *, expected_version: int, poll_seconds: float):
    """Poll with exponential backoff until ready, private and at expected_version; 403/404 count as indexing delay."""
    from .common.kaggle import dataset_details, dataset_status, is_not_found, platform_error_details
    began, delay, state, version = _clock(), _POLL_FIRST_S, None, None
    while True:
        error = None
        try:
            state = (dataset_status(api, slug) or {}).get("status")
        except RuntimeError as exc:
            error = getattr(exc, "platform_error", None)
            if not isinstance(error, dict) or error.get("http_status") not in {403, 404}:
                raise
            state = None
        if state == "ready":
            try:
                details = dataset_details(api, slug)
                version = details.current_version_number if type(details.current_version_number) is int else None
                if details.is_private is True and version is not None and version >= expected_version:
                    return state, version, None
            except ValueError:
                raise
            except Exception as exc:
                error = platform_error_details(exc, stage="dataset_details", endpoint_class="kaggle_api")
                if not is_not_found(exc) and error.get("http_status") not in {403, 404}:
                    raise
        remaining = poll_seconds - (_clock() - began)
        if remaining <= 0:
            return state, version, error
        _sleep(min(delay, remaining))
        delay = min(delay * 2.0, _POLL_MAX_S)


def _list_remote_files(api, slug: str) -> dict[str, int | None]:
    observed, token = {}, None
    for _ in range(_MAX_LIST_PAGES):
        listing = api.dataset_list_files(slug, page_token=token, page_size=100)
        for item in getattr(listing, "files", None) or ():
            observed[str(item.name).replace("\\", "/")] = getattr(item, "total_bytes", None)
        token = getattr(listing, "next_page_token", None) or None
        if not token:
            return dict(sorted(observed.items()))
    raise RuntimeError(f"Remote dataset listing exceeded {_MAX_LIST_PAGES} pages for {slug}")


def upload_private_dataset(*, slug: str, title: str | None = None, license_name: str = "CC0-1.0", sources=(), mounts=(),
        includes=None, wrapper=None, require_paths=(), credentials: Path | None = None,
        profile_path: Path | None = DEFAULT_PROFILE, key_dir: Path | None = None, stage_dir: Path | None = None,
        update: bool = False, version_notes: str = "Update private dataset", layout_manifest: bool = True,
        poll_seconds: float = 300.0, execute: bool = False, quiet: bool = True, _api=None) -> tuple[dict, int]:
    """Create or version a private dataset and verify every nested path/size remotely (exit 1 on flattening)."""
    from .common.kaggle import dataset_details, dataset_status
    if not _DATASET_RE.fullmatch(slug):
        raise ValueError(f"Invalid dataset slug (expected owner/name, name 6-50 chars): {slug!r}")
    owner, name = slug.split("/", 1)
    title = title or name
    entries = collect_entries(sources=sources, mounts=mounts, includes=includes, wrapper=wrapper)
    required = [_clean_rel(p, "require-path") for p in require_paths]
    plan = {"dataset": slug, "title": title, "is_private": True, "mode": "version" if update else "create",
            "anti_flatten_manifest": LAYOUT_MANIFEST if layout_manifest and any("/" in r for r in entries) else None,
            "file_count": len(entries), "expected_files": {r: p.stat().st_size for r, p in entries.items()},
            "require_paths": required, "observed_at": _now()}
    if not execute:
        return {"status": "DRY_RUN", **plan}, 0
    if _api is None:
        from .common.kaggle import connect_kaggle
        _api = connect_kaggle(resolve_owner_credentials(owner, credentials, profile_path=profile_path, key_dir=key_dir))
    existing = dataset_status(_api, slug)
    if (existing is None) == update:
        reason = "exists; pass --update for a new version" if existing else "is missing; omit --update to create it"
        return {"status": "BLOCKED", "dataset": slug, "reason": f"Dataset {reason}"}, 2
    version = 1
    if update:
        prior = dataset_details(_api, slug).current_version_number
        if type(prior) is not int or prior < 1:
            raise ValueError("Cannot determine prior dataset version before update")
        version = prior + 1
    with tempfile.TemporaryDirectory(prefix=".kaggle-ds-stage-", dir=next(iter(entries.values())).parent) as temp:
        stage = Path(stage_dir) if stage_dir is not None else Path(temp)
        sizes, stats = _stage_dataset(stage, slug, title, license_name, entries, version, layout_manifest)
        if update:
            response = _api.dataset_create_version(str(stage), version_notes=version_notes, quiet=quiet,
                                                   convert_to_csv=False, delete_old_versions=False, dir_mode="zip")
        else:
            response = _api.dataset_create_new(str(stage), public=False, quiet=quiet, convert_to_csv=False, dir_mode="zip")
    ref = str(getattr(response, "ref", "") or "").removeprefix("/datasets/")
    if getattr(response, "error", None) or (ref and ref != slug):
        return {"status": "UPLOAD_ERROR", "dataset": slug, "actual_ref": ref or None,
                "error": str(getattr(response, "error", None) or "response ref differs from requested slug")}, 1
    state, observed_version, poll_error = _wait_dataset_ready(_api, slug, expected_version=version, poll_seconds=poll_seconds)
    if state != "ready" or observed_version is None or observed_version < version:
        return {"status": "WAIT_DATASET_READY", "dataset": slug, "expected_version": version, "observed_status": state,
                "observed_version": observed_version, "platform_error": poll_error, "observed_at": _now()}, 1
    observed = _list_remote_files(_api, slug)
    layout = {"missing_paths": sorted(r for r in sizes if r not in observed),
              "required_missing": sorted(r for r in required if r not in observed),
              "size_mismatches": [{"path": r, "expected_bytes": s, "observed_bytes": observed[r]} for r, s in sizes.items()
                                  if observed.get(r) is not None and observed[r] != s]}
    ok = not any(layout.values())
    result = {**plan, "status": "READY_VERIFIED" if ok else "LAYOUT_MISMATCH", "version": observed_version,
              "expected_version": version, "copy_stats": stats, "layout_check": layout, "observed_files": observed}
    if not ok:
        result["hint"] = "Kaggle flattened or dropped paths; retry with --update and --wrapper <outer_dir>"
    return result, 0 if ok else 1


# ---------------------------------------------------------------- kernel bootstrap (copied into kernel.py)
def _mount(ref, witness, input_root):
    owner, slug = ref.split("/")
    picked = [p for p in (input_root / "datasets" / owner / slug, input_root / slug)
              if ((p / witness).is_file() if witness else p.is_dir())]
    if len(picked) != 1:
        raise ValueError(f"Expected exactly one mount for {ref}: {picked}")
    return picked[0]


def restore_resume_files(jobs, input_root, output):
    """Copy each resuming arm's files from mounted inputs; fail closed before any GPU worker starts."""
    restored = {}
    for arm in jobs:
        resume = arm.get("resume") or {}
        if resume.get("mode", "fresh") == "fresh":
            continue
        arm_id = arm["arm_id"]
        for name in [*resume.get("required_files", ()), *resume.get("optional_files", ())]:
            dest = Path(output) / arm_id / name
            found = sorted(Path(input_root).glob(f"**/{arm_id}/{name}"))
            if len(found) > 1:
                raise ValueError(f"Multiple previous {name} for {arm_id}: {found}")
            if found and not dest.is_file():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(found[0], dest.with_name(dest.name + ".tmp"))
                dest.with_name(dest.name + ".tmp").replace(dest)
                restored.setdefault(arm_id, []).append(name)
                print(f"Resuming {arm_id}: {name} from {found[0]}", flush=True)
        missing = [n for n in resume.get("required_files", ()) if not (Path(output) / arm_id / n).is_file()]
        if resume.get("any_of") and not any((Path(output) / arm_id / n).is_file() for n in resume["any_of"]):
            missing.append("a stage file or done-marker")
        if resume.get("require_resume", True) and missing:
            raise RuntimeError(f"Resume required for {arm_id} but missing {missing}; refusing a silent fresh restart")
    return restored


def _expand(text, values):
    return _PLACEHOLDER.sub(lambda m: str(values[m.group(1)]), text)


def _check_imports(release, source):
    for name in release["embedded_files"]:
        if name.endswith(".py"):
            compile((source / name).read_bytes(), name, "exec")
    for name in release["embedded_files"]:
        if name.startswith("src/molgap/") and name.endswith(".py"):
            importlib.import_module(name[4:-3].replace("/", ".").removesuffix(".__init__"))
    if any(n.startswith("src/molgap/") for n in release["embedded_files"]):
        outside = [n for n, m in sys.modules.items() if n.split(".")[0] == "molgap" and getattr(m, "__file__", None)
                   and not Path(m.__file__).resolve().is_relative_to(source)]
        if outside:
            raise ValueError(f"molgap modules resolved outside the embedded source: {outside[:5]}")
    print(f"Embedded source imports verified ({len(release['arms'])} arm entries compiled)", flush=True)


def _run_lane(release, source, mounts, output, deadline, gpu, build, procs, out):
    """Run one arm's stages in order on its own card; a multi-stage arm skips stages marked done."""
    arm = release["arms"][gpu]
    multi, root = "stages" in arm, output / arm["arm_id"]
    for stage in arm.get("stages") or [{"name": "main", "args": arm["args"]}]:
        marker, arm_out = root / f"stage_{stage['name']}.done", (root / stage["name"] if multi else root)
        if multi and marker.exists():
            continue
        wall = deadline - time.time() - release["startup_seconds"]
        if wall <= 0:  # out of budget: pause the lane, never fail it
            out.update(exit_code=2, paused=True, complete=False)
            return
        arm_out.mkdir(parents=True, exist_ok=True)
        ready = output / f"{arm['arm_id']}.ready"
        ready.unlink(missing_ok=True)
        values = {"out": output, "arm_out": arm_out, "wall_seconds": wall, "ready_file": ready, "source": source,
                  **{f"dataset:{k}": v for k, v in mounts.items()}}
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONHASHSEED="42", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                   PYTHONPATH=os.pathsep.join(str(source / p) for p in arm["pythonpath"]), **arm["env"])
        command = [sys.executable, "-u", str(source / stage.get("entry", arm["entry"])), *(_expand(a, values) for a in stage["args"])]
        building = any("{ready_file}" in a for a in stage["args"])
        print(f"Launching GPU {gpu} {arm['arm_id']}/{stage['name']} (wall budget {wall / 3600:.2f} h)", flush=True)
        with build if building else contextlib.nullcontext():  # one data build at a time
            procs[gpu] = proc = subprocess.Popen(command, env=env, start_new_session=True)
            limit = time.time() + release["startup_seconds"]
            while building and not ready.exists() and proc.poll() is None and time.time() < limit:
                time.sleep(2)
        code = proc.wait()
        with contextlib.suppress(OSError, AttributeError):  # stray workers must not hold the card for the next stage
            os.killpg(proc.pid, 9)
        paused = code == 2 or (code == 0 and any((arm_out / n).is_file() for n in ("PAUSED.json", "pause_receipt.json")))
        out.update(exit_code=code, paused=paused, complete=code == 0 and not paused)
        if code or paused:
            return
        if multi:
            marker.write_text("done\n")


def _launch_arms(release, source, mounts, output, started):
    deadline = started + release["wall_cap_hours"] * 3600 - release["slack_seconds"]
    procs, build = {}, threading.Lock()
    status = {a["arm_id"]: {"exit_code": 0, "paused": False, "complete": True} for a in release["arms"]}

    def lane(gpu, arm_id):
        try:
            _run_lane(release, source, mounts, output, deadline, gpu, build, procs, status[arm_id])
        except Exception as error:  # a broken lane never stops the other one
            status[arm_id].update(exit_code=1, paused=False, complete=False, error=repr(error))

    threads = [threading.Thread(target=lane, args=(gpu, a["arm_id"]), daemon=True) for gpu, a in enumerate(release["arms"])]
    try:
        for step in ("start", "join"):
            for thread in threads:
                getattr(thread, step)()
    finally:
        for proc in procs.values():
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
    return status


def run_kernel(release, argv, root="/kaggle"):
    started, check = time.time(), list(argv) == ["--check-imports"]
    gpus = []
    if not check:
        if not release.get("cpu"):  # a CPU route test has no card to check
            gpus = [n.strip() for n in subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True, encoding="utf-8", errors="replace").strip().splitlines()]
            print("GPU allocation:", gpus, flush=True)
            if gpus != ["Tesla T4", "Tesla T4"]:
                raise RuntimeError(f"Expected exactly two Tesla T4 GPUs, observed {gpus}")
        for item in release["pip_packages"]:
            if importlib.util.find_spec(item["module"]) is None:
                subprocess.run([sys.executable, "-m", "pip", "install", item["spec"]], check=True)
    with tempfile.TemporaryDirectory(prefix="molgap-src-") as temp:
        source = Path(temp).resolve()
        with tarfile.open(fileobj=io.BytesIO(base64.b85decode(release["payload"])), mode="r:gz") as bundle:
            for member in bundle.getmembers():
                path = (source / member.name).resolve()
                if not member.isfile() or not path.is_relative_to(source):
                    raise ValueError(f"Unexpected embedded source member: {member.name}")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(bundle.extractfile(member).read())
        sys.path[:0] = [str(source / "src")]
        if check:
            return _check_imports(release, source)
        input_root, mounts = Path(root) / "input", {}
        for alias, ds in release["datasets"].items():
            mounts[alias] = _mount(ds["ref"], ds.get("witness"), input_root)
            if ds.get("witness_digest"):
                from molgap.training_reproducibility import sha256_file
                if sha256_file(mounts[alias] / ds["witness"]) != ds["witness_digest"]:
                    raise ValueError(f"Dataset witness differs from the release: {alias}")
        output = Path(root) / "working" / release["run_name"]
        output.mkdir(parents=True, exist_ok=True)
        restored = restore_resume_files(release["arms"], input_root, output)
        (output / "run_provenance.json").write_text(json.dumps(
            {k: v for k, v in release.items() if k != "payload"} | {"gpus": gpus, "restored": restored}, indent=2))
        status = _launch_arms(release, source, mounts, output, started)
        (output / "status.json").write_text(json.dumps({"status": status, "elapsed_s": time.time() - started,
                                                        "paused": any(s["paused"] for s in status.values())}, indent=2))
        if any(s["exit_code"] not in (0, 2) for s in status.values()):
            raise RuntimeError(f"Arm failed: {status}")


_BOOTSTRAP = (_mount, restore_resume_files, _expand, _check_imports, _run_lane, _launch_arms, run_kernel)
_KERNEL_HEADER = ("import base64\nimport contextlib\nimport importlib.util\nimport io\nimport json\nimport os\nfrom pathlib import Path\n"
                  "import re\nimport shutil\nimport subprocess\nimport sys\nimport tarfile\nimport tempfile\nimport threading\nimport time\n\n"
                  f"_PLACEHOLDER = re.compile({_PLACEHOLDER.pattern!r})\n\n\n")


# ---------------------------------------------------------------- staging and submission
def _normalize_arm(arm: dict, owner: str, aliases: set[str]) -> dict:
    arm_id = str(arm.get("arm_id", ""))
    if not _ID_RE.fullmatch(arm_id):
        raise ValueError(f"Invalid arm_id: {arm_id!r}")
    entry = _clean_rel(arm["entry"], "entry")
    resume = dict(arm.get("resume") or {})
    if "kernel" in resume and "dataset" in resume:
        raise ValueError(f"Arm {arm_id} combines kernel and dataset resume sources")
    for mode in ("kernel", "dataset"):
        if mode in resume:
            resume.update(mode=mode, source=resume.pop(mode))
    mode = resume.setdefault("mode", "fresh")
    if mode not in {"fresh", "kernel", "dataset"}:
        raise ValueError(f"Arm {arm_id}: unknown resume mode {mode!r}")
    if mode != "fresh":
        source = str(resume.get("source") or "")
        resume["source"] = source if "/" in source else f"{owner}/{source}"
        if not _DATASET_RE.fullmatch(resume["source"]):
            raise ValueError(f"Arm {arm_id}: invalid resume source {source!r}")
        resume.setdefault("required_files", ["last_checkpoint.pt", "train_log.jsonl"])
        resume.setdefault("optional_files", ["best_ema.pt"])
        resume.setdefault("require_resume", True)
        if mode == "kernel" and resume.get("local_dir"):
            raise ValueError(f"Arm {arm_id}: local_dir upload applies only to dataset resume")
    args = [str(a) for a in arm.get("args", [])]
    stages = [{"name": str(s["name"]), "args": [str(a) for a in s.get("args", [])],
               **({"entry": _clean_rel(s["entry"], "entry")} if s.get("entry") else {})} for s in arm["stages"]] if "stages" in arm else None
    if stages is not None:  # run in order on the arm's card; each stage keeps its files in <arm>/<stage>/
        names = [s["name"] for s in stages]
        if not names or len(set(names)) != len(names) or not all(_ID_RE.fullmatch(n) for n in names):
            raise ValueError(f"Arm {arm_id}: stages need unique names such as A, B")
        if mode != "fresh":  # resume restores every stage's files and done-markers; one of them must exist
            files = [f"stage_{n}.done" for n in names] + [f"{n}/{f}" for n in names for f in (*resume["required_files"], *resume["optional_files"])]
            resume.update(required_files=[], optional_files=files, any_of=files)
    for text in args + [a for s in stages or () for a in s["args"]]:
        for key in re.findall(r"\{dataset:([^}]*)\}", text):
            if key not in aliases:
                raise ValueError(f"Arm {arm_id}: unknown dataset alias {key!r}")
    env = {str(k): str(v) for k, v in (arm.get("env") or {}).items()}
    entries = [entry] + [s["entry"] for s in stages or () if "entry" in s]
    pythonpath = ["src", *(str(PurePosixPath(e).parent) for e in entries)] + [_clean_rel(p, "pythonpath") for p in arm.get("pythonpath", [])]
    return {"arm_id": arm_id, "entry": entry, "args": args, "env": env, "pythonpath": list(dict.fromkeys(pythonpath)),
            "resume": resume, **({"stages": stages} if stages is not None else {})}


def build_source_archive(repo_root: Path, lanes: list) -> tuple[bytes, list[str], list[str]]:
    """Deterministic tar.gz (mtime 0, LF text) of each (roots, script_dirs) lane plus its import closure and third-party imports."""
    from .source_dependencies import discover_source_dependencies
    closures = [discover_source_dependencies(repo_root, roots, search_paths=dirs) for roots, dirs in lanes if roots]
    names = sorted({n for c in closures for n in c.source_files})
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", compresslevel=6, mtime=0) as packed, \
            tarfile.open(fileobj=packed, mode="w", format=tarfile.PAX_FORMAT) as bundle:
        for name in names:
            data = (repo_root / name).read_bytes()
            if PurePosixPath(name).suffix in TEXT_SUFFIXES:
                data = data.replace(b"\r\n", b"\n")
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            bundle.addfile(info, io.BytesIO(data))
    return buffer.getvalue(), names, sorted({m for c in closures for m in c.external_modules})


def _git(repo_root: Path, *args: str) -> str | None:
    try:
        return subprocess.check_output(["git", *args], cwd=repo_root, text=True, encoding="utf-8", errors="replace", stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def stage_dual_t4_bundle(manifest: dict, output: Path, *, repo_root: Path, allow_dirty: bool = False,
                         allow_idle_gpu: bool = False, check_imports: bool = True, cpu: bool = False) -> dict:
    """Write kernel/{kernel.py,kernel-metadata.json} + build_receipt.json for one or two arms. Never contacts Kaggle.

    cpu: a route test with no accelerator (one or two arms, short slack and startup, no T4 check)."""
    from .experiment_package import _sha
    from .training_reproducibility import atomic_json, sha256_file
    repo_root, output = Path(repo_root).resolve(), Path(output)
    owner, slug = str(manifest["owner"]), str(manifest["slug"])
    if not _SLUG_RE.fullmatch(slug):
        raise ValueError(f"Kernel slug must be 6-50 chars of [A-Za-z0-9_-]: {slug!r}")
    raw_arms = list(manifest.get("arms") or [])
    if len(raw_arms) != 2 and not (len(raw_arms) == 1 and (allow_idle_gpu or cpu)) or not raw_arms:
        raise ValueError(f"Dual-T4 needs exactly 2 arms (got {len(raw_arms)}); 1 arm requires allow_idle_gpu")
    datasets = {k: dict(v) for k, v in DATA_PRESETS.get(manifest.get("data_preset") or "", {}).items()}
    if manifest.get("data_preset") and manifest["data_preset"] not in DATA_PRESETS:
        raise ValueError(f"Unknown data_preset {manifest['data_preset']!r}")
    datasets.update({k: dict(v) for k, v in (manifest.get("datasets") or {}).items()})
    for ds in datasets.values():
        ds["ref"] = ds["ref"] if "/" in ds["ref"] else f"{owner}/{ds['ref']}"
    arms = [_normalize_arm(a, owner, set(datasets)) for a in raw_arms]
    if len({a["arm_id"] for a in arms}) != len(arms):
        raise ValueError("Duplicate arm_id")
    commit, dirty = _git(repo_root, "rev-parse", "HEAD"), _git(repo_root, "status", "--porcelain")
    dirty = dirty is None or bool(dirty)
    if dirty and not allow_dirty:
        raise ValueError("Commit the experiment before staging (or pass allow_dirty for a dry run)")
    if output.exists() and next(output.iterdir(), None) is not None:
        raise ValueError(f"Refusing to overwrite non-empty {output}")
    lanes = [([a["entry"], *(s["entry"] for s in a.get("stages", ()) if "entry" in s)], [p for p in a["pythonpath"] if p != "src"])
             for a in arms]
    refs = {r for ds in datasets.values() for shard in _local_shards(ds["ref"].split("/")[-1]) for r in package_check.pickle_refs(shard)}
    pickled, pickled_external = package_check.shard_sources(refs, repo_root)
    needed = [p for ds in datasets.values() for p in DATASET_SOURCES.get(ds["ref"].split("/")[-1], ())] + pickled
    lanes.append((list(dict.fromkeys([_clean_rel(p, "extra source") for p in manifest.get("extra_source_files", [])] + needed  # a file named twice is one file
                  + (["src/molgap/training_reproducibility.py"] if any(d.get("witness_digest") for d in datasets.values()) else []))),
                  sorted({p for _, dirs in lanes for p in dirs})))
    missing = [r for roots, _ in lanes for r in roots if not (repo_root / r).is_file()]
    if missing:
        raise ValueError(f"Missing source files: {missing}")
    archive, names, external = build_source_archive(repo_root, lanes)
    external = sorted({*external, *pickled_external})
    packages = list(manifest.get("pip_packages") or [])
    packages += [{"module": m, "spec": KAGGLE_MISSING[m]} for m in external if m in KAGGLE_MISSING and m not in {p["module"] for p in packages}]
    index = package_check.image_index()
    if lost := package_check.not_in_image(external, {p["module"] for p in packages}, index):
        raise ValueError(f"Not in the source, the Kaggle image (platforms/kaggle/image_packages.txt) or pip_packages (add module and spec to the lane's pip_packages): {lost}")
    texts = [t for a in arms for t in (*a["args"], *(x for s in a.get("stages", ()) for x in s["args"]))]
    if bad := [r for t in texts for r in re.findall(r"\{source\}/([^\s'\"]+)", t) if r not in names]:
        raise ValueError(f"Argument paths under {{source}} are not embedded (list them in extra_source_files): {bad}")
    release = {"owner": owner, "slug": slug, "run_name": manifest.get("run_name") or re.sub(r"[^A-Za-z0-9_-]", "_", slug),
               "wall_cap_hours": float(manifest.get("wall_cap_hours", 11.0)),
               "slack_seconds": float(manifest.get("slack_seconds", 120 if cpu else 1200)),
               "startup_seconds": float(manifest.get("startup_seconds", 60 if cpu else 900)), "cpu": cpu,
               "pip_packages": packages, "datasets": datasets, "arms": arms,
               "embedded_files": names, "archive_digest": _sha(archive), "source_commit": commit, "source_dirty": dirty,
               "payload": base64.b85encode(archive).decode("ascii")}
    kernel = (_KERNEL_HEADER + "\n\n".join(inspect.getsource(f) for f in _BOOTSTRAP)
              + f"\n\nRELEASE = {release!r}\n\nif __name__ == '__main__':\n    run_kernel(RELEASE, sys.argv[1:])\n")
    compile(kernel, "kernel.py", "exec")
    (output / "kernel").mkdir(parents=True, exist_ok=True)
    (output / "kernel" / "kernel.py").write_text(kernel, encoding="utf-8", newline="\n")
    probe, clean = "", {"status": "SKIPPED"}
    if check_imports:  # a clean interpreter holding only the image's packages and the lane's pip_packages, never this venv
        command, label = package_check.clean_python({m for m in external if m not in {p["module"] for p in packages}},
                                                    [p["spec"] for p in packages], index=index)
        run = subprocess.run([*command, str(output / "kernel" / "kernel.py"), "--check-imports"], capture_output=True, text=True, encoding="utf-8", errors="replace")
        if run.returncode:
            raise RuntimeError(f"Embedded source failed its import check in the clean env {label}:\n{run.stdout[-800:]}\n{run.stderr[-2000:]}")
        probe = run.stdout.strip()
        entries = sorted({e for a in arms for e in (a["entry"], *(s["entry"] for s in a.get("stages", ()) if "entry" in s))})
        with tempfile.TemporaryDirectory(prefix="molgap-clean-") as temp, tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as bundle:
            for member in bundle.getmembers():
                (Path(temp) / member.name).parent.mkdir(parents=True, exist_ok=True)
                (Path(temp) / member.name).write_bytes(bundle.extractfile(member).read())
            if problems := package_check.check_entries(command, Path(temp), entries, sorted({p for a in arms for p in a["pythonpath"]})):
                raise RuntimeError(f"Entry scripts cannot import from the packed source in the clean env {label}; not pushing:\n" + "\n".join(problems))
        clean = {"status": "PASSED", "env": label, "image_packages": package_check.IMAGE_FILE.name, "pickled_project_files": pickled}
    sources = lambda mode: sorted({a["resume"]["source"] for a in arms if a["resume"]["mode"] == mode})  # noqa: E731
    metadata = {"id": f"{owner}/{slug}", "title": manifest.get("title") or slug, "code_file": "kernel.py",
                "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": not cpu, "enable_tpu": False,
                "enable_internet": True, "dataset_sources": sorted({d["ref"] for d in datasets.values()} | set(sources("dataset"))),
                "kernel_sources": sources("kernel"), "competition_sources": [], "model_sources": []}
    atomic_json(output / "kernel" / "kernel-metadata.json", metadata)
    receipt = {"status": "STAGED", "pushed": False, "kernel": metadata["id"], "accelerator": "cpu" if cpu else ACCELERATOR, "cpu": cpu,
               "arms": [{k: a[k] for k in ("arm_id", "entry", "resume")} for a in arms], "idle_gpu": len(arms) == 1 and not cpu, "wall_cap_hours": release["wall_cap_hours"],
               "archive_digest": release["archive_digest"], "source_commit": commit, "source_dirty": dirty,
               "embedded_files": names, "import_check": probe, "clean_check": clean, "kernel_py_digest": sha256_file(output / "kernel" / "kernel.py"),
               "metadata_digest": sha256_file(output / "kernel" / "kernel-metadata.json"), "staged_at": _now()}
    atomic_json(output / "build_receipt.json", receipt)
    return receipt


def submit_dual_t4_bundle(stage_dir: Path, *, credentials: Path | None = None, profile_path: Path | None = DEFAULT_PROFILE,
                          key_dir: Path | None = None, min_quota_hours: float | None = None, execute: bool = False,
                          new_push: bool = False, _api_for=None, _push=None) -> tuple[dict, int]:
    """Verify a staged bundle, upload local resume datasets, then push on Dual T4 (execute=False: plan only).

    Pushed once per stage dir (push_intent.json is written just before the POST); new_push pushes another version.
    Never starts a run beside a live one. The quota check is on by default (the kernel's wall cap); 0 skips it."""
    from .training_reproducibility import atomic_json, sha256_file
    stage_dir = Path(stage_dir)
    receipt = json.loads((stage_dir / "build_receipt.json").read_text(encoding="utf-8"))
    for name, key in (("kernel.py", "kernel_py_digest"), ("kernel-metadata.json", "metadata_digest")):
        if sha256_file(stage_dir / "kernel" / name) != receipt[key]:
            return {"status": "BLOCKED", "reason": f"kernel/{name} changed after staging"}, 2
    min_quota_hours = float(receipt.get("wall_cap_hours", 11.0)) if min_quota_hours is None else min_quota_hours
    uploads: dict[str, list[dict]] = {}
    for arm in receipt["arms"]:
        if arm["resume"].get("mode") == "dataset" and arm["resume"].get("local_dir"):
            uploads.setdefault(arm["resume"]["source"], []).append(arm)
    intent_path = stage_dir / "push_intent.json"
    intent = (json.loads(intent_path.read_text(encoding="utf-8")) if intent_path.exists()
              else {"state": "UNKNOWN"} if (stage_dir / "push_receipt.json").exists() else None)  # pushed before intents existed
    plan = {"kernel": receipt["kernel"], "arms": [a["arm_id"] for a in receipt["arms"]], "idle_gpu": receipt["idle_gpu"],
            "resume_uploads": sorted(uploads), "min_quota_hours": min_quota_hours, "push_state": intent and intent["state"],
            "clean_check": (receipt.get("clean_check") or {}).get("status")}
    if not execute:
        return {"status": "DRY_RUN", **plan}, 0
    if plan["clean_check"] != "PASSED":  # nothing leaves this machine unless a clean interpreter imported the packed source
        return {"status": "BLOCKED", "reason": "this stage has no passed clean-environment import check; stage it again with imports checked", **plan}, 2
    if intent is not None and not new_push:
        done = intent["state"] == "SUBMITTED"
        return {"status": "ALREADY_PUSHED" if done else "PUSH_STATE_UNKNOWN", **plan, "intent": intent,
                "next": "run status or retrieve; to resume or push another version, check the kernel first and add --new-push"}, 0 if done else 1
    from .common.kaggle import connect_kaggle, dataset_status, kernel_source
    owner = receipt["kernel"].split("/")[0]
    connect = _api_for or (lambda who: connect_kaggle(resolve_owner_credentials(
        who, credentials if who == owner else None, profile_path=profile_path, key_dir=key_dir)))
    cred = resolve_owner_credentials(owner, credentials, profile_path=profile_path, key_dir=key_dir)
    api = connect(owner)  # never start a second run beside a live one, from this or any other stage dir
    if kernel_source(api, receipt["kernel"]) is not None and (
            live := str(api.kernels_status(receipt["kernel"]).status).split(".")[-1]) not in {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"}:
        return {"status": "BLOCKED", "reason": f"{receipt['kernel']} is {live}, not finished; wait for it", **plan}, 2
    if min_quota_hours > 0 and not receipt.get("cpu"):  # a CPU job draws no GPU quota
        import requests
        from .common.kaggle import _quota
        http, values = requests.Session(), json.loads(cred.read_text(encoding="utf-8"))
        http.auth = (values["username"], values["key"])
        plan["quota"] = _quota(http, min_quota_hours)
    for ref, arms in sorted(uploads.items()):
        api = connect(ref.split("/")[0])
        names = sorted({PurePosixPath(n).name for a in arms for n in a["resume"]["required_files"] + a["resume"]["optional_files"]})
        result, code = upload_private_dataset(
            slug=ref, mounts=[f"{a['arm_id']}={a['resume']['local_dir']}" for a in arms], includes=names,
            require_paths=[f"{a['arm_id']}/{n}" for a in arms for n in a["resume"]["required_files"]],
            update=dataset_status(api, ref) is not None, execute=True, _api=api)
        plan.setdefault("uploads", {})[ref] = result
        if code:
            return {"status": "RESUME_UPLOAD_FAILED", **plan}, 1
    if intent is not None:  # keep the earlier push records beside the new ones
        n = 1 + len(list(stage_dir.glob("push_intent.*.json")))
        for stem in ("push_intent", "push_receipt"):
            if (stage_dir / f"{stem}.json").exists():
                (stage_dir / f"{stem}.json").replace(stage_dir / f"{stem}.{n}.json")
    from .kaggle_accelerator_push import push_kernel_with_accelerator
    record = {"state": "POSTING", "kernel": receipt["kernel"], "kernel_py_digest": receipt["kernel_py_digest"], "at": _now()}
    push = (_push or push_kernel_with_accelerator)(package_dir=stage_dir / "kernel", credential_path=cred, accelerator=receipt.get("accelerator", ACCELERATOR),
                                                   _before_post=lambda: atomic_json(intent_path, record))  # a crash leaves POSTING
    atomic_json(stage_dir / "push_receipt.json", push)  # keep the answer even if the read-back below fails
    if receipt.get("cpu") and push.get("status") == "submitted":  # read the settings back: a CPU test that got a GPU or went public is RECONCILE, cancelled by hand
        for _ in range(12):  # a new kernel can take a minute to show up
            found = kernel_source(api, receipt["kernel"])
            if found is not None:
                break
            time.sleep(5)
        if found is None:
            push["settings_ok"] = False
            push["next_action"] = f"Kaggle does not list {receipt['kernel']} a minute after the push: check kaggle.com, cancel any run by hand"
        else:
            meta = found.metadata
            seen = push["kernel_settings"] = {"enable_gpu": bool(meta.enable_gpu), "machine_shape": meta.machine_shape or None,
                                              "is_private": bool(meta.is_private), "version": meta.current_version_number}
            push["settings_ok"] = seen["is_private"] and not seen["enable_gpu"]
            if not push["settings_ok"]:
                push["next_action"] = f"Kaggle shows {receipt['kernel']} with settings {seen}, not the staged ones: cancel its run by hand at kaggle.com"
    atomic_json(stage_dir / "push_receipt.json", push)
    bad = push.get("settings_ok") is False or any(push.get(k) for k in ("invalid_dataset_sources", "invalid_kernel_sources", "identity_conflicts",
                                    "reconciliation_required"))
    atomic_json(intent_path, {**record, "state": "UNKNOWN" if bad else "SUBMITTED", "version_number": push.get("version_number")})
    return {"status": "PUSH_NEEDS_RECONCILIATION" if bad else "SUBMITTED", **plan, "push": push}, 1 if bad else 0

# ---------------------------------------------------------------- retrieval summary
def _scalars(value: dict) -> dict:
    return {k: v for k, v in value.items() if v is None or isinstance(v, (str, int, float, bool))}


def _log_summary(path: Path) -> dict:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    best = {}
    for index, record in enumerate(records):
        if not isinstance(record, dict): continue
        for key, value in record.items():
            if key.startswith(("dev_", "val_", "development_", "best_development_")) and isinstance(value, (int, float)) and not isinstance(value, bool) and value == value and abs(value) != float("inf"):
                if key not in best or value < best[key]["min"]:
                    best[key] = {"min": value, "epoch": record.get("epoch", record.get("metric_pass", index))}
    return {"records": len(records), "final": _scalars(records[-1]) if records else None, "best": best}


def summarize_retrieved_tree(root: Path, *, write: bool = False) -> dict:
    """Compact, model-agnostic summary of a downloaded kernel tree (status, pauses, gates, checkpoints, logs)."""
    root, arms, runs = Path(root), {}, []
    for path in sorted(root.rglob("status.json")):
        runs.append({"path": path.relative_to(root).as_posix(), **json.loads(path.read_text(encoding="utf-8"))})
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        arm = arms.setdefault(path.parent.relative_to(root).as_posix(), {})
        if path.name in {"PAUSED.json", "pause_receipt.json", "completion.json"} or re.fullmatch(r"gate.*\.json", path.name):
            arm.setdefault("records", {})[path.name] = _scalars(json.loads(path.read_text(encoding="utf-8")))
        elif path.suffix == ".pt":
            arm.setdefault("checkpoints", {})[path.name] = path.stat().st_size
        elif path.name == "train_log.jsonl":
            arm["train_log"] = _log_summary(path)
        elif path.name == "run_provenance.json":
            prov = json.loads(path.read_text(encoding="utf-8"))
            arm["provenance"] = {k: prov.get(k) for k in ("slug", "source_commit", "source_dirty", "archive_digest", "gpus")}
    summary = {"root": str(root), "runs": runs, "arms": {k: v for k, v in arms.items() if v}}
    if write:
        (root / "_summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8")
    return summary
