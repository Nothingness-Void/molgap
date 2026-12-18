"""Source-bound CPU diagnostics; not scientific admission.

This file also serves as the isolated stdlib bootstrap. Family imports happen
only in a fresh -I -S interpreter after installing the unpacked-source guard.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.abc
import importlib.machinery
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
from contextvars import ContextVar

__all__ = ["run_experiment_preflight", "validate_real_shard_manifest"]


def require(condition, message):
    # Self-contained: this file is copied alone into the isolated worker.
    if not condition:
        raise ValueError(message)


MANIFEST_FORMAT = "molgap-real-shard-preflight-manifest-v1"
REPORT_FORMAT = "molgap-experiment-preflight-v1"
LOADER_MODE = "loader-only-v1"
MODEL_MODE = "gptrans-model-smoke-v1"
MODEL_CHECKS = ("forward_checked", "backward_checked", "optimizer_step_checked", "checkpoint_roundtrip_checked")
CHECKS = ("package_verified", "shard_verified", "loader_batch_built", *MODEL_CHECKS)
# Observation fields shared by the worker response and every per-arm report.
OBSERVATIONS = {"shard_verified": False, "loader_batch_built": False, **{key: False for key in MODEL_CHECKS},
                "initial_state_checked": False, "initial_state_sha256": None, "normalized_gap_l1": None,
                "import_origins": {}, "batches": {}, "device": None, "scope": None, "error": None}
TOPOLOGY_FAMILIES = {("neural_atom_k1", "1"), ("edge_state_gps", "1")}
RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(10)), *(f"LPT{i}" for i in range(10))}
LIMITATIONS = [
    "CPU diagnostic only; loader-only is the default and model smoke is opt-in.",
    "Frozen loader worker count is set to zero for isolated CPU inspection.",
    "No training, platform submission, scientific acceptance or downstream authority.",
    "Source and packed pickle inputs must be trusted; isolation is not a security sandbox.",
    "Manifest identities bind declarations, not independent scientific provenance.",
    "K1/EdgeState loader checks cover one selected topology shard per role, not the full dataset.",
]


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "Duplicate JSON key")
        result[key] = value
    return result


def _load(raw):
    result = json.loads(raw, object_pairs_hook=_unique)
    require(type(result) is dict and _canonical(result) == raw,
            "Expected canonical JSON object (no newline or duplicate keys)")
    return result


def _fields(value, names):
    require(type(value) is dict and set(value) == set(names.split()), "Unexpected manifest fields")


def _digest(value):
    require(type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None, "Expected lowercase SHA256")


def _family(arm):
    return (arm["family"]["name"], arm["family"]["version"]) if arm else None


def _relative(name):
    require(type(name) is str and name and "\\" not in name and ":" not in name
            and not PurePosixPath(name).is_absolute(), "Unsafe relative path")
    for part in name.split("/"):
        require(not (part in {"", ".", ".."} or part.endswith((".", " "))
                     or any(ord(c) < 32 or c in '<>"|?*' for c in part)
                     or part.split(".")[0].upper() in RESERVED_NAMES), "Unsafe relative path component")
    return name


def _no_links(path):
    for part in (path, *path.parents):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        require(not (stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400),
                "Symlink/junction/reparse paths are forbidden")


def _regular(path):
    _no_links(path)
    require(stat.S_ISREG(path.stat().st_mode), "Expected regular file")
    return path


def _under(root, name):
    path = root / _relative(name)
    _no_links(path)
    require(path.resolve().is_relative_to(root.resolve()), "Path escaped root")
    return path


def _atomic(path, value):
    temporary = None
    failure = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".preflight-", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(_canonical(value))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException as error:
        failure = error
        raise
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError as cleanup:
                if failure is None:
                    raise
                failure.cleanup_error = cleanup
                if hasattr(failure, "add_note"):
                    failure.add_note("Temporary preflight cleanup failed: " + type(cleanup).__name__)


def validate_real_shard_manifest(spec, manifest_path, expected_sha256):
    """Validate authorization declarations, not files or loader success.

    A trusted caller must pin the digest separately. Each entry repeats exactly
    its arm's data identity and lists only authorized train/development files.
    Arms may be omitted; omitted arms remain MISSING_REAL_SHARD.
    """
    from .experiment_spec import ExperimentSpec
    from .screen_policy import canonical_fingerprint

    if type(spec) is not ExperimentSpec:
        raise TypeError("Expected exactly ExperimentSpec")
    _digest(expected_sha256)
    raw = _regular(Path(manifest_path).absolute()).read_bytes()
    require(_sha(raw) == expected_sha256, "Shard manifest digest mismatch")
    manifest = _load(raw)
    _fields(manifest, "format spec_identity arms")
    require(manifest["format"] == MANIFEST_FORMAT and manifest["spec_identity"] == spec.identity,
            "Shard manifest format/spec identity mismatch")
    require(type(manifest["arms"]) is list, "Expected manifest arms array")
    arms = {arm["arm_id"]: arm for arm in spec.to_dict()["arms"]}
    seen = set()
    for entry in manifest["arms"]:
        _fields(entry, "arm_id arm_identity data kind fixed_manifest files")
        arm_id = entry["arm_id"]
        require(type(arm_id) is str and arm_id in arms and (arm_id not in seen), "Unknown or duplicate shard arm")
        seen.add(arm_id)
        arm = arms[arm_id]
        require(entry["arm_identity"] == canonical_fingerprint(arm) and entry["data"] == arm["data"],
                "Shard arm/data identity mismatch")
        require(entry["kind"] == "real-packed-pcqm", "Only explicitly authorized real packed shards are supported")
        _fields(entry["fixed_manifest"], "path sha256")
        _relative(entry["fixed_manifest"]["path"])
        _digest(entry["fixed_manifest"]["sha256"])
        require(type(entry["files"]) is list and entry["files"], "Missing real shard files")
        roles = {role["role"] for role in arm["data"]["roles"]}
        paths = {entry["fixed_manifest"]["path"].casefold()}
        observed_roles = set()
        for item in entry["files"]:
            _fields(item, "path sha256 bytes role")
            name = _relative(item["path"])
            _digest(item["sha256"])
            require(type(item["bytes"]) is int and (not item["bytes"] <= 0), "Invalid shard byte count")
            require(type(item["role"]) is str and item["role"] in roles & {"train", "development"},
                    "Protected or undeclared role")
            require(name.casefold() not in paths, "Duplicate/case-colliding shard path")
            paths.add(name.casefold())
            observed_roles.add(item["role"])
        require(observed_roles == roles, "Incomplete authorized role coverage")
        require(_family(arm) not in TOPOLOGY_FAMILIES or len(entry["files"]) == len(roles),
                "Select exactly one topology shard per role")
    return manifest


def _unpack(package, root, *, archive_bytes=None):
    """Defense in depth after the existing package verifier; never extractall."""
    seen = set()
    archive_args = ({"fileobj": io.BytesIO(archive_bytes)} if archive_bytes is not None
                    else {"name": package / "source.tar.gz"})
    with tarfile.open(mode="r:gz", **archive_args) as archive:
        for member in archive:
            name = _relative(member.name)
            require(member.type in {tarfile.REGTYPE, tarfile.AREGTYPE} and member.sparse is None
                    and not member.linkname and name.casefold() not in seen, "Unsafe or duplicate archive member")
            seen.add(name.casefold())
            target = _under(root, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            stream = archive.extractfile(member)
            require(stream is not None, "Missing archive member stream")
            with stream, target.open("xb") as handle:
                shutil.copyfileobj(stream, handle)


def _stage_files(entry, root, destination):
    _no_links(root)
    if not root.is_dir():
        raise FileNotFoundError("Real shard root missing")
    for item in [entry["fixed_manifest"], *entry["files"]]:
        source = _regular(_under(root, item["path"]))
        target = _under(destination, item["path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        require(_file_sha(target) == item["sha256"], "Real shard file hash mismatch")
        require("bytes" not in item or target.stat().st_size == item["bytes"], "Real shard file size mismatch")


class _PackageOnly(importlib.abc.MetaPathFinder):
    def __init__(self, root):
        self.root = root.resolve()

    def find_spec(self, fullname, path=None, target=None):
        if fullname != "molgap" and not fullname.startswith("molgap."):
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or not spec.origin or not Path(spec.origin).resolve().is_relative_to(self.root):
            raise ImportError(f"Host/missing package import rejected: {fullname}")
        if spec.submodule_search_locations is not None and any(
            not Path(p).resolve().is_relative_to(self.root) for p in spec.submodule_search_locations
        ):
            raise ImportError(f"Host package search path rejected: {fullname}")
        return spec


def _origins(root):
    observed = {}
    for name, module in list(sys.modules.items()):
        if name == "molgap" or name.startswith("molgap."):
            path = getattr(module, "__file__", None)
            origin = getattr(getattr(module, "__spec__", None), "origin", None)
            if (not path or not origin or Path(path).resolve() != Path(origin).resolve()
                    or not Path(path).resolve().is_relative_to(root.resolve())):
                raise ImportError(f"Host import pollution: {name}")
            observed[name] = Path(path).resolve().relative_to(root.resolve()).as_posix()
    return observed


def _exact_state(left, right):
    """Compare serialized diagnostic state without tolerances or coercion."""
    import numpy as np
    import torch

    if type(left) is not type(right):
        return False
    if torch.is_tensor(left):
        return (left.dtype == right.dtype and left.shape == right.shape
                and left.device == right.device
                and left.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
                == right.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    if isinstance(left, np.ndarray):
        return left.dtype == right.dtype and left.shape == right.shape and left.tobytes() == right.tobytes()
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_exact_state(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(_exact_state(a, b) for a, b in zip(left, right))
    return left == right


def _diagnostic_roundtrip(runtime, model, optimizer, scheduler, path, loader_generator):
    import random
    import numpy as np
    import torch

    def snapshot():
        return copy.deepcopy({
            "format": "molgap-diagnostic-checkpoint-v1",
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng": runtime.capture_rng_state(loader_generator=loader_generator),
        })

    expected = snapshot()
    runtime.atomic_torch_save(path, expected)
    loaded = runtime.torch_load_compat(path, map_location="cpu", weights_only=False)
    require(_exact_state(expected, loaded), "Diagnostic checkpoint serialized state mismatch")
    # Exercise restoration rather than loading over an already identical state.
    with torch.no_grad():
        for value in model.state_dict().values():
            if torch.is_tensor(value):
                value.zero_()
    if hasattr(optimizer, "state"):
        optimizer.state.clear()
    if hasattr(scheduler, "epoch"):
        scheduler.epoch = -999
    random.random()
    np.random.random()
    torch.rand(1)
    if loader_generator is not None:
        torch.rand(1, generator=loader_generator)
    model.load_state_dict(loaded["model"], strict=True)
    optimizer.load_state_dict(loaded["optimizer"])
    scheduler.load_state_dict(loaded["scheduler"])
    runtime.restore_rng_state(loaded["rng"], loader_generator=loader_generator)
    require(_exact_state(expected, snapshot()), "Diagnostic checkpoint restored state mismatch")


def _smoke_variant(arm):
    require(arm["family"] == {"name": "gptrans_t", "version": "1"}, "Unsupported model smoke family/version")
    require(arm["initialization"]["kind"] == "random", "Model smoke v1 requires declared random initialization")
    names = tuple((a["name"], a["version"]) for a in arm["addons"])
    dispatch = {(): "reference", (("pair_prenorm", "1"),): "pair_prenorm",
                (("centered_logits", "1"),): "centered_logits"}
    require(names in dispatch, "Unsupported model smoke addon dispatch")
    return dispatch[names]


def _model_smoke(runtime, arm, batch, stats, path, generator, result):
    import torch
    import torch.nn.functional as functional

    variant = _smoke_variant(arm)
    runtime.configure_fp32_determinism(arm["initialization"]["seed"])
    model = runtime._make_model(variant=variant).to("cpu")
    observed = runtime.model_state_sha256(model)
    result["initial_state_sha256"] = observed
    require(observed == arm["initialization"]["state_sha256"], "Declared random initial state hash mismatch")
    result["initial_state_checked"] = True
    optimizer = runtime.make_adamw_compat(
        model.parameters(), lr=runtime.LEARNING_RATE,
        weight_decay=runtime.WEIGHT_DECAY, fused=False, foreach=True)
    scheduler = runtime.FrozenEpochScheduler(optimizer)
    scheduler.step(0)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    mean, std = stats
    require(math.isfinite(mean) and math.isfinite(std) and (not std <= 0), "Invalid real training target statistics")
    execution = importlib.import_module("molgap.gptrans_execution_backend")
    execution.bind_model_layout(model)
    prediction = execution.prepared_forward(model, batch)
    target = (batch.y.view(-1).float() - mean) / std
    require(prediction.shape == target.shape and bool(torch.isfinite(prediction).all()),
            "Nonfinite or incorrectly shaped model output")
    loss = functional.l1_loss(prediction, target)
    require(bool(torch.isfinite(loss)), "Nonfinite normalized-gap-L1")
    result.update(forward_checked=True, normalized_gap_l1=float(loss.detach()))
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    require(gradients and all((bool(torch.isfinite(g).all()) for g in gradients)), "Missing or nonfinite gradients")
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), runtime.GRADIENT_CLIP)
    require(bool(torch.isfinite(norm)), "Nonfinite gradient norm")
    result["backward_checked"] = True
    optimizer.step()
    runtime.assert_finite_state_dict(model.state_dict(), label="diagnostic model")
    for state in optimizer.state.values():
        runtime.assert_finite_state_dict(state, label="diagnostic optimizer")
    result["optimizer_step_checked"] = True
    _diagnostic_roundtrip(runtime, model, optimizer, scheduler, path, generator)
    result["checkpoint_roundtrip_checked"] = True


def _error(exc):
    return {"type": type(exc).__name__, "message": str(exc)}


def _abs(path):
    return str(Path(path).absolute()) if path else None


def _dependency_paths():
    return sorted({sysconfig.get_path("purelib"), sysconfig.get_path("platlib")})


def _run_worker(workspace, request, timeout, check):
    """Copy only this infrastructure bootstrap, never host family source, and run it isolated."""
    bootstrap = workspace / "bootstrap.py"
    shutil.copyfile(Path(__file__), bootstrap)
    request_path, response_path = workspace / "request.json", workspace / "response.json"
    _atomic(request_path, request)
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith("PYTHON")}
    env.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
    with (workspace / "worker.log").open("wb") as log:
        child = subprocess.run([sys.executable, "-I", "-S", str(bootstrap), str(request_path), str(response_path)],
                               cwd=workspace, env=env, stdout=log, stderr=log, timeout=timeout, check=check)
    return child, response_path


def _worker(request):
    root = Path(request["source_root"])
    if any(name == "molgap" or name.startswith("molgap.") for name in sys.modules):
        raise ImportError("Bootstrap already imported host molgap")
    sys.path[:] = [str(root / "src"), *request["dependency_paths"], *sys.path]
    sys.meta_path.insert(0, _PackageOnly(root))
    result = {"status": "LOADER_FAILED", **copy.deepcopy(OBSERVATIONS)}

    def fixed_manifest():
        entry, data_root = request["entry"], Path(request["data_root"])
        return entry, data_root, _under(data_root, entry["fixed_manifest"]["path"])

    try:
        arm = request["arm"]
        family = _family(arm) or ("gptrans_t", "1")
        if family in TOPOLOGY_FAMILIES:
            require(request["mode"] == LOADER_MODE, "K1/EdgeState support is loader-only")
            topology = importlib.import_module("molgap.pcqm_topology")
            result["import_origins"] = _origins(root)
            entry, data_root, fixed = fixed_manifest()
            require(_file_sha(fixed) == entry["fixed_manifest"]["sha256"],
                    "Frozen topology manifest bytes changed after staging")
            result["batches"] = topology.inspect_selected_topology_shards(data_root, entry, arm)
            result["import_origins"] = _origins(root)
            result.update(status="PARTIAL_LOADER_VERIFIED_ONLY", shard_verified=True,
                          loader_batch_built=True, device="cpu", scope="selected-topology-shards")
            return result
        runtime = importlib.import_module("molgap.pcqm_gptrans_v4")
        result["import_origins"] = _origins(root)
        if (not all(callable(getattr(runtime, name, None)) for name in (
                "validate_fixed_assets", "_load_datasets", "_training_loader", "_development_loader"))
                or not isinstance(getattr(runtime, "MANIFEST_SHA256", None), str)):
            result.update(status="UNSUPPORTED_FAMILY_PREFLIGHT",
                          error={"type": "UnsupportedLoader", "message": "Frozen GPTrans loader contract absent"})
            return result
        entry, data_root, fixed = fixed_manifest()
        # Pinned frozen reference bytes prevent a synthetic pickle becoming a
        # real-shard observation merely by labeling it "real" in a manifest.
        require(_file_sha(fixed) == runtime.MANIFEST_SHA256, "Not the frozen real PCQM manifest")
        declared = [{"file": f["path"], "sha256": f["sha256"], "bytes": f["bytes"], "role": f["role"]}
                    for f in entry["files"]]
        actual = [{key: row[key] for key in ("file", "sha256", "bytes", "role")}
                  for row in json.loads(fixed.read_bytes())["geometry_shards"]]
        require(declared == actual, "Authorized shard list differs from frozen manifest")
        assets = runtime.validate_fixed_assets(data_root, fixed, verify_content=True)
        result["shard_verified"] = True
        runtime.LOADER_WORKERS = 0
        train_batch = stats = generator = None
        for role, paths in (("train", assets.train_paths), ("development", assets.development_paths)):
            graphs, shards = runtime._load_datasets(paths)
            require(len(graphs) == (runtime.TRAIN_ROWS if role == "train" else runtime.DEVELOPMENT_ROWS),
                    "Frozen loader row count mismatch")
            loader = (runtime._training_loader(graphs, epoch=0) if role == "train"
                      else runtime._development_loader(graphs))
            batch = next(iter(loader))
            import torch
            require(int(batch.num_graphs) == runtime.PHYSICAL_BATCH
                    and batch.x.ndim == 2 and batch.x.shape[1] == 9
                    and batch.edge_attr.ndim == 2 and batch.edge_attr.shape[1] == 3
                    and batch.y.numel() == batch.num_graphs and bool(torch.isfinite(batch.y).all())
                    and batch.x.device.type == "cpu", "Invalid real loader batch")
            result["batches"][role] = {"graphs": int(batch.num_graphs), "rows": len(graphs),
                                       "device": str(batch.x.device)}
            result["device"] = str(batch.x.device)
            if role == "train" and request["mode"] == MODEL_MODE:
                train_batch = batch
                stats = runtime._target_stats(shards)
                generator = getattr(loader, "generator", None)
            del batch, loader, graphs, shards
        result["import_origins"] = _origins(root)
        result.update(status="LOADER_VERIFIED_ONLY", loader_batch_built=True, scope="complete-frozen-shards")
        if request["mode"] == MODEL_MODE:
            result["status"] = "MODEL_SMOKE_FAILED"
            _model_smoke(runtime, request["arm"], train_batch, stats,
                         Path(request["checkpoint_path"]), generator, result)
            result["import_origins"] = _origins(root)
            result["status"] = "MODEL_SMOKE_VERIFIED_ONLY"
    except Exception as exc:
        result["error"] = _error(exc)
    return result


WORKER_STATUSES = {"LOADER_VERIFIED_ONLY", "PARTIAL_LOADER_VERIFIED_ONLY", "LOADER_FAILED",
                   "UNSUPPORTED_FAMILY_PREFLIGHT", "MODEL_SMOKE_FAILED", "MODEL_SMOKE_VERIFIED_ONLY"}
RECEIPT_FIELDS = {"graphs", "rows", "device", "shard", "sha256", "source_idx_min", "source_idx_max"}


def _check_worker_result(result, *, mode, arm, entry):
    """Reject any worker response that claims more (or other) than the request allows."""
    status = result["status"]
    require(status in WORKER_STATUSES, "Invalid worker status")
    require(all(type(result[key]) is bool for key in (
        "shard_verified", "loader_batch_built", "initial_state_checked", *MODEL_CHECKS)), "Invalid worker observations")
    loaded = (result["shard_verified"] and result["loader_batch_built"] and result["error"] is None
              and result["device"] == "cpu")
    if status == "PARTIAL_LOADER_VERIFIED_ONLY":
        family = _family(arm)
        roles = {"train"} if family == ("neural_atom_k1", "1") else {"train", "development"}
        require(family in TOPOLOGY_FAMILIES and mode == LOADER_MODE and loaded
                and set(result["batches"]) == roles and "molgap.pcqm_topology" in result["import_origins"]
                and result["scope"] == "selected-topology-shards", "Incomplete partial topology loader observations")
        selected = {item["role"]: item for item in entry["files"]}
        for role, seen in result["batches"].items():
            require(type(seen) is dict and set(seen) == RECEIPT_FIELDS
                    and type(seen["graphs"]) is int and seen["graphs"] == 128
                    and type(seen["rows"]) is int and seen["rows"] >= 128 and seen["device"] == "cpu"
                    and seen["shard"] == selected[role]["path"] and seen["sha256"] == selected[role]["sha256"]
                    and type(seen["source_idx_min"]) is int and type(seen["source_idx_max"]) is int
                    and seen["source_idx_min"] >= 0
                    and seen["source_idx_max"] - seen["source_idx_min"] + 1 == seen["rows"],
                    "Invalid selected topology batch receipt")
    elif status in {"LOADER_VERIFIED_ONLY", "MODEL_SMOKE_VERIFIED_ONLY"}:
        require(loaded and set(result["batches"]) == {"train", "development"}
                and "molgap.pcqm_gptrans_v4" in result["import_origins"]
                and result["scope"] == "complete-frozen-shards", "Incomplete worker observations")
    else:
        require(not result["loader_batch_built"] or status == "MODEL_SMOKE_FAILED",
                "Failed worker claimed completed loader observation")
    require(mode != LOADER_MODE or not (any(result[key] for key in MODEL_CHECKS)
                                        or result["initial_state_checked"]
                                        or result["initial_state_sha256"] is not None
                                        or result["normalized_gap_l1"] is not None
                                        or status.startswith("MODEL_")), "Loader-only worker claimed model observations")
    require(mode != MODEL_MODE or status not in {"LOADER_VERIFIED_ONLY", "PARTIAL_LOADER_VERIFIED_ONLY"},
            "Explicit model smoke request returned only loader observations")
    if status == "MODEL_SMOKE_VERIFIED_ONLY":
        require(mode == MODEL_MODE and all(result[key] for key in MODEL_CHECKS) and result["initial_state_checked"]
                and result["initial_state_sha256"] == arm["initialization"]["state_sha256"]
                and type(result["normalized_gap_l1"]) in (float, int) and math.isfinite(result["normalized_gap_l1"]),
                "Incomplete model smoke observations")


def _launch(source_root, data_root, entry, timeout_seconds, workspace, *, mode=LOADER_MODE, arm=None):
    request = {"source_root": str(source_root), "data_root": str(data_root), "entry": entry,
               "mode": mode, "arm": arm, "checkpoint_path": str(workspace / "diagnostic.pt"),
               "dependency_paths": _dependency_paths()}
    child, response_path = _run_worker(workspace, request, timeout_seconds, False)
    if child.returncode != 0:
        raise RuntimeError(f"Isolated loader exited {child.returncode}")
    result = _load(_regular(response_path).read_bytes())
    _fields(result, "status " + " ".join(OBSERVATIONS))
    _check_worker_result(result, mode=mode, arm=arm, entry=entry)
    for name in result["import_origins"].values():
        _regular(_under(source_root, name))
    return result


def _blank(spec, arm, package_identity, manifest_digest):
    from .screen_policy import canonical_fingerprint
    return {"format": REPORT_FORMAT, "spec_identity": spec.identity,
            "package_identity": package_identity, "shard_manifest_sha256": manifest_digest,
            "arm_id": arm["arm_id"], "arm_identity": canonical_fingerprint(arm),
            "status": "NOT_RUN", **{key: False for key in CHECKS}, "requested_device": "cpu",
            **copy.deepcopy(OBSERVATIONS), "limitations": list(LIMITATIONS), "missing_evidence": list(CHECKS)}


def run_experiment_preflight(spec, package_dir, output_root, *, expected_package_identity,
                             shard_manifest=None, shard_root=None,
                             expected_shard_manifest_sha256=None, timeout_seconds=300.0,
                             mode=LOADER_MODE):
    """Publish independent arm reports and a summary in a *new* output directory.

    Default loader-only-v1 never constructs a model. gptrans-model-smoke-v1
    explicitly enables one CPU diagnostic update, without training authority.
    Invalid output/spec/API arguments raise; artifact failures are structured.
    """
    from .experiment_package import SIDECARS, verify_experiment_source_package
    from .experiment_spec import ExperimentSpec

    if type(spec) is not ExperimentSpec:
        raise TypeError("Expected exactly ExperimentSpec")
    rebuilt = ExperimentSpec.from_json(spec.to_json())
    require(rebuilt.to_json() == spec.to_json() and rebuilt.identity == spec.identity, "Invalid spec identity")
    spec = rebuilt
    require(mode in (LOADER_MODE, MODEL_MODE), "Unsupported preflight mode/version")
    _digest(expected_package_identity)
    require(type(timeout_seconds) in (int, float) and math.isfinite(timeout_seconds) and timeout_seconds > 0,
            "Invalid timeout")
    output = Path(output_root).absolute()
    _no_links(output)
    require(not output.exists() and output.parent.is_dir() and ".." not in output.parts,
            "Output must be new, with an existing parent and no traversal")
    for supplied in (package_dir, shard_root):
        if supplied is not None:
            path = Path(supplied).resolve()
            require(not (output.resolve().is_relative_to(path) or path.is_relative_to(output.resolve())),
                    "Output overlaps an input root")
    arms = spec.to_dict()["arms"]
    for arm in arms:
        _relative(arm["arm_id"])
        require(arm["arm_id"].casefold() != "preflight.json", "Arm ID collides with summary path")
    require(len({a["arm_id"].casefold() for a in arms}) == len(arms), "Case-colliding arm IDs")
    output.mkdir(exist_ok=False)
    reports = [{**_blank(spec, arm, None, None), "mode": mode} for arm in arms]
    (output / "arms").mkdir()
    package_error = manifest_error = manifest = None
    with tempfile.TemporaryDirectory(prefix="molgap-preflight-") as temporary:
        workspace = Path(temporary)
        snapshot = workspace / "package"
        snapshot.mkdir()
        try:
            source = Path(package_dir).absolute()
            _no_links(source)
            require({p.name for p in source.iterdir()} == SIDECARS, "Package sidecar set mismatch")
            for name in SIDECARS:
                shutil.copyfile(_regular(source / name), snapshot / name)
            receipt = verify_experiment_source_package(snapshot)
            require(receipt["spec_identity"] == spec.identity
                    and receipt["package_identity"] == expected_package_identity,
                    "Pinned package/spec identity mismatch")
            for report in reports:
                report.update(package_verified=True, package_identity=receipt["package_identity"])
        except Exception as exc:
            package_error = _error(exc)
        if shard_manifest is not None:
            try:
                manifest = validate_real_shard_manifest(spec, shard_manifest, expected_shard_manifest_sha256)
                for report in reports:
                    report["shard_manifest_sha256"] = expected_shard_manifest_sha256
            except Exception as exc:
                manifest_error = _error(exc)
        entries = {entry["arm_id"]: entry for entry in manifest["arms"]} if manifest else {}
        for index, (arm, report) in enumerate(zip(arms, reports)):
            name, family = arm["family"]["name"], _family(arm)
            if package_error:
                report.update(status="PACKAGE_INVALID", error=package_error)
            elif manifest_error:
                report.update(status="SHARD_MANIFEST_INVALID", error=manifest_error)
            elif (family not in TOPOLOGY_FAMILIES | {("gptrans_t", "1")}
                  or (mode == MODEL_MODE and name != "gptrans_t")):
                report["status"] = "UNSUPPORTED_FAMILY_PREFLIGHT"
                report["limitations"].append(f"No {mode} support for {name} in this boundary.")
            elif arm["arm_id"] not in entries or shard_root is None:
                report["status"] = "MISSING_REAL_SHARD"
            else:
                stage = workspace / f"arm-{index}"
                source_root, data_root = stage / "source", stage / "data"
                for directory in (stage, source_root, data_root):
                    directory.mkdir()
                try:
                    _unpack(snapshot, source_root)
                    module = "pcqm_gptrans_v4" if name == "gptrans_t" else "pcqm_topology"
                    if not (source_root / f"src/molgap/{module}.py").is_file():
                        report["status"] = "UNSUPPORTED_FAMILY_PREFLIGHT"
                    else:
                        entry = entries[arm["arm_id"]]
                        _stage_files(entry, Path(shard_root).absolute(), data_root)
                        report.update(_launch(source_root, data_root, entry, timeout_seconds, stage,
                                              mode=mode, arm=arm))
                except FileNotFoundError as exc:
                    report.update(status="MISSING_REAL_SHARD", error=_error(exc))
                except Exception as exc:
                    report.update(status="PREFLIGHT_FAILED", error=_error(exc))
            report["missing_evidence"] = [key for key in CHECKS if not report[key]]
            directory = output / "arms" / arm["arm_id"]
            directory.mkdir()
            _atomic(directory / "preflight.json", report)
    statuses = {r["status"] for r in reports}
    summary = {"format": REPORT_FORMAT, "spec_identity": spec.identity,
               "expected_package_identity": expected_package_identity,
               "expected_shard_manifest_sha256": expected_shard_manifest_sha256,
               "package_identity": reports[0]["package_identity"],
               "shard_manifest_sha256": reports[0]["shard_manifest_sha256"],
               "status": next(iter(statuses)) if len(statuses) == 1 else "MIXED_NONPASS",
               "mode": mode, "requested_device": "cpu", "arms": reports, "limitations": list(LIMITATIONS),
               "missing_evidence": sorted({item for r in reports for item in r["missing_evidence"]})}
    _atomic(output / "preflight_summary.json", summary)
    return summary


def _release_error(check, item, error):
    def codes(exc):
        return {n: getattr(exc, n) for n in ("errno", "winerror") if isinstance(getattr(exc, n, None), int)}

    record = {"check": check, "item": item, "message": str(error), "error_type": type(error).__name__, **codes(error)}
    cleanup = getattr(error, "cleanup_error", None)
    if isinstance(cleanup, OSError):
        record["cleanup_error"] = {"error_type": type(cleanup).__name__, **codes(cleanup)}
    return record


def _check_dataset_mounts(data, root, item):
    """Resolve one packaged dataset manifest in the flat and nested mount layouts."""
    selection = data.DatasetSelection(**json.loads(Path(item["recipe_path"]).read_bytes())["dataset"])
    source_manifest = _regular(Path(item["path"]))
    require(_file_sha(source_manifest) == selection.manifest_sha256, "Release dataset manifest differs from frozen recipe")
    layouts = {"flat": Path(selection.manifest), "nested": Path("datasets/release-owner") / selection.manifest}
    for relative in layouts.values():
        with tempfile.TemporaryDirectory(dir=root.parent, prefix="dataset-mount-") as temporary:
            target = Path(temporary) / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_manifest, target)
            require(data.resolve_training_manifest(Path(temporary), selection) == target.resolve(),
                    "Packaged loader resolved a different dataset mount")
    return {"manifest_sha256": selection.manifest_sha256, "declared_path": selection.manifest,
            "layouts": list(layouts), "scope": "metadata_only_no_shard_decode"}


def _check_output_io(trainer, root):
    # Exercise the actual packaged trainer's writer, not the bootstrap's
    # own JSON helper. Timing arrays are persisted after its first epoch.
    with tempfile.TemporaryDirectory(dir=root.parent, prefix="output-io-") as temporary:
        path = Path(temporary) / "nested" / "fixture.json"
        record = {"epoch": 1, "optimizer_steps": 1, "sample_presentations": 1, "train_seconds": 1.0,
                  "development_seconds": 1.0, "epoch_pipeline_seconds": 2.0, "scope": "CPU release fixture"}
        for payload, label in ((record, "object"), ([record], "timing array")):
            trainer.atomic_json(path, payload)
            require(json.loads(path.read_text(encoding="utf-8")) == payload,
                    f"Packaged {label} writer changed payload")
    return {"object_roundtrip": True, "timing_array_roundtrip": True, "device": "cpu"}


def _release_imports(request):
    root = Path(request["source_root"])
    sys.path[:] = [str(root / "src"), *request["dependency_paths"], *sys.path]
    sys.meta_path.insert(0, _PackageOnly(root))
    errors = []
    for name in request["modules"]:
        try:
            importlib.import_module(name)
        except Exception as exc:
            errors.append(_release_error("import", name, exc))
    for module, symbol in request["pickle_globals"]:
        try:
            value = importlib.import_module(module)
            for part in symbol.split("."):
                value = getattr(value, part)
        except Exception as exc:
            errors.append(_release_error("pickle_symbol", f"{module}.{symbol}", exc))
    dataset_checks, initialization_checks, output_io_checks = {}, {}, {}
    for item in request.get("dataset_manifests", []):
        try:
            dataset_checks[item["arm_id"]] = _check_dataset_mounts(
                importlib.import_module("molgap.family_training_data"), root, item)
        except Exception as exc:
            errors.append(_release_error("dataset_mount_resolution", item["arm_id"], exc))
    for item in request.get("initializations", []):
        try:
            require(item["family"] == ["gptrans_t", "2"], "Unsupported family initialization check")
            trainer = importlib.import_module("molgap.family_training_runner")
            _, recipe = trainer.read_recipe(Path(item["recipe_path"]))
            factory = importlib.import_module("molgap.family_training_kernel")
            _, initialization = factory.load_family_model(recipe, Path(item["path"]))
            initialization_checks[item["arm_id"]] = {"state_sha256": initialization["state_sha256"],
                "tensor_count": initialization["tensor_count"], "device": "cpu"}
        except Exception as exc:
            errors.append(_release_error("family_initialization", item["arm_id"], exc))
            continue
        try:
            output_io_checks[item["arm_id"]] = _check_output_io(trainer, root)
        except Exception as exc:
            errors.append(_release_error("family_output_io", item["arm_id"], exc))
    return {"errors": errors, "import_origins": _origins(root), "dataset_checks": dataset_checks,
            "initialization_checks": initialization_checks, "output_io_checks": output_io_checks}


def _run_release_import_worker(workspace, request):
    _, response_path = _run_worker(workspace, request, 60, True)
    return _load(response_path.read_bytes())


def _import_request(source, modules=(), pickle_globals=(), initializations=(), dataset_manifests=()):
    return {"mode": "release-imports", "source_root": str(source), "modules": sorted(modules),
            "pickle_globals": sorted(pickle_globals), "initializations": list(initializations),
            "dataset_manifests": list(dataset_manifests), "dependency_paths": _dependency_paths()}


def _recheck_cached_dataset_mounts(package_bytes, recipe_files, dataset_manifests, arm_ids):
    """Re-run only the packaged manifest resolver for each cached use."""
    if not arm_ids:
        return {}, []
    errors = []
    try:
        with tempfile.TemporaryDirectory(prefix="molgap-release-mount-") as temporary:
            workspace = Path(temporary)
            source = workspace / "source"
            source.mkdir()
            _unpack(Path("."), source, archive_bytes=package_bytes["source.tar.gz"])
            bindings = []
            for arm_id in arm_ids:
                try:
                    require(arm_id in dataset_manifests and arm_id in recipe_files,
                            "Current dataset manifest or recipe binding is missing")
                    recipe_path = _under(source, _relative(recipe_files[arm_id]))
                    require(json.loads(_regular(recipe_path).read_bytes()).get("format")
                            == "molgap-family-training-recipe-v1", "Packaged recipe no longer declares a family dataset")
                    bindings.append({"arm_id": arm_id, "path": str(_regular(Path(dataset_manifests[arm_id]).absolute())),
                                     "recipe_path": str(recipe_path)})
                except Exception as exc:
                    errors.append(_release_error("dataset_mount_resolution", arm_id, exc))
            checks = {}
            if bindings:
                result = _run_release_import_worker(workspace, _import_request(source, dataset_manifests=bindings))
                checks = result["dataset_checks"]
                errors.extend(result["errors"])
            return checks, errors
    except Exception as exc:
        return {}, errors + [_release_error("dataset_mount_resolution", arm_id, exc) for arm_id in arm_ids]


_ACTIVE_CONTENT_VERIFICATION: ContextVar["_ReleaseContentVerification | None"] = ContextVar(
    "_ACTIVE_CONTENT_VERIFICATION", default=None)


class _ReleaseContentVerification:
    """One caller-owned transaction; persisted reports never seed this cache."""

    def __init__(self):
        self.results = {}


def _release_content_key(package_bytes, recipe_files, initial_states,
                         required_modules, pickle_inputs, dataset_manifests, *, final_release):
    # Full bytes are checked at each use, including across a transport boundary.
    # Paths and stat timestamps are neither content identities nor cache keys.
    def hashes(values):
        return {name: _file_sha(_regular(Path(path).absolute()))
                for name, path in values.items()}
    return _sha(_canonical({
        "package": {name: _sha(raw) for name, raw in package_bytes.items()},
        "recipe_files": dict(recipe_files), "initial_states": hashes(initial_states),
        "required_modules": sorted(required_modules),
        "pickle_inputs": [_file_sha(_regular(Path(path).absolute())) for path in pickle_inputs],
        "dataset_manifests": hashes(dataset_manifests or {}),
        "final_release": bool(final_release and set(dataset_manifests or {}) != set(recipe_files)),
    }))


def check_release_inputs(spec, package_dir, *, expected_package_identity,
                         recipe_files, initial_states, required_modules,
                         pickle_inputs=(), entry_script=None, input_root=None,
                         launch_config=None, kernel_metadata=None, dataset_manifests=None,
                         _verification=None, _content_verification=None):
    """Collect source/recipe/serialization/init defects before platform publication.

    Only caller-selected trusted training shards are inspected. Pickle opcodes
    are read, never executed. The package-only CPU bootstrap checks selected
    imports and frozen initialization, including a synthetic model probe when
    the packaged family exposes it. No real data or accelerator is consumed.
    """
    import ast
    import pickletools
    import zipfile
    from .experiment_package import _read_verified_package
    from .v4_runtime import inspect_frozen_state_artifact

    if _content_verification is None:
        _content_verification = _ACTIVE_CONTENT_VERIFICATION.get()
    package = Path(package_dir).absolute()
    package_bytes, manifest = _read_verified_package(package, _verification=_verification)
    require(manifest["package_identity"] == expected_package_identity and manifest["spec_identity"] == spec.identity,
            "Pinned package/Spec identity mismatch")
    arms = {a["arm_id"]: a for a in spec.to_dict()["arms"]}
    errors, checked = [], {}
    workflow = launch_config is not None or kernel_metadata is not None
    final_release = launch_config is not None or entry_script is not None
    inputs = {"package": str(package), "recipe_files": dict(recipe_files),
              "initial_states": {k: _abs(v) for k, v in initial_states.items()},
              "required_modules": list(required_modules), "pickle_inputs": [_abs(p) for p in pickle_inputs],
              "entry_script": _abs(entry_script), "input_root": _abs(input_root)}
    if workflow:
        inputs.update(launch_config=_abs(launch_config), kernel_metadata=_abs(kernel_metadata))
    if dataset_manifests is not None:
        inputs["dataset_manifests"] = {arm: _abs(path) for arm, path in dataset_manifests.items()}

    def check(kind, item, operation):
        try:
            checked[f"{kind}:{item}"] = operation()
        except Exception as exc:
            errors.append(_release_error(kind, item, exc))

    modules = set(required_modules)
    family_initializations, dataset_bindings, pickle_globals, inspected_initializations = [], [], set(), {}
    if not modules:
        errors.append({"check": "import", "item": "required_modules", "message": "Declare the family loader/trainer modules"})
    memo = _content_verification
    if memo is not None and type(memo) is not _ReleaseContentVerification:
        raise TypeError("Expected caller-owned release content verification")
    key = (_release_content_key(package_bytes, recipe_files, initial_states, required_modules, pickle_inputs,
                                dataset_manifests, final_release=final_release) if memo is not None else None)
    cached = memo.results.get(key) if memo is not None else None
    if cached is not None:
        checked = copy.deepcopy(cached)
        cached_mounts = [arm_id for arm_id in arms if f"dataset_mount_resolution:{arm_id}" in checked]
        if cached_mounts:
            mount_checks, mount_errors = _recheck_cached_dataset_mounts(
                package_bytes, recipe_files, dataset_manifests or {}, cached_mounts)
            for arm_id in cached_mounts:
                if arm_id in mount_checks:
                    checked[f"dataset_mount_resolution:{arm_id}"] = mount_checks[arm_id]
                else:
                    checked.pop(f"dataset_mount_resolution:{arm_id}", None)
            errors.extend(mount_errors)
            if not mount_errors:
                memo.results[key] = copy.deepcopy(checked)
        # Content equivalence never authorizes a different mounted location.
        if input_root:
            for arm_id, supplied in initial_states.items():
                def mounted(p=Path(supplied).absolute(), a=arm_id):
                    require(p.resolve().is_relative_to(Path(input_root).resolve()),
                            "Initialization is outside the staged input root")
                    return checked.get(f"initialization:{a}")
                check("initialization", arm_id, mounted)
    else:
        with tempfile.TemporaryDirectory(prefix="molgap-release-") as temporary:
            workspace = Path(temporary)
            source = workspace / "source"
            source.mkdir()
            _unpack(package, source, archive_bytes=package_bytes["source.tar.gz"])

            def recipe_path(arm_id):
                return _under(source, _relative(recipe_files[arm_id]))

            for path in source.rglob("*.py"):
                check("syntax", path.relative_to(source).as_posix(),
                      lambda p=path: bool(ast.parse(p.read_bytes(), filename=str(p))))
            for arm_id, arm in arms.items():
                def recipe(a=arm_id, declaration=arm):
                    require(a in recipe_files, "Missing packaged recipe binding")
                    observed = _file_sha(_regular(recipe_path(a)))
                    require(observed == declaration["training"]["recipe"]["sha256"],
                            f"Recipe SHA differs from packaged LF bytes: {observed}")
                    return observed
                check("recipe", arm_id, recipe)

                def dataset_binding(a=arm_id):
                    if a not in recipe_files:
                        return None  # The recipe check already records this defect.
                    record = json.loads(_regular(recipe_path(a)).read_bytes())
                    if record.get("format") != "molgap-family-training-recipe-v1":
                        return None
                    supplied = (dataset_manifests or {}).get(a)
                    if supplied is None:
                        require(not final_release, "Final family release requires a pinned dataset manifest binding")
                        return None  # Platform-neutral source preparation is not a final release.
                    path = _regular(Path(supplied).absolute())
                    require(_file_sha(path) == record["dataset"]["manifest_sha256"],
                            "Release dataset manifest differs from frozen recipe")
                    modules.add("molgap.family_training_data")
                    dataset_bindings.append({"arm_id": a, "path": str(path), "recipe_path": str(recipe_path(a))})
                    return _file_sha(path)
                check("dataset_manifest", arm_id, dataset_binding)
                if arm["initialization"]["state_sha256"] is not None:
                    def initialization(a=arm_id, declaration=arm):
                        require(a in initial_states,
                                "Missing frozen initialization artifact; a constructor seed is insufficient")
                        p = _regular(Path(initial_states[a]).absolute())
                        state_key = (p.resolve(), declaration["initialization"]["state_sha256"])
                        if state_key not in inspected_initializations:
                            inspected_initializations[state_key] = inspect_frozen_state_artifact(
                                p, expected_state_sha256=state_key[1])
                        require(not input_root or p.resolve().is_relative_to(Path(input_root).resolve()),
                                "Initialization is outside the staged input root")
                        family = [declaration["family"]["name"], declaration["family"]["version"]]
                        if family == ["gptrans_t", "2"]:
                            modules.update({"molgap.family_training_runner", "molgap.v4_runtime"})
                            family_initializations.append({"arm_id": a, "family": family, "path": str(p),
                                                           "recipe_path": str(recipe_path(a))})
                        return inspected_initializations[state_key]
                    check("initialization", arm_id, initialization)
            for kind, supplied in (("recipe", recipe_files), ("initialization", initial_states),
                                   ("dataset_manifest", dataset_manifests or {})):
                errors.extend({"check": kind, "item": unknown, "message": "Unknown arm"}
                              for unknown in set(supplied) - set(arms))
            for path in pickle_inputs:
                def serialization(p=Path(path).absolute()):
                    with zipfile.ZipFile(_regular(p)) as archive:
                        members = [m for m in archive.infolist() if m.filename.endswith("/data.pkl")]
                        require(len(members) == 1 and members[0].file_size <= 128 * 1024 * 1024,
                                "Expected one bounded PyTorch data.pkl")
                        globals_seen = set()
                        for opcode, arg, _ in pickletools.genops(archive.read(members[0])):
                            require(opcode.name != "STACK_GLOBAL",
                                    "STACK_GLOBAL dependency inspection unsupported; use owning loader preflight")
                            if opcode.name == "GLOBAL":
                                name, symbol = arg.split(" ", 1)
                                if name == "molgap" or name.startswith("molgap."):
                                    modules.add(name)
                                    pickle_globals.add((name, symbol))
                                    globals_seen.add(f"{name}.{symbol}")
                        return {"file_sha256": _file_sha(p), "globals": sorted(globals_seen)}
                check("pickle_dependencies", str(path), serialization)
            for name in sorted(modules):
                def present(n=name):
                    require(re.fullmatch(r"molgap(?:\.[A-Za-z_]\w*)*", n), "Only selected molgap modules are supported")
                    base = source / "src" / Path(*n.split("."))
                    require(base.with_suffix(".py").is_file() or (base / "__init__.py").is_file(),
                            "Required module is absent from frozen source package")
                    return True
                check("module", name, present)
            if not any(e["check"] in {"syntax", "module"} for e in errors):
                def imports():
                    result = _run_release_import_worker(workspace, _import_request(
                        source, modules, pickle_globals, family_initializations, dataset_bindings))
                    errors.extend(result["errors"])
                    for field, kind in (("dataset_checks", "dataset_mount_resolution"),
                                        ("initialization_checks", "family_initialization"),
                                        ("output_io_checks", "family_output_io")):
                        for arm_id, report in result.get(field, {}).items():
                            checked[f"{kind}:{arm_id}"] = report
                    return result["import_origins"]
                check("clean_import", "package", imports)
        if memo is not None and not errors:
            memo.results[key] = copy.deepcopy(checked)
    if entry_script:
        check("entry_script", "kernel", lambda: _file_sha(_regular(Path(entry_script).absolute())))
    if workflow:
        check("workflow", "launch", lambda: check_workflow_binding(spec,
            launch_config=launch_config, kernel_metadata=kernel_metadata, entry_script=entry_script,
            package_dir=package, expected_package_identity=expected_package_identity,
            recipe_files=recipe_files, initial_states=initial_states, input_root=input_root,
            manifest=manifest))
    if input_root:
        def layout():
            root = Path(input_root).absolute()
            # Every uploaded sidecar, including the package manifest the worker
            # restores, must be the frozen package bytes.
            for name in sorted(set(package_bytes) - {"source.tar.gz"}):
                require(_regular(root / name).read_bytes() == package_bytes[name], f"Staged sidecar differs: {name}")
            require(_file_sha(_regular(root / "source_payload.bin")) == manifest["archive_sha256"],
                    "Staged source_payload.bin differs from frozen archive")
            return True
        check("input_layout", "mount", layout)
    return {"status": "RELEASE_INPUTS_FAILED" if errors else "LOCAL_RELEASE_INPUTS_VERIFIED",
            "spec_identity": spec.identity, "package_identity": manifest["package_identity"],
            "source_commit": manifest["source_commit"], "source_archive_sha256": manifest["archive_sha256"],
            "inputs": inputs, "checks": checked, "errors": errors,
            "limitations": ["Selected imports and trusted pickle GLOBAL dependencies only; dynamic paths are not proven.",
                "Synthetic CPU checks only; no native GPU qualification, scientific acceptance or submission authority."]}


def check_workflow_binding(spec, *, launch_config, kernel_metadata, entry_script,
                           package_dir=None, expected_package_identity=None,
                           recipe_files=None, initial_states=None, input_root=None,
                           manifest=None, staged_root=None):
    """Bind final configuration, per-arm prospective bytes and platform metadata."""
    import ast
    require(not any(value is None for value in (launch_config, kernel_metadata, entry_script)),
            "Workflow release requires launch, metadata and entry together")
    launch_path, metadata_path, entry_path = [
        _regular(Path(value).absolute()) for value in (launch_config, kernel_metadata, entry_script)]
    launch, metadata = _load(launch_path.read_bytes()), _load(metadata_path.read_bytes())
    if "resume" in launch:
        from .experiment_launch_config import validate_launch_config
        validate_launch_config(spec, launch_path, manifest=manifest, staged_root=staged_root,
                               package_dir=package_dir, expected_package_identity=expected_package_identity,
                               input_root=input_root, recipe_files=recipe_files, initial_states=initial_states)
    require(launch.get("spec_identity") == spec.identity
            and launch.get("run_reference") == metadata.get("id")
            and launch.get("account") == metadata["id"].split("/")[0]
            and launch.get("dataset_sources") == metadata.get("dataset_sources")
            and launch.get("accelerator") == "NvidiaTeslaT4"
            and launch.get("device_count") == spec.to_dict()["platform"]["device_count"]
            and metadata.get("enable_gpu") is True and metadata.get("enable_tpu") is False,
            "Workflow launch/platform metadata mismatch")
    arms = {arm["arm_id"] for arm in spec.to_dict()["arms"]}
    pins = launch.get("prospective_sha256")
    require(type(pins) is dict and set(pins) == arms, "Workflow requires every published prospective record digest")
    for arm_id, digest in pins.items():
        _digest(digest)
        path = _regular(launch_path.parent / "prospective" / arm_id / "trajectory.json")
        require(_file_sha(path) == digest, "Published prospective record changed after preparation")
    if "target_identity" in launch:
        from .experiment_family_workflow import TargetIdentityBinding
        binding = launch["target_identity"]
        require(type(binding) is dict and set(binding) == {"plan_path", "plan_sha256"},
                "Expected explicit producer target identity binding")
        TargetIdentityBinding.from_acceptance_plan(spec, launch_path.parent / "acceptance",
            binding["plan_path"], plan_sha256=binding["plan_sha256"])
    pins_in_entry = [node.value.value for node in ast.parse(entry_path.read_bytes()).body
                     if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
                     and any(isinstance(target, ast.Name) and target.id == "EXPECTED_LAUNCH_SHA256"
                             for target in node.targets)]
    require(pins_in_entry == [_file_sha(launch_path)], "Entrypoint does not pin the prepared launch bytes")
    return {"launch_sha256": _file_sha(launch_path), "metadata_sha256": _file_sha(metadata_path),
            "prospective_sha256": pins, "run_reference": metadata["id"]}


if __name__ == "__main__":
    # Internal bootstrap only, not a public CLI or a platform entrypoint.
    request = _load(Path(sys.argv[1]).read_bytes())
    _atomic(Path(sys.argv[2]), _release_imports(request) if request.get("mode") == "release-imports" else _worker(request))
