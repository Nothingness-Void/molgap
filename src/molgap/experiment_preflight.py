"""Release and workflow-binding checks plus safe source unpacking; not scientific admission.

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

def require(condition, message):
    # Self-contained: this file is copied alone into the isolated worker.
    if not condition:
        raise ValueError(message)


RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(10)), *(f"LPT{i}" for i in range(10))}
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


def _digest(value):
    require(type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None, "Expected lowercase SHA256")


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
    _atomic(Path(sys.argv[2]), _release_imports(request))
