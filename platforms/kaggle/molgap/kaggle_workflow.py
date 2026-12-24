"""Local Kaggle preparation adapter; remote operations remain in the workload skill."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import shutil

from .experiment_family_workflow import _artifact_path
from .common.io import publish_immutable_bytes
from .experiment_launch import canonical_json
from .experiment_launch_config import ALLOCATION_OPTION_FIELDS, validate_allocation_budget
from .experiment_package import read_packaged_text


def _need(ok, exc, *args):
    if not ok:
        raise exc(*args)

def _metadata(kaggle: dict) -> dict:
    fields = {"account", "kernel", "title", "datasets", "source_dataset", "accelerator"}
    optional = set(ALLOCATION_OPTION_FIELDS)
    _need(type(kaggle) is dict and fields <= set(kaggle) and not (set(kaggle) - (fields | optional)), ValueError, "Expected explicit Kaggle account/kernel/title/datasets/source_dataset/accelerator")
    validate_allocation_budget(kaggle)
    _need(re.fullmatch(r"[a-z0-9-]+", kaggle["account"]), ValueError, "Invalid Kaggle account")
    prefix = kaggle["account"] + "/"
    slug = re.sub(r"[^a-z0-9]+", "-", kaggle["title"].lower()).strip("-")
    _need(5 <= len(kaggle["title"]) <= 50 and kaggle["kernel"] == prefix + slug, ValueError, "Kernel title-generated slug must match the requested kernel")
    _need(type(kaggle["datasets"]) is list and kaggle["datasets"] and len(set(kaggle["datasets"])) == len(kaggle["datasets"]) and not any(not re.fullmatch(r"[a-z0-9-]+/[a-z0-9-]+", d) for d in kaggle["datasets"]) and kaggle["source_dataset"].startswith(prefix) and kaggle["source_dataset"] in kaggle["datasets"], ValueError, "Expected unique dataset mounts including the account-owned source dataset")
    _need(kaggle["accelerator"] == "NvidiaTeslaT4", ValueError, "This platform adapter supports the explicit T4 allocation only")
    return {"id": kaggle["kernel"], "title": kaggle["title"], "code_file": "run.py",
            "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
            "dataset_sources": kaggle["datasets"], "competition_sources": [], "kernel_sources": []}



_T4X2 = {"name": "kaggle", "accelerator": "NvidiaTeslaT4", "device_count": 2, "cpu_cores": 4,
         "memory_gib": 29, "atomic_checkpoints": True, "retrievable_chunks": True}
_FIXED_MOUNTS = {
    "pcqm_fixed_100k_v1/manifest.json": "pcqm4mv2-ogb-fixed-100k-v1",
    "pcqm_fixed_500k_v1/manifest.json": "pcqm4mv2-ogb-fixed-500k-scnet-v1",
}


def default_platform():
    return dict(_T4X2)


def derive_plan(value, authority, manifests):
    """Kaggle mount names from account and experiment ID; the fixed dataset is only referenced."""
    account = authority.get("account")
    _need(type(account) is str, ValueError, "A derived Kaggle platform requires authority.account")
    _need(len(manifests) == 1 and manifests <= _FIXED_MOUNTS.keys(), ValueError, "A derived Kaggle platform requires the fixed 100K or 500K mount; supply platform explicitly")
    data_slug = _FIXED_MOUNTS[next(iter(manifests))]
    stem = value["experiment_id"].removeprefix("pcqm_").replace("_", "-")
    words = ["MolGap", *(w.upper() if any(c.isdigit() for c in w) else w.capitalize() for w in stem.split("-")), "S42"]
    source = account + "/" + stem + "-src"
    kaggle = {"account": account, "kernel": account + "/molgap-" + stem + "-s42", "title": " ".join(words),
              "datasets": [source, account + "/" + data_slug], "source_dataset": source,
              "accelerator": "NvidiaTeslaT4"}
    kaggle.update({k: authority[k] for k in ALLOCATION_OPTION_FIELDS if k in authority})
    return kaggle


def validate_plan(spec, plan):
    metadata = _metadata(plan)
    platform = spec.to_dict()["platform"]
    _need(platform["name"] == "kaggle" and platform["accelerator"] in {"Tesla T4", "T4", "NvidiaTeslaT4"} and platform["device_count"] == 2, ValueError, "Kaggle T4 requires its declared two-device allocation")
    return metadata


def stage_inputs(*, repo_root, output, package, manifest, spec, platform_plan,
                 metadata, initial_states, jobs, acceptance_plan_path=None, _verification=None):
    validate_allocation_budget(platform_plan)
    staged = output / "source_dataset"
    from .experiment_package import stage_source_inputs
    stage_source_inputs(package, staged, initial_states,
        initial_paths={job["arm_id"]: job["initial_state"] for job in jobs},
        **({"_verification": _verification} if _verification is not None else {}))
    acceptance_binding = None
    if acceptance_plan_path is not None:
        acceptance_binding = stage_acceptance_inputs(spec, repo_root, acceptance_plan_path, staged / "acceptance")
    publish_immutable_bytes(staged / "dataset-metadata.json", canonical_json({
        "id": platform_plan["source_dataset"], "title": platform_plan["source_dataset"].split("/")[1],
        "licenses": [{"name": "CC0-1.0"}]}).encode())
    kernel = output / "kernel"
    kernel.mkdir()
    marker = "EXPECTED_LAUNCH_SHA256 = None"
    entry_text = read_packaged_text(package, "platforms/kaggle/run_experiment.py")
    _need(entry_text.count(marker) == 1, ValueError, "Expected one reviewed launch digest marker in the platform entry")
    publish_immutable_bytes(kernel / "kernel-metadata.json", canonical_json(metadata).encode())
    launch = {"format": "molgap-execution-launch-v1", "spec_identity": spec.identity,
        "expected_package_identity": manifest["package_identity"],
        "expected_source_archive_sha256": manifest["archive_sha256"],
        "account": platform_plan["account"], "run_reference": platform_plan["kernel"],
        "dataset_sources": metadata["dataset_sources"], "accelerator": platform_plan["accelerator"],
        "device_count": spec.to_dict()["platform"]["device_count"], "jobs": jobs}
    for field in ALLOCATION_OPTION_FIELDS:
        if field in platform_plan:
            launch[field] = platform_plan[field]
    if acceptance_binding is not None:
        launch["target_identity"] = acceptance_binding
    return {"input_root": staged, "kernel_dir": kernel, "entry_path": kernel / "run.py",
        "metadata_path": kernel / "kernel-metadata.json", "launch_path": staged / "experiment_launch.json",
        "entry_text": entry_text, "accelerator": platform_plan["accelerator"],
        "launch": launch}


def acceptance_input_pins(spec, repo_root, plan_path):
    """Return the validated allowlist shared by staging and publication."""
    from .experiment_family_workflow import _json, check_acceptance_plan, acceptance_dependency_pins
    from .research_memory.trace import file_digest
    root = Path(repo_root).absolute()
    path = _artifact_path(root, plan_path)
    plan = _json(path)
    report = check_acceptance_plan(spec, root, plan)
    _need(report["status"] == "ACCEPTANCE_INPUTS_AVAILABLE", ValueError, "Producer acceptance inputs are blocked")
    pointers = acceptance_dependency_pins(plan)
    digest = file_digest(path)
    _need(pointers.setdefault(plan_path, digest) == digest, ValueError, "Conflicting acceptance artifact pins")
    return pointers


def stage_acceptance_inputs(spec, repo_root, plan_path, destination):
    from .research_memory.trace import file_digest
    root, destination = Path(repo_root).absolute(), Path(destination)
    pointers = acceptance_input_pins(spec, root, plan_path)
    for relative, digest in pointers.items():
        source = _artifact_path(root, relative)
        _need(file_digest(source) == digest, ValueError, "Acceptance inputs changed during staging")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return {"plan_path": plan_path, "plan_sha256": pointers[plan_path]}


def freeze_inputs(stage, trajectories):
    config = stage["launch"]
    config["prospective_sha256"] = {}
    for arm_id, trajectory in trajectories.items():
        destination = stage["input_root"] / "prospective" / arm_id
        raw = trajectory if type(trajectory) is bytes else Path(trajectory).read_bytes()
        publish_immutable_bytes(destination / "trajectory.json", raw)
        config["prospective_sha256"][arm_id] = hashlib.sha256(raw).hexdigest()
    publish_immutable_bytes(stage["launch_path"], canonical_json(config).encode())
    entry_text = stage["entry_text"].replace("EXPECTED_LAUNCH_SHA256 = None",
        "EXPECTED_LAUNCH_SHA256 = " + repr(hashlib.sha256(stage["launch_path"].read_bytes()).hexdigest()))
    publish_immutable_bytes(stage["entry_path"], entry_text.encode())


def bind_release(stage, spec, release):
    from .experiment_preflight import check_workflow_binding
    release["inputs"].update(entry_script=str(stage["entry_path"]),
        launch_config=str(stage["launch_path"]), kernel_metadata=str(stage["metadata_path"]))
    release["checks"]["entry_script:kernel"] = hashlib.sha256(stage["entry_path"].read_bytes()).hexdigest()
    release["checks"]["workflow:launch"] = check_workflow_binding(spec,
        launch_config=stage["launch_path"], kernel_metadata=stage["metadata_path"],
        entry_script=stage["entry_path"])
