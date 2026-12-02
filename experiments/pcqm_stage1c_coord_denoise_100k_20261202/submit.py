"""Build the immutable Stage 1C source release and submit once on Kaggle2."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import requests
import torch

from molgap.common.kaggle import kernel_source
from molgap.distillation import atomic_json_write
from molgap.experiment_package import build_experiment_source_package
from molgap.experiment_preflight import check_release_inputs
from molgap.experiment_spec import ExperimentSpec
from molgap.kaggle_accelerator_push import push_kernel_with_accelerator
from molgap.kaggle_submission import _quota, _verify_remote_kernel
from molgap.source_dependencies import discover_source_dependencies
from molgap.v4_bundle import _payload

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from cohorts import COORDINATES, FIXED, OWNER, sha256_file
from model import SEED, backbone
from publish_coords import connect, inventory
from verify import gate

KERNEL = OWNER + "/molgap-stage1c-coord-denoise-t4x2-100k-20261202-s42"
BASE = "experiments/pcqm_gptrans_bondlocal_pairnorm_100k"
BASE_RECIPE = BASE + ("/generated/59d3a4973b44bb6b38b8870d50b1d5d63e02926265207fbb76925aa09eb5faf7"
                      "/pair_update_norm/recipe.json")


def build(root, metadata, release, commit):
    relative = HERE.relative_to(ROOT).as_posix()
    modules = ("molgap.distillation", "molgap.gptrans_bond_pair_norm", "molgap.gptrans_execution_backend",
               "molgap.data.packed_graph", "molgap.pcqm_wedge", "molgap.training.core", "molgap.router",
               "molgap.k1_screen_training", "molgap.family_training_runner", "molgap.family_training_data")
    roots = [relative + "/" + name for name in (
        "train.py", "cohorts.py", "model.py", "protocol.md", "trajectory.json", "kernel-metadata.json",
        "kaggle_entry.py")]
    paths = discover_source_dependencies(ROOT, [
        *roots, BASE_RECIPE, "src/molgap/packed_graph_dataset.py",
        *("src/" + name.replace(".", "/") + ".py" for name in modules)]).source_files
    package = root / "kernel"
    package.mkdir(exist_ok=False)
    source = root / "source"
    # The shared release verifier checks the registered backbone. Stage 1C's
    # pair, initialization and objective are covered by the experiment smoke.
    base_spec = json.loads((ROOT / BASE / "baseline_data_declaration.json").read_bytes())
    arm = base_spec["arms"][0]
    arm["addons"][0].update(name="gptrans_degree_bond_local_pair_update_norm",
        source_sha256=hashlib.sha256(_payload(ROOT / "src/molgap/gptrans_bond_pair_norm.py")).hexdigest())
    arm["training"]["recipe"]["sha256"] = hashlib.sha256(_payload(ROOT / BASE_RECIPE)).hexdigest()
    spec = ExperimentSpec(base_spec)
    result = build_experiment_source_package(spec, ROOT, paths, source)
    bindings = dict(payload=base64.b85encode((source / "source.tar.gz").read_bytes()).decode("ascii"),
        archive_sha=result["archive_sha256"], commit=commit, experiment=relative,
        datasets=tuple(metadata["dataset_sources"]), local_init=release["initialization_sha256"],
        coord_sha=release["coordinate_sha256"])
    template = _payload(HERE / "kaggle_entry.py").decode("utf-8")
    entry = f"BINDINGS = {bindings!r}\n{template}"
    code = package / metadata["code_file"]
    compile(entry, code.name, "exec")
    code.write_bytes(entry.encode("utf-8"))
    (package / "kernel-metadata.json").write_bytes(_payload(HERE / "kernel-metadata.json"))
    subprocess.run([sys.executable, "-I", str(code), "--check-imports"], check=True)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    initialization = root / "release-init.pt"
    torch.save(backbone().state_dict(), initialization)
    arm_id = arm["arm_id"]
    manifest = root / "release-manifest.json"
    manifest.write_bytes(_payload(ROOT / "platforms/_records/kaggle/pcqm_fixed_datasets_kaggle3_v1/100k/manifest.json"))
    if sha256_file(manifest) != arm["data"]["dataset"]["sha256"]:
        raise ValueError("Canonical fixed dataset manifest differs from the backbone declaration")
    report = check_release_inputs(spec, source, expected_package_identity=result["package_identity"],
        recipe_files={arm_id: BASE_RECIPE}, initial_states={arm_id: initialization}, required_modules=modules,
        entry_script=code, dataset_manifests={arm_id: manifest})
    atomic_json_write(report, root / "release-report.json")
    if report["status"] != "LOCAL_RELEASE_INPUTS_VERIFIED":
        raise ValueError("Standalone backbone release checks failed. See release-report.json.")
    return package


def submit(root, credentials, execute):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True):
        raise ValueError("Release requires a clean committed worktree")
    metadata = json.loads((HERE / "kernel-metadata.json").read_bytes())
    if (metadata["id"] != KERNEL or metadata["dataset_sources"] != [*FIXED, COORDINATES]
            or not metadata["is_private"] or not metadata["enable_gpu"]
            or metadata["competition_sources"] or metadata["kernel_sources"]):
        raise ValueError("Unexpected Kaggle2 kernel metadata")
    release = gate(root)
    receipt = json.loads((root / "coordinate-upload-receipt.json").read_bytes())
    if ((receipt["status"], receipt["dataset"], receipt["version"]) !=
            ("REMOTE_DATASET_BYTES_VERIFIED", COORDINATES, 1)
            or next(f["sha256"] for f in receipt["files"] if f["path"] == "coords.npz") != release["coordinate_sha256"]):
        raise ValueError("Smoke and verified version-1 dataset do not bind the same coordinates")
    package = root / "kernel"
    if not package.exists():
        package = build(root, metadata, release, commit)
    report_path = root / "release-report.json"
    report = json.loads(report_path.read_bytes())
    if report["source_commit"] != commit or json.loads((package / "kernel-metadata.json").read_bytes()) != metadata:
        raise ValueError("Prepared release differs from the commit or metadata")
    entry_path = package / metadata["code_file"]
    entry = entry_path.read_bytes()
    release.update(entry_sha256=sha256_file(entry_path), source_commit=commit)
    api = connect(credentials)
    mounts = inventory(api, metadata["dataset_sources"])
    remote_coords = mounts[COORDINATES]
    if remote_coords["id"] != receipt["id"] or remote_coords["files"] != {f["path"]: f["bytes"] for f in receipt["files"]}:
        raise ValueError("Uploaded coordinate inventory differs from the byte-verification receipt")
    if not execute:
        print(json.dumps(dict(gate=release, mounts=mounts), indent=2))
        return

    journal, response_path = root / "kernel-intent.json", root / "kernel-push-response.json"
    if not journal.exists():
        if kernel_source(api, KERNEL) is not None:
            raise ValueError("Kernel already exists. Reconcile provenance before any POST.")
        with requests.Session() as http:
            http.auth = (OWNER, api.get_config_value(api.CONFIG_NAME_KEY))
            quota = _quota(http, 3.5)
        with journal.open("x", encoding="utf-8") as out:
            json.dump(dict(kernel=KERNEL, quota_before=quota, **release), out)
        response = push_kernel_with_accelerator(package_dir=package, credential_path=credentials,
                                                accelerator="NvidiaTeslaT4", release_report_path=report_path)
        atomic_json_write(response, response_path)
    intent = json.loads(journal.read_bytes())
    if intent["entry_sha256"] != release["entry_sha256"]:
        raise ValueError("Journal's immutable entry SHA256 disagrees")
    response = json.loads(response_path.read_bytes()) if response_path.exists() else {}
    for delay in (0, 5, 10, 15, 20, 30):
        if delay:
            time.sleep(delay)
        remote = kernel_source(api, KERNEL)
        if remote is None:
            continue
        if response.get("status") != "submitted":
            response = dict(kernel=KERNEL, kernel_id=remote.metadata.id, version_number=1)
        if response["version_number"] != 1:
            raise ValueError("A fresh Stage 1C kernel must be version 1")
        proof = _verify_remote_kernel(remote, response, metadata, entry)
        status = str(api.kernels_status(KERNEL).status).split(".")[-1].upper()
        verification = dict(**proof, scheduler_status=status, mounts=mounts,
                            t4_estimated_hours=release["t4_estimated_hours"])
        atomic_json_write(verification, root / "kernel-verified.json")
        if status in {"RUNNING", "ERROR", "COMPLETE", "CANCEL_ACKNOWLEDGED"}:
            break
    else:
        if not (root / "kernel-verified.json").is_file():
            raise RuntimeError("Remote kernel is unresolved. Reconcile the saved intent.")
    print((root / "kernel-verified.json").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("credentials", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    submit(args.root, args.credentials, args.execute)
