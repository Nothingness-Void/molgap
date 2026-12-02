"""Seal extracted targets, check the RTX release gate, and submit the two pairs."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import requests

from molgap.common.kaggle import kernel_source
from molgap.distillation import atomic_json_write
from molgap.experiment_package import build_experiment_source_package
from molgap.experiment_preflight import check_release_inputs
from molgap.experiment_spec import ExperimentSpec
from molgap.kaggle_accelerator_push import push_kernel_with_accelerator
from molgap.kaggle_submission import _exclusive, _quota, _verify_remote_kernel
from molgap.source_dependencies import discover_source_dependencies
from molgap.v4_bundle import _payload

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPERIMENT = HERE.relative_to(ROOT).as_posix()
sys.path.insert(0, str(HERE))
from contract import ACCOUNTS, ARMS, BANKS, PASSES, ROWS, fixed_ref, read, sha, targets_ref
from transfer import MANIFEST, account_api, inventory

REFERENCE = "experiments/pcqm_gptrans_bondlocal_pairnorm_lr_500k"
RECIPE = f"{REFERENCE}/reference_recipe.json"
MAX_HOURS = 10
T4_TO_5060 = 2.0


def metadata_for(owner):
    _, _, _, slug, label, _ = ACCOUNTS[owner]
    title = f"MolGap S1B 500K {label} T4x2 20261202 s42"
    if len(title) > 50:
        raise ValueError("Kaggle title exceeds 50 characters")
    return dict(id=f"{owner}/molgap-s1b-500k-{slug}-t4x2-20261202-s42",
                title=title, code_file="kernel.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True,
                dataset_sources=[fixed_ref(owner), targets_ref(owner)], competition_sources=[],
                kernel_sources=[], model_sources=[])


def seal(root):
    import numpy as np
    import torch
    from train import bare_model, save_array, state_dict_sha256

    torch.set_num_threads(2)
    torch.manual_seed(42)
    initial = root / "initialization.pt"
    if not initial.is_file():
        torch.save(bare_model().state_dict(), initial)
    state = torch.load(initial, map_location="cpu", weights_only=True)
    init_sha = state_dict_sha256(state)
    if init_sha != read(ROOT / RECIPE)["initialization_sha256"]:
        raise ValueError("Seed-42 initialization differs from retained PairNorm 500K tensors")
    with np.load(root / "full" / "rows.npz") as full, np.load(root / "q1" / "rows.npz") as sparse:
        selected = full["q1_source_idx"]
        if not np.array_equal(selected, sparse["source_idx"]):
            raise ValueError("Sparse rows differ from the full-cohort Q1 selection")
    mask = np.zeros(ROWS, dtype=bool)
    mask[selected] = True
    save_array(root / "q1_mask.npy", mask)
    initial_record = dict(bytes=initial.stat().st_size, sha256=sha(initial))
    for name in ("full", "q1"):
        directory = root / name
        manifest = directory / MANIFEST
        record = read(manifest)
        if record["official_dft_rows"] != ROWS:
            raise ValueError("Official DFT coverage differs")
        shutil.copyfile(initial, directory / initial.name)
        record["files"][initial.name] = initial_record
        if name == "q1":
            record["full_manifest_sha256"] = sha(root / "full" / MANIFEST)
        atomic_json_write(record, manifest)
    print(json.dumps(dict(initialization_sha256=init_sha, full=sha(root / "full" / MANIFEST),
                          q1=sha(root / "q1" / MANIFEST))), flush=True)


def smoke_gate(root):
    results = read(root / "smoke" / "summary.json")
    target_sha = {name: sha(root / name / MANIFEST) for name in ("full", "q1")}
    initializations = {result["initialization_sha256"] for result in results.values()}
    if set(results) != set(ARMS) or len(initializations) != 1:
        raise ValueError("Smoke arm coverage or backbone initialization differs")
    timing, timing_source, peaks = {}, {}, {}
    for arm in ARMS:
        result = results[arm]
        bank = "full" if arm in ARMS[:2] else "q1"
        first, second = result["passes"]
        if (result["target_manifest_sha256"] != target_sha[bank] or "RTX 5060" not in result["device"]
                or not result["finite_gradients_all_updates"] or not result["head_free_reload_bit_identical"]
                or result["peak_reserved_bytes"] >= 6_000_000_000):
            raise ValueError(f"Target, RTX 5060, gradient, head-free or GPU memory gate failed: {arm}")
        metrics = ("normalized_gap_l1", "total_loss")
        if BANKS[arm] is not None:
            metrics += ("molecule_loss", "atom_loss", "weighted_aux_loss")
        if (first["train_rows"] != second["train_rows"] or first["train_rows"] < 99_000
                or not all(0 < second[key] < first[key] for key in metrics)):
            raise ValueError(f"Smoke coverage or falling-loss gate failed: {arm}")
        timing_source[arm] = "two_pass_smoke"
        timing[arm] = max(row["train_seconds"] * ROWS / row["train_rows"] +
                          row["evaluation_seconds"] for row in (first, second))
        peaks[arm] = result["peak_reserved_bytes"]
    contention_path = root / "rtx5060-contention.json"
    if contention_path.exists():
        contention = read(contention_path)
        scratch, sparse = ARMS[2:]
        if contention["affected_arms"] != [scratch, sparse]:
            raise ValueError("GPU contention record must identify the affected Kaggle 2 timing samples")
        first = results[scratch]["passes"][0]
        timing[scratch] = first["train_seconds"] * ROWS / first["train_rows"] + first["evaluation_seconds"]
        timing_source[scratch] = "first_scratch_pass_before_sustained_contention"
        # The full banks run the same per-sample work with every auxiliary row active.
        timing[sparse] = max(timing[arm] for arm in ARMS[:3])
        timing_source[sparse] = "full_activity_and_scratch_timing_envelope"
    hours = {owner: (max(timing[arm] for arm in record[-1]) * T4_TO_5060 * PASSES + 300 + 12 * 4) / 3600
             for owner, record in ACCOUNTS.items()}
    if max(hours.values()) > MAX_HOURS:
        raise ValueError(f"Projected single-T4 walltime exceeds {MAX_HOURS} h: {hours}")
    result = dict(t4_estimated_hours=hours, rtx_500k_projected_pass_seconds=timing, peak_reserved_bytes=peaks,
                  timing_source=timing_source, t4_to_rtx_slowdown=T4_TO_5060,
                  initialization_sha256=initializations.pop(),
                  target_manifest_sha256=target_sha)
    if contention_path.exists():
        result["timing_contention_record_sha256"] = sha(contention_path)
    atomic_json_write(result, root / "smoke-gate.json")
    return result


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def build(root, gate):
    commit = git("rev-parse", "HEAD")
    if git("status", "--porcelain"):
        raise ValueError("Commit this experiment before packaging")
    pointer = root / "release.json"
    if pointer.exists():
        previous = read(pointer)
        if (previous["commit"], previous["gate"]) == (commit, gate):
            return Path(previous["directory"])
    release = Path(tempfile.mkdtemp(prefix="release-", dir=root))
    modules = ("molgap.distillation", "molgap.gptrans_bond_pair_norm", "molgap.gptrans_execution_backend",
               "molgap.data.packed_graph", "molgap.pcqm_wedge", "molgap.training.core",
               "molgap.k1_screen_training", "molgap.family_training_runner", "molgap.family_training_data")
    roots = [RECIPE, "src/molgap/packed_graph_dataset.py",
             *(f"{EXPERIMENT}/{file}" for file in (
                 "contract.py", "cohort.py", "train.py", "compare.py", "launch.py", "protocol.md", "prospective/trajectory.json")),
             *("src/" + module.replace(".", "/") + ".py" for module in modules)]
    paths = discover_source_dependencies(ROOT, roots).source_files
    reference = read(ROOT / REFERENCE / "data_declaration.json")
    arm = reference["arms"][0]
    arm["addons"][0]["source_sha256"] = hashlib.sha256(
        _payload(ROOT / "src/molgap/gptrans_bond_pair_norm.py")).hexdigest()
    arm["training"]["recipe"]["sha256"] = hashlib.sha256(_payload(ROOT / RECIPE)).hexdigest()
    spec = ExperimentSpec(reference)
    source = release / "source"
    bundle = build_experiment_source_package(spec, ROOT, paths, source)
    payload = base64.b85encode((source / "source.tar.gz").read_bytes()).decode("ascii")
    init = root / "initialization.pt"
    fixed = root / "fixed" / "manifest.json"
    for owner, record in ACCOUNTS.items():
        bank = record[2]
        package = release / owner
        package.mkdir()
        metadata = metadata_for(owner)
        atomic_json_write(metadata, package / "kernel-metadata.json")
        pinned = dict(owner=owner, datasets=metadata["dataset_sources"], experiment=EXPERIMENT,
                      payload=payload, archive_sha256=bundle["archive_sha256"], source_commit=commit,
                      init_sha256=gate["initialization_sha256"], target_sha256=gate["target_manifest_sha256"][bank])
        entry = package / metadata["code_file"]
        kernel = _payload(HERE / "launch.py") + f"\n\nRELEASE = {pinned!r}\n\nif __name__ == '__main__':\n    run()\n".encode()
        compile(kernel, str(entry), "exec")
        entry.write_bytes(kernel)
        subprocess.run([sys.executable, "-I", str(entry), "--check-imports"], input=init.read_bytes(), check=True)
        # The shared release probe covers the retained backbone and fixed cohort.
        # The RTX gate exercises the experiment-specific loss and execution loop.
        arm_id = arm["arm_id"]
        report = check_release_inputs(spec, source, expected_package_identity=bundle["package_identity"],
            recipe_files={arm_id: RECIPE}, initial_states={arm_id: init},
            required_modules=modules, entry_script=entry, dataset_manifests={arm_id: fixed})
        atomic_json_write(report, package / "release-report.json")
        if report["status"] != "LOCAL_RELEASE_INPUTS_VERIFIED":
            raise ValueError(f"Shared release check failed: {package / 'release-report.json'}")
    atomic_json_write(dict(commit=commit, gate=gate, directory=str(release)), pointer)
    return release


def submit(root, release, gate, owner, credentials):
    api = account_api(credentials, owner)
    metadata = metadata_for(owner)
    kernel = metadata["id"]
    fixed = fixed_ref(owner)
    target = targets_ref(owner)
    dataset_id, fixed_version, bank = ACCOUNTS[owner][:3]
    receipt = read(root / f"{owner}-dataset-receipt.json")
    digest = gate["target_manifest_sha256"][bank]
    if (receipt["status"], receipt["dataset"], receipt["version"], receipt["target_manifest_sha256"]) != (
            "REMOTE_DATASET_BYTES_VERIFIED", target, 1, digest):
        raise ValueError(f"Verified version-1 target bytes differ from the smoke: {target}")
    observed = {fixed: inventory(api, fixed, fixed_version, dataset_id),
                target: inventory(api, target, 1, receipt["id"])}
    if observed[target]["files"] != {record["path"]: record["bytes"] for record in receipt["files"]}:
        raise ValueError(f"Remote target file inventory changed after round-trip: {target}")
    package = release / owner
    entry = package / metadata["code_file"]
    if read(package / "kernel-metadata.json") != metadata:
        raise ValueError("Prepared kernel metadata differs from the exact requested pair")
    intent_path = root / f"{owner}-kernel-intent.json"
    response_path = root / f"{owner}-kernel-response.json"
    journal = dict(kernel=kernel, entry_sha256=sha(entry), source_commit=git("rev-parse", "HEAD"),
                   target_manifest_sha256=digest, dataset_sources=metadata["dataset_sources"])
    if intent_path.exists():
        if read(intent_path)["binding"] != journal:
            raise ValueError(f"Journaled kernel identity differs: {kernel}")
    else:
        if kernel_source(api, kernel) is not None:
            raise ValueError(f"Expected a fresh kernel version: {kernel}")
        with requests.Session() as http:
            http.auth = (owner, api.get_config_value(api.CONFIG_NAME_KEY))
            quota = _quota(http, MAX_HOURS * 2)

        def record_intent():
            with intent_path.open("x", encoding="utf-8") as stream:
                json.dump(dict(binding=journal, quota_before=quota), stream)

        response = push_kernel_with_accelerator(
            package_dir=package, credential_path=credentials, accelerator="NvidiaTeslaT4",
            release_report_path=package / "release-report.json", _before_post=record_intent)
        atomic_json_write(response, response_path)
    response = read(response_path) if response_path.is_file() else {}
    if response.get("status") == "submitted" and (response["kernel"], response["version_number"],
            response["invalid_dataset_sources"]) != (kernel, 1, []):
        raise ValueError(f"Kaggle push returned an unexpected kernel identity or mounts: {kernel}")
    for delay in (0, 3, 6, 12, 20, 30):
        time.sleep(delay)
        remote = kernel_source(api, kernel)
        if remote is None:
            continue
        actual = dict(kernel=kernel, kernel_id=remote.metadata.id, version_number=1)
        if response.get("status") == "submitted" and response.get("kernel_id") != actual["kernel_id"]:
            raise ValueError(f"Remote kernel ID differs from the push: {kernel}")
        proof = _verify_remote_kernel(remote, actual, metadata, entry.read_bytes())
        status = str(api.kernels_status(kernel).status).split(".")[-1].upper()
        verified = dict(**proof, scheduler_status=status, mounts=observed,
                        t4_estimated_hours=gate["t4_estimated_hours"][owner])
        atomic_json_write(verified, root / f"{owner}-kernel-verified.json")
        print(json.dumps(verified, indent=2), flush=True)
        return verified
    raise RuntimeError(f"Kernel version remains unobserved. Reconcile the existing intent: {kernel}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    sub = parser.add_subparsers(dest="operation", required=True)
    sub.add_parser("seal")
    sub.add_parser("gate")
    sub.add_parser("build")
    push = sub.add_parser("submit")
    push.add_argument("owner", choices=ACCOUNTS)
    push.add_argument("credentials", type=Path)
    args = parser.parse_args()
    if args.operation == "seal":
        seal(args.root)
    else:
        gate = smoke_gate(args.root)
        if args.operation == "gate":
            print(json.dumps(gate, indent=2))
        elif args.operation == "build":
            with _exclusive(args.root):
                print(build(args.root, gate))
        else:
            with _exclusive(Path(read(args.root / "release.json")["directory"]) / args.owner):
                release = Path(read(args.root / "release.json")["directory"])
                submit(args.root, release, gate, args.owner, args.credentials)
