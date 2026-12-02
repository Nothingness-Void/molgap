"""Build, release-check and submit the three-mount standalone Kaggle script."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import requests

from molgap.common.kaggle import dataset_details, kernel_source
from molgap.distillation import atomic_json_write
from molgap.experiment_package import build_experiment_source_package
from molgap.experiment_preflight import check_release_inputs
from molgap.experiment_spec import ExperimentSpec
from molgap.kaggle_accelerator_push import push_kernel_with_accelerator
from molgap.kaggle_submission import _quota, _verify_remote_kernel, connect_kaggle
from molgap.source_dependencies import discover_source_dependencies
from molgap.v4_bundle import _payload

from train import ARMS, WEIGHT, bare_model

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OWNER = "nvoid912"
TARGETS = OWNER + "/molgap-stage1a-p1-paircos-100k-20261202"
FIXED = {
    OWNER + "/pcqm4mv2-ogb-fixed-100k-v1": (12066473, 5),
    OWNER + "/pcqm4mv2-ogb-fixed-500k-scnet-v1": (12066481, 13),
}
KERNEL = OWNER + "/molgap-stage1a-pair-distill-t4x2-100k-20261202-s42"
BASE = "experiments/pcqm_gptrans_bondlocal_pairnorm_100k"
BASE_RECIPE = BASE + ("/generated/59d3a4973b44bb6b38b8870d50b1d5d63e02926265207fbb76925aa09eb5faf7"
                      "/pair_update_norm/recipe.json")

BOOTSTRAP = """\
import base64
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from tarfile import open as tar_open

SOURCE = {payload!r}
SOURCE_SHA = {archive_sha!r}
SOURCE_COMMIT = {commit!r}
EXPERIMENT = {experiment!r}
DATASETS = {datasets!r}
INIT_SHA = {initialization!r}
# Two GPU workers run two arms each so the whole T4x2 box is used in parallel.
WORKERS = (("0", ("scratch", "teacher_2d_cos")), ("1", ("shuffled_3d_cos", "real_3d_cos")))


def digest(model):
    value = hashlib.sha256()
    for tensor in model.state_dict().values():
        value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def worker_environment(source, gpu):
    environment = os.environ.copy()
    environment.update(dict(CUDA_VISIBLE_DEVICES=gpu, PYTHONPATH=str(source / "src"),
                            PYTHONHASHSEED="42", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                            OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", MOLGAP_TORCH_THREADS="2"))
    return environment


def run():
    for module, wheel in (("torch_geometric", "torch-geometric==2.6.1"), ("ogb", "ogb==1.3.6")):
        if importlib.util.find_spec(module) is None:
            subprocess.run([sys.executable, "-m", "pip", "install", wheel], check=True)
    archive = base64.b85decode(SOURCE)
    if hashlib.sha256(archive).hexdigest() != SOURCE_SHA:
        raise ValueError("Embedded source SHA256 mismatch")
    output = Path("/kaggle/working/stage1a")
    source = Path(tempfile.mkdtemp(prefix="stage1a-source-"))
    with tar_open(fileobj=io.BytesIO(archive), mode="r:gz") as bundle:
        for member in bundle.getmembers():
            path = (source / member.name).resolve()
            if not path.is_relative_to(source) or not member.isfile():
                raise ValueError("Unexpected embedded source member")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(bundle.extractfile(member).read())
    entry = source / EXPERIMENT / "train.py"
    sys.path[:0] = [str(source / "src"), str(source / EXPERIMENT)]
    import train
    import torch
    torch.manual_seed(train.SEED)
    model = train.bare_model()
    observed = digest(model)
    del model
    if sys.argv[1:] == ["--check-imports"]:
        if observed != INIT_SHA:
            raise ValueError("CPU backbone initialization differs from the RTX smoke gate")
        print("Embedded source and exact CPU backbone verified")
        return
    names = [line.strip() for line in subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).splitlines() if line.strip()]
    print("GPU allocation:", names, flush=True)
    if len(names) != 2 or not all("T4" in name for name in names):
        raise RuntimeError("Expected Kaggle T4x2, received " + repr(names))
    if observed != INIT_SHA:
        print("CPU backbone digest differs from the local RTX smoke:", observed, flush=True)

    def mount(ref, witness):
        owner, slug = ref.split("/")
        root = Path("/kaggle/input")
        nested = root / "datasets" / owner / slug
        flat = root / slug
        matches = [path for path in (nested, flat) if (path / witness).is_file()]
        if len(matches) != 1:
            raise ValueError("Expected exactly one mount for " + ref)
        return matches[0]

    roots = [mount(ref, witness) for ref, witness in zip(
        DATASETS, ("manifest.json", "manifest.json", "pair_manifest.json"))]
    output.mkdir(parents=True, exist_ok=True)
    (output / "run_provenance.json").write_text(json.dumps(dict(
        source_commit=SOURCE_COMMIT, source_archive_sha256=SOURCE_SHA,
        local_init_sha256=INIT_SHA, kaggle_cpu_init_sha256=observed,
        dataset_mounts=DATASETS, device=torch.cuda.get_device_name(), gpus=names,
        torch=torch.__version__, gpu_workers=dict(WORKERS))))
    shared = worker_environment(source, "0")
    workers = []
    for gpu, arms in WORKERS:
        command = [sys.executable, "-u", str(entry), "--train", str(roots[0]), "--dev", str(roots[1]),
                   "--targets", str(roots[2]), "--output", str(output), "--arms", ",".join(arms)]
        print("Launching", ",".join(arms), "on", names[int(gpu)], flush=True)
        workers.append((",".join(arms), subprocess.Popen(command, env=worker_environment(source, gpu))))
    failures = []
    for arms, worker in workers:
        code = worker.wait()
        if code:
            failures.append((arms, code))
    if failures:
        raise RuntimeError("Dual-GPU worker failures: " + repr(failures))
    subprocess.check_call([sys.executable, "-u", str(entry), "--dev", str(roots[1]),
                           "--output", str(output), "--finalize-only"], env=shared)
    print("Four arms finished on two T4 GPUs; summary.json and decision.json written", flush=True)


if __name__ == "__main__":
    run()
"""

# Kaggle arms run two at a time on the two T4 GPUs; the slower pair sets the walltime.
GPU_GROUPS = (("scratch", "teacher_2d_cos"), ("shuffled_3d_cos", "real_3d_cos"))


def release_gate(smoke_root):
    smoke = json.loads((smoke_root / "summary.json").read_bytes())
    if set(smoke) != set(ARMS) or len({r["initialization_sha256"] for r in smoke.values()}) != 1:
        raise ValueError("Smoke arms or backbone initialization differ")
    wall = {}
    for arm in ARMS:
        result = smoke[arm]
        first, second = result["passes"]
        if not result["finite_gradients_all_updates"] or result["peak_reserved_bytes"] >= 8_000_000_000:
            raise ValueError(f"Gradient or VRAM gate failed for {arm}")
        if not all(row["train_rows"] == 100_000 for row in (first, second)):
            raise ValueError(f"Full training coverage failed for {arm}")
        if second["normalized_gap_l1"] >= first["normalized_gap_l1"] or second["total_loss"] >= first["total_loss"]:
            raise ValueError(f"Loss gate failed for {arm}")
        if arm in ("teacher_2d_cos", "real_3d_cos") and second["pair_mse"] >= first["pair_mse"]:
            raise ValueError(f"Pair MSE did not fall for {arm}")
        if arm != "scratch" and any(WEIGHT * r["pair_mse"] >= r["normalized_gap_l1"] for r in (first, second)):
            raise ValueError(f"Auxiliary term overwhelmed gap L1 in {arm}")
        wall[arm] = max(first["wall_seconds"], second["wall_seconds"]) + 2
    parallel = max(sum(wall[arm] for arm in group) for group in GPU_GROUPS)
    estimate = (parallel * 2.5 * 60 + 300) / 3600
    if estimate > 8.0:
        raise ValueError(f"Dual T4 estimate {estimate:.4f} hours exceeds the eight-hour cap")
    return dict(t4_estimated_hours=estimate, gpu_parallelism=2, slowdown_factor=2.5,
                local_checkpoint_allowance_per_pass=2, startup_seconds=300,
                initialization_sha256=smoke["scratch"]["initialization_sha256"])


def build(root, metadata, gate):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True):
        raise ValueError("Standalone release requires a clean committed worktree")
    relative = HERE.relative_to(ROOT).as_posix()
    modules = ("molgap.distillation", "molgap.gptrans_bond_pair_norm", "molgap.gptrans_execution_backend",
               "molgap.data.packed_graph", "molgap.pcqm_wedge", "molgap.training.core",
               "molgap.k1_screen_training", "molgap.family_training_runner", "molgap.family_training_data")
    roots = [relative + "/train.py", relative + "/protocol.md", relative + "/trajectory.json",
             relative + "/kernel-metadata.json", BASE_RECIPE, "src/molgap/packed_graph_dataset.py",
             *("src/" + name.replace(".", "/") + ".py" for name in modules)]
    paths = discover_source_dependencies(ROOT, roots).source_files
    package = root / "kernel"
    package.mkdir(exist_ok=False)
    source = root / "source"
    # The existing release checker verifies the shared backbone + clean imports.
    # The standalone four-arm objective and split are verified by the RTX smoke.
    base_spec = json.loads((ROOT / BASE / "baseline_data_declaration.json").read_bytes())
    arm = base_spec["arms"][0]
    arm["addons"][0].update(name="gptrans_degree_bond_local_pair_update_norm",
        source_sha256=hashlib.sha256(_payload(ROOT / "src/molgap/gptrans_bond_pair_norm.py")).hexdigest())
    arm["training"]["recipe"]["sha256"] = hashlib.sha256(_payload(ROOT / BASE_RECIPE)).hexdigest()
    spec = ExperimentSpec(base_spec)
    result = build_experiment_source_package(spec, ROOT, paths, source)
    archive = source / "source.tar.gz"
    entry = BOOTSTRAP.format(payload=base64.b85encode(archive.read_bytes()).decode("ascii"),
        archive_sha=result["archive_sha256"], commit=commit, experiment=relative,
        datasets=tuple(metadata["dataset_sources"]), initialization=gate["initialization_sha256"])
    compile(entry, metadata["code_file"], "exec")
    (package / metadata["code_file"]).write_bytes(entry.encode("utf-8"))
    (package / "kernel-metadata.json").write_bytes(_payload(HERE / "kernel-metadata.json"))
    subprocess.run([sys.executable, "-I", str(package / metadata["code_file"]), "--check-imports"], check=True)
    import torch
    torch.set_num_threads(4)
    initialization = root / "release-init.pt"
    torch.save(bare_model().state_dict(), initialization)
    arm_id = arm["arm_id"]
    manifest_copy = root / "release-manifest.json"
    manifest_copy.write_bytes(_payload(ROOT / "platforms/_records/kaggle/pcqm_fixed_datasets_kaggle3_v1/100k/manifest.json"))
    release = check_release_inputs(spec, source, expected_package_identity=result["package_identity"],
        recipe_files={arm_id: BASE_RECIPE}, initial_states={arm_id: initialization},
        required_modules=modules, entry_script=package / metadata["code_file"],
        dataset_manifests={arm_id: manifest_copy})
    atomic_json_write(release, root / "release-report.json")
    if release["status"] != "LOCAL_RELEASE_INPUTS_VERIFIED":
        raise ValueError("Standalone backbone release checks failed. See release-report.json.")
    return package


def remote_mirrors(api, receipt):
    observed = {}
    for ref in [*FIXED, TARGETS]:
        details = dataset_details(api, ref)
        files = api.dataset_list_files(ref, page_size=100).files
        downloadable = {f.name: f.total_bytes for f in files}
        if details.current_version_number != 1 or not files or min(downloadable.values()) <= 0:
            raise ValueError(f"Unavailable version-1 mirror: {ref}")
        if ref in FIXED:
            if (details.id, len(files)) != FIXED[ref]:
                raise ValueError(f"Fixed mirror differs from acceptance record: {ref}")
        elif downloadable != {f["path"]: f["bytes"] for f in receipt["files"]}:
            raise ValueError("Uploaded pair target inventory differs")
        observed[ref] = dict(id=details.id, version=1, files=len(files), bytes=sum(downloadable.values()))
    return observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("credentials", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    root = args.root
    metadata = json.loads((HERE / "kernel-metadata.json").read_bytes())
    if (metadata["id"] != KERNEL or metadata["dataset_sources"] != [*FIXED, TARGETS]
            or metadata["is_private"] is not True or not metadata["enable_gpu"]):
        raise ValueError("Unexpected standalone metadata")
    gate = release_gate(root / "smoke-fp32")
    receipt = json.loads((root / "pair-upload-receipt.json").read_bytes())
    if receipt["dataset"] != TARGETS or receipt["status"] != "REMOTE_DATASET_BYTES_VERIFIED" or receipt["version"] != 1:
        raise ValueError("The pair dataset byte round-trip has not been verified")
    journal = root / "kernel-intent.json"
    response_path = root / "kernel-push-response.json"
    if not (root / "kernel").exists():
        package = build(root, metadata, gate)
    else:
        package = root / "kernel"
    entry = (package / metadata["code_file"]).read_bytes()
    gate["entry_sha256"] = hashlib.sha256(entry).hexdigest()
    if json.loads((package / "kernel-metadata.json").read_bytes()) != metadata:
        raise ValueError("Prepared metadata differs from reviewed metadata")
    api = connect_kaggle(args.credentials)
    if api.get_config_value(api.CONFIG_NAME_USER) != OWNER:
        raise ValueError("Stage 1A is restricted to Kaggle3")
    mirrors = remote_mirrors(api, receipt)
    if not args.execute:
        print(json.dumps(dict(gate=gate, mounts=mirrors), indent=2))
        return
    if not journal.exists():
        if kernel_source(api, KERNEL) is not None:
            raise ValueError("Kernel already exists. Reconcile its provenance before any POST.")
        with requests.Session() as http:
            http.auth = (OWNER, api.get_config_value(api.CONFIG_NAME_KEY))
            quota = _quota(http, 8)
        with journal.open("x", encoding="utf-8") as out:
            json.dump(dict(kernel=KERNEL, quota_before=quota, **gate), out)
        response = push_kernel_with_accelerator(package_dir=package, credential_path=args.credentials,
                                                accelerator="NvidiaTeslaT4", release_report_path=root / "release-report.json")
        atomic_json_write(response, response_path)
    intent = json.loads(journal.read_bytes())
    if intent["entry_sha256"] != gate["entry_sha256"]:
        raise ValueError("Journal's immutable entry SHA256 disagrees")
    response = json.loads(response_path.read_bytes()) if response_path.exists() else {}
    for delay in (0, 5, 10, 15, 20):
        if delay:
            time.sleep(delay)
        remote = kernel_source(api, KERNEL)
        if remote is None:
            continue
        if response.get("status") != "submitted":
            response = dict(kernel=KERNEL, kernel_id=remote.metadata.id, version_number=1)
        proof = _verify_remote_kernel(remote, response, metadata, entry)
        status = str(api.kernels_status(KERNEL).status).split(".")[-1].upper()
        if status in {"QUEUED", "RUNNING"}:
            break
    else:
        raise RuntimeError("Kernel is not observed QUEUED or RUNNING. Reconcile the saved intent.")
    verified = dict(**proof, scheduler_status=status, mounts=mirrors, t4_estimated_hours=gate["t4_estimated_hours"])
    atomic_json_write(verified, root / "kernel-verified.json")
    print(json.dumps(verified, indent=2))


if __name__ == "__main__":
    main()
