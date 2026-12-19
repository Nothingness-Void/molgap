"""Rehearse the packaged trainer on CUDA with 4,096 authorized training rows."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import mkdtemp
from types import SimpleNamespace

import torch
from torch_geometric.data import Batch, Data

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build_colab_code_bundle import EXPERIMENT, build, source_files
from packed_store import Packed325MStore
from train_325m_tgt import (
    ARMS,
    ARTIFACTS,
    SANITY_SCOPE,
    DistanceInput,
    ExpectedRBFDistanceInput,
    TGTNet,
    check_step_finite,
    configure_precision,
    rng_digests,
    symmetric_distances,
)
from sidecar import NBINS, centers_to_distance, pair_index

from molgap.gptrans_execution_backend import prepare_layout
from molgap.training_reproducibility import assert_finite_state_dict, atomic_json, sha256_file
from molgap.v4_runtime import state_dict_sha256

ROWS, BATCH, PASSES, SANITY_ROWS = 4096, 128, 2, 512
STORE_ROOT = Path("D:/molgap-artifacts/tgt-325m-s2s3-colab-20261207")
M1_PATH = Path("D:/molgap-artifacts/tgt-m1-full-hreg-ims-20261205/retrieved/final_ema.pt")


def reference_batch(packed, ids):
    items = []
    for row in ids.tolist():
        n0, n1 = packed["node_ptr"][row:row + 2].tolist()
        e0, e1 = packed["edge_ptr"][row:row + 2].tolist()
        items.append(Data(
            x=packed["all_x"][n0:n1].long(),
            edge_index=packed["all_edge_index"][:, e0:e1].long(),
            edge_attr=packed["all_edge_attr"][e0:e1].long(),
            y=packed["all_y"][row:row + 1],
            pos=packed["all_pos"][n0:n1],
            valid_mol=packed["all_valid"][row:row + 1],
        ))
    return prepare_layout(Batch.from_data_list(items))


@torch.no_grad()
def verify_batches(store, packed_path):
    packed = torch.load(packed_path, map_location="cpu", weights_only=True, mmap=True)
    torch.manual_seed(42)
    model = TGTNet("m1").to(store.device).eval()
    sizes = store.node_ptr_cpu.diff()
    large = int(sizes.argmax())
    edgeless = torch.where(store.edge_ptr_cpu.diff() == 0)[0][:3]
    cases = [torch.tensor([large, 0, 17, 3, 17, ROWS - 1]), torch.arange(97, 97 + BATCH)]
    if edgeless.numel():
        cases.append(edgeless)
    arange = torch.arange(BATCH, device=store.device)
    for ids in cases:
        reference = reference_batch(packed, ids).to(store.device)
        gpu_ids = ids.to(store.device)
        sync_mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            actual = store.build_batch(ids, gpu_ids, arange)
            topology = store.build_batch(ids, gpu_ids, arange, include_geometry=False)
        finally:
            torch.cuda.set_sync_debug_mode(sync_mode)
        assert not hasattr(topology, "pos") and not hasattr(topology, "valid_mol")
        for name in ("x", "edge_index", "edge_attr", "batch", "ptr", "y", "pos", "valid_mol"):
            lhs, rhs = getattr(actual, name), getattr(reference, name)
            if lhs.dtype == torch.float32:
                lhs, rhs = lhs.view(torch.int32), rhs.view(torch.int32)
            assert lhs.dtype == rhs.dtype and torch.equal(lhs, rhs), name
        assert actual.num_graphs == reference.num_graphs
        lhs, rhs = actual.execution_layout, reference.execution_layout
        assert lhs["batch_size"] == rhs["batch_size"] and lhs["max_nodes"] == rhs["max_nodes"]
        for key in ("mask", "flat_index"):
            assert torch.equal(lhs[key], rhs[key]), key
        for actual_edge, expected_edge in zip(lhs["edges"], rhs["edges"], strict=True):
            assert torch.equal(actual_edge, expected_edge)
        gap, pair = model(topology)
        expected_gap, expected_pair = model(reference)
        torch.testing.assert_close(gap, expected_gap, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(pair, expected_pair, rtol=1e-5, atol=1e-6)
    return len(cases)


@torch.no_grad()
def verify_expected_rbf():
    original = DistanceInput(32).cuda()
    mask = torch.tensor([[True, True, True, True], [True, True, False, False]], device="cuda")
    batch = SimpleNamespace(execution_layout={"mask": mask})
    indices = pair_index(batch, only_valid=False)
    bins = torch.tensor([0, 1, 10, 20, 31, 62, 63], device="cuda")
    probs = torch.nn.functional.one_hot(bins, NBINS).float()
    distances = symmetric_distances(centers_to_distance(bins), mask, indices)

    converted = ExpectedRBFDistanceInput.from_pretrained(original)
    encoded = converted(probs, mask, indices)
    assert torch.count_nonzero(encoded).item() == 0
    torch.testing.assert_close(encoded, original(distances, mask), rtol=1e-5, atol=1e-6)

    # Nonzero output weights exercise the copied columns and one-hot RBF table.
    original.mlp[2].weight.normal_(std=0.1)
    original.mlp[2].bias.normal_(std=0.1)
    converted = ExpectedRBFDistanceInput.from_pretrained(original)
    assert torch.count_nonzero(converted.mlp[0].weight[:, -2:]).item() == 0
    torch.testing.assert_close(converted(probs, mask, indices), original(distances, mask),
                               rtol=1e-5, atol=1e-6)


def verify_nonfinite_guard():
    finite = torch.tensor(1.0, device="cuda")
    for loss, norm in ((torch.full_like(finite, float("nan")), finite),
                       (finite, torch.full_like(finite, float("inf")))):
        try:
            check_step_finite(loss, norm, 1, 1)
        except FloatingPointError:
            continue
        raise AssertionError("Non-finite step reached the optimizer boundary")


def extract_bundle(work):
    archive_path = build(work / "colab_code.tar.gz")
    root = work / "bundle"
    root.mkdir()
    expected = {target.as_posix(): source for source, target in source_files()}
    with tarfile.open(archive_path, "r:gz") as archive:
        entries = archive.getmembers()
        assert len(entries) == len(expected) and {item.name for item in entries} == expected.keys()
        assert all(item.isfile() for item in entries)
        archive.extractall(root, members=entries)
    for name, source in expected.items():
        assert sha256_file(root / name) == sha256_file(source), name
    return root, {"files": len(expected), "sha256": sha256_file(archive_path)}


def run_trainer(root, stage, output, args, m2, *, pause):
    script = EXPERIMENT / "train_325m_tgt.py"
    command = [sys.executable, "-B", str(script), "--stage", stage, "--store", str(args.store),
               "--manifest", str(args.manifest), "--output", str(output), "--rows", str(ROWS),
               "--batch-size", str(BATCH), "--passes", str(PASSES), "--sanity-rows", str(SANITY_ROWS)]
    if stage != "stage2":
        command += ["--m1", str(args.m1), "--m2", str(m2)]
    if pause:
        command += ["--stop-after-pass", "1"]
    output.mkdir(exist_ok=True)
    log_path = output / ("pause.log" if pause else "resume.log")
    env = dict(os.environ, PYTHONPATH=".")
    print(f"{stage} {'pause' if pause else 'resume'} -> {log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
    expected = 2 if pause else 0
    if result.returncode != expected:
        raise RuntimeError(f"{stage} exited {result.returncode}, expected {expected}\n{log_path.read_text()[-4000:]}")
    lines = log_path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.startswith("{")]


def verify_artifacts(output, stage, m1_hash, m1_digest, m2_digest, resumed):
    marker = json.loads((output / "completion_manifest.json").read_bytes())
    progress = json.loads((output / "training_progress.json").read_bytes())
    provenance = json.loads((output / "run_provenance.json").read_bytes())
    sanity = json.loads((output / "in_sample_sanity.json").read_bytes())
    last = output / "last_checkpoint.pt"
    state = torch.load(last, map_location="cpu", weights_only=True)
    assert marker["status"] == "COMPLETE" and marker["completed_passes"] == PASSES
    assert progress["status"] == "complete" and progress["optimizer_steps"] == PASSES * ROWS // BATCH
    assert state["completed_passes"] == PASSES
    assert marker["last_checkpoint_sha256"] == sha256_file(last)
    assert marker["artifacts"] == {name: sha256_file(output / name) for name in ARTIFACTS}
    assert not list(output.glob(".*.tmp"))
    identity = marker["identity"]
    assert provenance["identity"] == state["identity"] == identity
    assert identity["stage"] == stage and identity["arm"] == ARMS[stage] and identity["inputs_verified"]
    assert identity["m1_checkpoint_sha256"] == m1_digest and identity["m2_checkpoint_sha256"] == m2_digest
    assert provenance["source_idx_start"] == 0 and provenance["source_idx_stop"] == ROWS
    assert provenance["m1_weight_sha256"] == state["m1_weight_sha256"] == m1_hash
    records = state["pass_records"]
    assert records == provenance["training_passes"] and len(records) == PASSES
    assert resumed == records[0]["rng_sha256"]
    assert records[-1]["rng_sha256"] == rng_digests(state["rng_cpu"], state["rng_cuda"])
    assert_finite_state_dict(state["model"], label="checkpoint model")
    assert_finite_state_dict(state["ema"], label="checkpoint EMA")
    for index, tensors in state["optimizer"]["state"].items():
        assert_finite_state_dict(tensors, label=f"optimizer parameter {index}")
    ema_hash = state_dict_sha256(state["ema"])
    for name in ("final_ema.pt", "selected_model.pt"):
        artifact = torch.load(output / name, map_location="cpu", weights_only=True)
        assert artifact["weights"] == "ema" and artifact["stage"] == stage and artifact["passes"] == PASSES
        assert artifact["norm"] == identity["config"]["norm"] and artifact["identity"] == identity
        assert state_dict_sha256(artifact["model"]) == ema_hash
    assert sanity["scope"] == SANITY_SCOPE and sanity["rows"] == SANITY_ROWS and sanity["tf32"] is False
    assert all(math.isfinite(value) for value in sanity.values() if isinstance(value, float))
    if stage == "stage2":
        clean, zero, shuffled = (sanity[key] for key in
                                  ("clean_dft_mae_meV", "zero_distance_mae_meV", "shuffled_distance_mae_meV"))
        assert sanity["usage_margin_meV"] == min(zero, shuffled) - clean
        assert 0 < sanity["scored_rows"] <= SANITY_ROWS
    else:
        assert sanity["m1_unchanged"] and all(record["m1_unchanged"] for record in records)
        method = "lhs" if stage == "stage3_m3" else "m1_dropout_expected_rbf"
        assert sanity["k8_method"] == method
        assert min(sanity["k1_mae_meV"], sanity["k8_mae_meV"]) >= 0
    return {"pause_exit": 2, "resume_exit": 0, "sanity": sanity, "ema_weight_sha256": ema_hash,
            "peak_allocated_bytes": provenance["peak_allocated_bytes"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=STORE_ROOT / "pcqm_325m_minustail_store.pt")
    parser.add_argument("--manifest", type=Path, default=STORE_ROOT / "kaggle_dataset" / "bundle_manifest.json")
    parser.add_argument("--m1", type=Path, default=M1_PATH)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args(argv)
    for name in ("store", "manifest", "m1", "output"):
        setattr(args, name, getattr(args, name).resolve())
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the local GPU rehearsal")

    args.output.mkdir(parents=True, exist_ok=True)
    work = Path(mkdtemp(prefix="rehearsal-", dir=args.output))
    bundle_root, bundle_evidence = extract_bundle(work)
    configure_precision(False)
    store = Packed325MStore(args.store, args.manifest, max_rows=ROWS)
    m1_digest = sha256_file(args.m1)
    assert m1_digest == store.manifest["m1_final_ema_sha256"]
    m1_weights = torch.load(args.m1, map_location="cpu", weights_only=True)["model"]
    m1_hash = state_dict_sha256(m1_weights)
    parity_cases = verify_batches(store, args.store)
    verify_expected_rbf()
    verify_nonfinite_guard()
    del store, m1_weights
    torch.cuda.empty_cache()

    report = dict(status="PASS", gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                  rows=ROWS, batch_size=BATCH, passes=PASSES, sanity_rows=SANITY_ROWS,
                  work_dir=str(work), bundle=bundle_evidence, batch_parity_cases=parity_cases,
                  expected_rbf_parity=True, nonfinite_guard=True, stages={})
    m2 = work / "stage2" / "final_ema.pt"
    for stage in ARMS:
        output = work / stage
        paused = run_trainer(bundle_root, stage, output, args, m2, pause=True)
        pause_progress = json.loads((output / "training_progress.json").read_bytes())
        assert paused[-1] == pause_progress and pause_progress["status"] == "paused"
        assert pause_progress["completed_passes"] == 1 and pause_progress["optimizer_steps"] == ROWS // BATCH
        assert (output / "last_checkpoint.pt").is_file() and not (output / "completion_manifest.json").exists()
        assert not (output / "final_ema.pt").exists()
        logs = run_trainer(bundle_root, stage, output, args, m2, pause=False)
        resumed, = (record for record in logs if record.get("status") == "resumed")
        assert resumed["completed_passes"] == 1 and resumed["rng_sha256"] == pause_progress["rng_sha256"]
        assert logs[-1]["status"] == "complete"
        stage3 = stage != "stage2"
        report["stages"][stage] = verify_artifacts(
            output, stage, m1_hash if stage3 else None, m1_digest if stage3 else None,
            sha256_file(m2) if stage3 else None, resumed["rng_sha256"],
        )
    assert sha256_file(args.m1) == m1_digest
    report["m1_checkpoint_sha256"] = m1_digest
    report_path = work / "verification_rehearsal.json"
    atomic_json(report_path, report)
    print(report_path, flush=True)


if __name__ == "__main__":
    main()
