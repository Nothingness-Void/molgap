"""Fetch the fixed cohort and publish the two private target banks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import sys

from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest

from molgap.common.kaggle import dataset_details, dataset_status
from molgap.distillation import atomic_json_write
from molgap.kaggle_submission import _poll_source_ready, connect_kaggle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from contract import ACCOUNTS, FIXED_SHA, fixed_files, fixed_ref, read, sha, targets_ref

MANIFEST = "target_manifest.json"


def account_api(credentials, owner):
    api = connect_kaggle(credentials)
    if api.get_config_value(api.CONFIG_NAME_USER) != owner:
        raise ValueError(f"Credentials must belong to {owner}")
    return api


def inventory(api, ref, version, dataset_id=None):
    details = dataset_details(api, ref)
    listing = api.dataset_list_files(ref, page_size=100)
    sizes = {item.name: item.total_bytes for item in listing.files}
    if (details.current_version_number != version or (dataset_id is not None and details.id != dataset_id)
            or not sizes or min(sizes.values()) <= 0 or dataset_status(api, ref) != {"status": "ready"}):
        raise ValueError(f"Dataset version, identity or inventory differs: {ref}")
    return dict(id=details.id, version=version, files=sizes)


def stream_file(api, ref, version, name, expected, destination=None):
    request = ApiDownloadDatasetRequest()
    request.owner_slug, request.dataset_slug = ref.split("/")
    request.dataset_version_number = version
    request.file_name = name
    digest = hashlib.sha256()
    length = 0
    if destination is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".partial")
    with api.build_kaggle_client() as client:
        with client.datasets.dataset_api_client.download_dataset(request) as response:
            def consume(sink):
                nonlocal length
                for block in response.iter_content(4 << 20):
                    digest.update(block)
                    length += len(block)
                    if sink is not None:
                        sink.write(block)
            if destination is None:
                consume(None)
            else:
                with temporary.open("wb") as sink:
                    consume(sink)
    if (length, digest.hexdigest()) != (expected["bytes"], expected["sha256"]):
        raise ValueError(f"Version-{version} downloaded bytes differ: {ref}/{name}")
    if destination is not None:
        temporary.replace(destination)
    print(f"Verified {ref} v{version} {name} ({length:,} bytes)", flush=True)
    return dict(path=name, **expected)


def fetch_fixed(api, owner, directory):
    ref = fixed_ref(owner)
    dataset_id, version = ACCOUNTS[owner][:2]
    sizes = inventory(api, ref, version, dataset_id)["files"]
    directory.mkdir(parents=True, exist_ok=True)
    expected = dict(bytes=sizes["manifest.json"], sha256=FIXED_SHA)
    manifest = directory / "manifest.json"
    if not manifest.is_file():
        stream_file(api, ref, version, "manifest.json", expected, manifest)
    items = fixed_files(directory)

    def fetch(item):
        name = item["file"]
        dest = directory / name
        if dest.is_file() and sha(dest) == item["sha256"]:
            return
        local = Path("D:/molgap-data/pcqm_fixed_100k_v1") / name
        if local.is_file() and sha(local) == item["sha256"]:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(local, dest)
            return
        stream_file(api, ref, version, name, {k: item[k] for k in ("bytes", "sha256")}, dest)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, items))


def publish(api, owner, directory):
    manifest_path = directory / MANIFEST
    manifest = read(manifest_path)
    ref = targets_ref(owner)
    if manifest["bank"] != ACCOUNTS[owner][2]:
        raise ValueError(f"Target bank differs for {ref}")
    expected = {**manifest["files"], MANIFEST: dict(bytes=manifest_path.stat().st_size, sha256=sha(manifest_path))}
    state = dict(dataset=ref, version=1, target_manifest_sha256=expected[MANIFEST]["sha256"])
    intent = directory.parent / f"{owner}-dataset-intent.json"
    receipt = directory.parent / f"{owner}-dataset-receipt.json"
    if receipt.is_file():
        proof = read(receipt)
        if proof["status"] != "REMOTE_DATASET_BYTES_VERIFIED" or any(proof[key] != value for key, value in state.items()):
            raise ValueError(f"Retained receipt differs from the current target bank: {ref}")
        return proof
    for name, record in expected.items():
        path = directory / name
        if (path.stat().st_size, sha(path)) != (record["bytes"], record["sha256"]):
            raise ValueError(f"Local target bytes changed: {path}")
    if intent.is_file():
        if read(intent) != state:
            raise ValueError(f"Journaled target bytes differ: {ref}")
    elif dataset_status(api, ref) is None:
        atomic_json_write(dict(id=ref, title=ref.split("/")[1], licenses=[dict(name="CC-BY-SA-4.0")]),
                          directory / "dataset-metadata.json")
        with intent.open("x", encoding="utf-8") as stream:
            json.dump(state, stream)
        print(f"Uploading private version 1: {ref}", flush=True)
        api.dataset_create_new(str(directory), public=False, quiet=True, convert_to_csv=False)
    status, _ = _poll_source_ready(api, ref)
    if status != {"status": "ready"}:
        raise RuntimeError(f"Publication is unresolved for {ref}. Reconcile the recorded intent.")
    remote = inventory(api, ref, 1)
    if remote["files"] != {name: record["bytes"] for name, record in expected.items()}:
        raise ValueError(f"Remote version-1 inventory differs: {ref}")
    with ThreadPoolExecutor(max_workers=4) as pool:
        files = list(pool.map(lambda name: stream_file(api, ref, 1, name, expected[name]), sorted(expected)))
    proof = dict(status="REMOTE_DATASET_BYTES_VERIFIED", id=remote["id"], files=files, **state)
    atomic_json_write(proof, receipt)
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("fixed", "publish"))
    parser.add_argument("owner", choices=ACCOUNTS)
    parser.add_argument("credentials", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    api = account_api(args.credentials, args.owner)
    if args.operation == "fixed":
        fetch_fixed(api, args.owner, args.directory)
    else:
        print(publish(api, args.owner, args.directory), flush=True)
