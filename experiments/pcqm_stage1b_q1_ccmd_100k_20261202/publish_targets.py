"""Publish the private Kaggle1 targets and verify the pinned version-1 bytes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest

from molgap.common.kaggle import dataset_details, dataset_status
from molgap.distillation import atomic_json_write
from molgap.kaggle_submission import _poll_source_ready, connect_kaggle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from contract import ARRAY_FILES, DATASET, FIXED, OWNER, sha

MANIFEST = "target_manifest.json"


def fixed_mirrors(api):
    observed = {}
    for ref, (dataset_id, version) in FIXED.items():
        details = dataset_details(api, ref)
        files = api.dataset_list_files(ref, page_size=100).files
        if (details.id, details.current_version_number) != (dataset_id, version) or not files or (
                min(file.total_bytes for file in files) <= 0 or dataset_status(api, ref) != {"status": "ready"}):
            raise ValueError(f"Kaggle1 fixed mirror differs from its acceptance record: {ref}")
        observed[ref] = dict(id=dataset_id, version=version, files=len(files),
                             bytes=sum(file.total_bytes for file in files))
    return observed


def roundtrip(api, directory, remote):
    names = {*ARRAY_FILES, MANIFEST}
    details = dataset_details(api, DATASET)
    listing = api.dataset_list_files(DATASET, page_size=100)
    sizes = {file.name: file.total_bytes for file in listing.files}
    if details.current_version_number != 1 or sizes != {name: (directory / name).stat().st_size for name in names}:
        raise ValueError("Remote version-1 target inventory differs")
    remote.mkdir(exist_ok=True)

    def download(name):
        request = ApiDownloadDatasetRequest()
        request.owner_slug, request.dataset_slug = DATASET.split("/")
        request.dataset_version_number = 1
        request.file_name = name
        destination = remote / name
        temporary = destination.with_suffix(destination.suffix + ".partial")
        with api.build_kaggle_client() as client:
            with client.datasets.dataset_api_client.download_dataset(request) as response, temporary.open("wb") as sink:
                for block in response.iter_content(1 << 20):
                    sink.write(block)
        digest = sha(directory / name)
        if temporary.stat().st_size != sizes[name] or sha(temporary) != digest:
            raise ValueError(f"Version-1 bytes differ for {name}")
        temporary.replace(destination)
        return dict(path=name, sha256=digest, bytes=sizes[name])

    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        return list(pool.map(download, sorted(names)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("credentials", type=Path)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    directory, root = args.dataset, args.dataset.parent
    manifest = json.loads((directory / MANIFEST).read_bytes())
    for name in ARRAY_FILES:
        path = directory / name
        if manifest["files"][name] != dict(bytes=path.stat().st_size, sha256=sha(path)):
            raise ValueError(f"Local target changed after extraction: {name}")
    api = connect_kaggle(args.credentials)
    if api.get_config_value(api.CONFIG_NAME_USER) != OWNER:
        raise ValueError("Stage 1B requires Kaggle1 credentials")
    print(json.dumps(fixed_mirrors(api)), flush=True)
    state = dict(dataset=DATASET, version=1, target_manifest_sha256=sha(directory / MANIFEST))
    intent = root / "target-upload-intent.json"
    if not intent.exists() and dataset_status(api, DATASET) is None:
        atomic_json_write(dict(id=DATASET, title=DATASET.split("/")[1], licenses=[dict(name="CC-BY-SA-4.0")]),
                          directory / "dataset-metadata.json")
        with intent.open("x", encoding="utf-8") as handle:
            json.dump(state, handle)
        print(f"Uploading private version 1 of {DATASET}", flush=True)
        api.dataset_create_new(str(directory), public=False, quiet=True, convert_to_csv=False)
        print(f"Publication response received for {DATASET}", flush=True)
    if intent.exists() and json.loads(intent.read_bytes()) != state:
        raise ValueError("Target upload intent differs from the current bytes")
    status, _ = _poll_source_ready(api, DATASET)
    if status != {"status": "ready"}:
        raise RuntimeError("Target publication is unresolved. Reconcile the existing upload intent.")
    print("Downloading pinned version 1 for byte comparison", flush=True)
    files = roundtrip(api, directory, root / "target-v1-roundtrip")
    receipt = dict(status="REMOTE_DATASET_BYTES_VERIFIED", files=files, **state)
    atomic_json_write(receipt, root / "target-upload-receipt.json")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
