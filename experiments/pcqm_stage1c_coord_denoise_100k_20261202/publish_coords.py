"""Verify Kaggle2 fixed mounts and byte-round-trip the private coordinate dataset."""
import argparse
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile, is_zipfile

from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest

from molgap.common.kaggle import dataset_details, dataset_status
from molgap.distillation import atomic_json_write
from molgap.kaggle_submission import _poll_source_ready, connect_kaggle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cohorts import COORD_FILES, COORDINATES, DEV, FIXED, OWNER, TRAIN, sha256_file


def connect(credentials):
    api = connect_kaggle(credentials)
    if api.get_config_value(api.CONFIG_NAME_USER) != OWNER:
        raise ValueError("Stage 1C requires the Kaggle2 account")
    return api


def inventory(api, refs):
    mounts = {}
    for ref in refs:
        details = dataset_details(api, ref)
        files = {f.name: f.total_bytes for f in api.dataset_list_files(ref, page_size=100).files}
        if (details.current_version_number != 1 or dataset_status(api, ref) != {"status": "ready"}
                or not files or min(files.values()) <= 0):
            raise ValueError(f"Unavailable or empty version-1 dataset: {ref}")
        if ref in FIXED:
            required = TRAIN if ref == next(iter(FIXED)) else DEV
            if details.id != FIXED[ref] or not {"manifest.json", *(p for p, _ in required)} <= files.keys():
                raise ValueError(f"Fixed mirror differs from Kaggle2 record: {ref} id={details.id}, files={list(files)}")
        mounts[ref] = dict(id=details.id, version=1, files=files)
    return mounts


def download(api, ref, path, file_name=None):
    request = ApiDownloadDatasetRequest()
    request.owner_slug, request.dataset_slug = ref.split("/")
    request.dataset_version_number = 1
    if file_name is not None:
        request.file_name = file_name
    with api.build_kaggle_client() as client:
        response = client.datasets.dataset_api_client.download_dataset(request)
        api.download_file(response, str(path), client.http_client(), quiet=True, resume=False)


def fetch_dev(api, root, mounts):
    ref = tuple(FIXED)[1]
    (rel, digest), = DEV
    if rel not in mounts[ref]["files"]:
        raise ValueError(f"Fixed development shard missing on {ref}: {rel}")
    out = root / "fixed-dev" / rel
    if out.is_file() and sha256_file(out) == digest:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    downloaded = out.with_suffix(".download")
    download(api, ref, downloaded, rel)
    unpacked = downloaded
    if is_zipfile(downloaded) and sha256_file(downloaded) != digest:
        unpacked = out.with_suffix(".unpacked")
        with ZipFile(downloaded) as zipped:
            (member,) = zipped.namelist()
            if Path(member).name != out.name:
                raise ValueError("Single-file dev download contains another file")
            with zipped.open(member) as src, unpacked.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    if sha256_file(unpacked) != digest:
        raise ValueError("Version-1 dev shard SHA256 differs")
    unpacked.replace(out)
    downloaded.unlink(missing_ok=True)
    print(f"Verified fixed dev shard {rel} SHA256 {digest}", flush=True)


def publish(api, root):
    directory = root / "coordinate-dataset"
    manifest = json.loads((directory / COORD_FILES[0]).read_bytes())
    if sha256_file(directory / COORD_FILES[1]) != manifest["sha256"] or not manifest["p1_coordinates_exact"]:
        raise ValueError("Coordinate payload has not passed extraction verification")
    intent = root / "coordinate-upload-intent.json"
    if not intent.exists() and dataset_status(api, COORDINATES) is None:
        atomic_json_write(dict(id=COORDINATES, title="MolGap Stage 1C DFT Coords 100K 20261202",
                               licenses=[dict(name="CC-BY-4.0")]), directory / "dataset-metadata.json")
        with intent.open("x", encoding="utf-8") as out:
            json.dump(dict(dataset=COORDINATES, version=1, sha256=manifest["sha256"]), out)
        api.dataset_create_new(str(directory), public=False, quiet=True, convert_to_csv=False)
        print(f"Publication response received for {COORDINATES}", flush=True)
    status, _ = _poll_source_ready(api, COORDINATES)
    if status != {"status": "ready"}:
        raise RuntimeError("Coordinate publication is unresolved. Reconcile the saved intent.")
    remote = inventory(api, [COORDINATES])[COORDINATES]
    archive = root / "verified-coordinate-dataset-v1.zip"
    download(api, COORDINATES, archive)
    files = []
    with ZipFile(archive) as zipped:
        if sorted(zipped.namelist()) != sorted(COORD_FILES):
            raise ValueError("Remote coordinate dataset differs from the two-file contract")
        for name in COORD_FILES:
            path = directory / name
            local = path.read_bytes()
            if zipped.read(name) != local or remote["files"][name] != len(local):
                raise ValueError(f"Remote coordinate bytes differ: {name}")
            files.append(dict(path=name, sha256=sha256_file(path), bytes=len(local)))
    receipt = dict(status="REMOTE_DATASET_BYTES_VERIFIED", dataset=COORDINATES, id=remote["id"],
                   version=1, files=files)
    atomic_json_write(receipt, root / "coordinate-upload-receipt.json")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fetch-dev", "publish"))
    parser.add_argument("root", type=Path)
    parser.add_argument("credentials", type=Path)
    args = parser.parse_args()
    kaggle = connect(args.credentials)
    fixed = inventory(kaggle, FIXED)
    if args.mode == "fetch-dev":
        fetch_dev(kaggle, args.root, fixed)
    else:
        publish(kaggle, args.root)
