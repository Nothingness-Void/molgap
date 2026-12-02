"""Publish and verify the private, version-1 Stage 1A target dataset."""
import argparse
import json
from pathlib import Path

from hashlib import sha256
from zipfile import ZipFile

from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest

from molgap.common.kaggle import dataset_details, dataset_status
from molgap.distillation import atomic_json_write
from molgap.kaggle_submission import _poll_source_ready, connect_kaggle

OWNER = "nvoid912"
SLUG = OWNER + "/molgap-stage1a-p1-paircos-100k-20261202"
FIXED = (OWNER + "/pcqm4mv2-ogb-fixed-100k-v1", OWNER + "/pcqm4mv2-ogb-fixed-500k-scnet-v1")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("credentials", type=Path)
    p.add_argument("dataset", type=Path)
    args = p.parse_args()
    root = args.dataset.parent
    api = connect_kaggle(args.credentials)
    if api.get_config_value(api.CONFIG_NAME_USER) != OWNER:
        raise ValueError("Stage 1A is restricted to Kaggle3")
    for ref in FIXED:
        details = dataset_details(api, ref)
        files = api.dataset_list_files(ref).files
        if dataset_status(api, ref) != {"status": "ready"} or not files:
            raise ValueError(f"Fixed mirror is unavailable: {ref}")
        print(ref, details.current_version_number, len(files), flush=True)
    intent = root / "pair-upload-intent.json"
    if not intent.exists() and dataset_status(api, SLUG) is None:
        atomic_json_write(dict(id=SLUG, title=SLUG.split("/")[1], licenses=[dict(name="CC-BY-SA-4.0")]),
                          args.dataset / "dataset-metadata.json")
        with intent.open("x", encoding="utf-8") as out:
            json.dump(dict(dataset=SLUG, version=1), out)
        api.dataset_create_new(str(args.dataset), public=False, quiet=True, convert_to_csv=False)
        print(f"Publication response received for {SLUG}", flush=True)
    status, _ = _poll_source_ready(api, SLUG)
    if status != {"status": "ready"}:
        raise RuntimeError(f"Publication is still unresolved for {SLUG}. Reconcile the saved intent.")
    details = dataset_details(api, SLUG)
    if details.current_version_number != 1:
        raise ValueError("Target dataset must be version 1")
    remote = root / "verified-pairs"
    remote.mkdir(exist_ok=True)
    request = ApiDownloadDatasetRequest()
    request.owner_slug, request.dataset_slug = SLUG.split("/")
    request.dataset_version_number = 1
    archive = remote / (request.dataset_slug + ".zip")
    with api.build_kaggle_client() as client:
        response = client.datasets.dataset_api_client.download_dataset(request)
        api.download_file(response, str(archive), client.http_client(), quiet=True, resume=False)
    files = []
    with ZipFile(archive) as zipped:
        if set(zipped.namelist()) != {"pairs.npz", "pair_manifest.json"}:
            raise ValueError("Remote dataset contents differ from the two-file contract")
        for name in sorted(zipped.namelist()):
            local = (args.dataset / name).read_bytes()
            if zipped.read(name) != local:
                raise ValueError(f"Remote SHA256 mismatch: {name}")
            files.append(dict(path=name, sha256=sha256(local).hexdigest(), bytes=len(local)))
    receipt = dict(status="REMOTE_DATASET_BYTES_VERIFIED", dataset=SLUG, version=1, files=files)
    atomic_json_write(receipt, root / "pair-upload-receipt.json")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
