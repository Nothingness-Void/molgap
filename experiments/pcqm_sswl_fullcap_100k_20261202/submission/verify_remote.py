"""Check the standalone Kaggle2 kernel and its accepted mirrors."""

import argparse
import json
from pathlib import Path

from molgap.common.kaggle import dataset_details, kernel_source
from molgap.kaggle_submission import _verify_remote_kernel, connect_kaggle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--credentials", type=Path, required=True)
    parser.add_argument("--response", type=Path)
    args = parser.parse_args()
    metadata = json.loads((args.package / "kernel-metadata.json").read_bytes())
    slug = metadata["id"]
    acceptance = Path("platforms/_records/kaggle/pcqm_fixed_datasets_kaggle2_v1/acceptance.json")
    pins = {item["ref"]: item for item in json.loads(acceptance.read_bytes())["datasets"].values()}
    if set(metadata["dataset_sources"]) != set(pins) or len(metadata["dataset_sources"]) != len(pins):
        raise ValueError("Expected both accepted Kaggle2 dataset mirrors")
    api = connect_kaggle(args.credentials)
    mirrors = {}
    for ref, pin in pins.items():
        details = dataset_details(api, ref)
        files = api.dataset_list_files(ref, page_size=100).files
        if ((details.id, details.current_version_number) != (pin["dataset_id"], pin["accepted_version"])
                or len(files) < pin["graph_shards"] + 1 or any(file.total_bytes <= 0 for file in files)
                or sum(file.total_bytes for file in files) < pin["graph_bytes"]):
            raise ValueError(f"Dataset version or file listing differs from the accepted mirror: {ref}")
        mirrors[ref] = {"id": details.id, "version": details.current_version_number,
                        "files": len(files), "bytes": sum(file.total_bytes for file in files)}
    remote = kernel_source(api, slug)
    if args.response is None:
        if remote is not None:
            raise ValueError(f"Kernel already exists: {slug}")
        proof = {"available_new_slug": slug}
    else:
        response = json.loads(args.response.read_bytes())
        entry = (args.package / metadata["code_file"]).read_bytes()
        proof = _verify_remote_kernel(remote, response, metadata, entry)
        status = api.kernels_status(slug)
        proof["scheduler_status"] = str(status.status).split(".")[-1]
        if proof["scheduler_status"] not in {"QUEUED", "RUNNING"}:
            raise ValueError(f"{slug} scheduler status is {proof['scheduler_status']}")
    print(json.dumps({**proof, "mirrors": mirrors}, indent=2))


if __name__ == "__main__":
    main()
