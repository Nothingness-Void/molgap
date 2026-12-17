import hashlib
import json
from molgap.experiment_launch import canonical_json
from test_experiment_package import repo
from test_run_acceptance_integration import _materialize_shared_case, frozen_shared_acceptance_run


def test_retrieve_bound_context(tmp_path, repo, monkeypatch):
    case = frozen_shared_acceptance_run(tmp_path, repo, retain_training_target=False, comparison_purpose="single_module_ablation")
    declaration, arms, locations, contexts = _materialize_shared_case(case)
    # Cover legacy reference manifests and the current candidate's bound context
    # through real pinned retrieval before acceptance and closure.
    from test_kaggle_family_retrieval import _module, _Api, _File, _ResponsePage, _Http
    with monkeypatch.context() as network:
        retriever = _module(network)
        for arm_id, context in contexts.items():
            output = case.paths.artifact_root / "retrieved" / arm_id
            manifest_path = output / "output_manifest.json"
            manifest = json.loads(manifest_path.read_bytes())
            if arm_id == declaration["prospective"]["same_run_replay"]["reference_arm_id"]:
                manifest["artifacts"].pop("trace_context")
            manifest_path.write_bytes(canonical_json(manifest).encode())
            companion = output / (manifest["artifacts"]["trace"]["path"] + ".context.json")
            payload = companion.read_bytes()
            companion.unlink()
            remote = "experiment/" + arm_id + "/" + companion.name
            url = "https://offline.invalid/" + remote
            api, http = _Api(context.account, [_ResponsePage([_File(remote, url)])]), _Http({url: payload})
            options = dict(context=context, remote_manifest_path="experiment/" + arm_id + "/output_manifest.json",
                local_manifest=manifest_path, manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                destination=output, http_session=http)
            transferred = retriever.retrieve_family_outputs(api, **options)
            assert transferred["downloaded_files"] == 1 and companion.read_bytes() == payload
            repeated = retriever.retrieve_family_outputs(api, **options)
            assert repeated["downloaded_files"] == 0 and repeated["network_accessed"] is False
            assert [request.file_path for request in api.client.kernels.exact_requests] == [remote]
            assert api.client.kernels.requests == []
