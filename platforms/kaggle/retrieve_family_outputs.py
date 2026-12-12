"""Selective retrieval for the family output protocol; no all-output fallback.

The run-level entry resolves the receipt and pins its exact-version output
manifests before downloading required files. Strict retrieval follows
the native owner's certificate-bound dependencies.
Numeric receipt versions use the existing exact-version transport. Legacy opaque
session references retain the manifest-pinned listing path. Every downloaded byte
is checked against the pinned manifest or its canonical legacy stage context;
signed URLs never appear in receipts.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path, PurePosixPath

from molgap.experiment_family_workflow import RunContext, ROLES, _check_context, _json
from molgap.experiment_family_artifacts import artifact_adapter
from molgap.experiment_launch import _safe_local
from molgap.experiment_terminal import _path
from molgap.kaggle_output_retrieval import (
    ExactMetadataRetrievalError,
    retrieve_execution_retention as _retrieve_execution_retention,
    retrieve_exact_metadata,
    retrieve_pinned_exact_files,
    retrieve_selected_kaggle_files,
)
from molgap.research_memory.trace import file_digest, json_bytes


def retrieve_native_dependencies(api, *, context, manifest, remote_manifest_path,
        destination, resume_checkpoint_sha256=None, http_session=None, on_plan=None):
    """Retain only native-owner dependencies; semantic acceptance stays local."""
    from tempfile import TemporaryDirectory
    from molgap.family_training_runner import inspect_retained_native_qualification
    from molgap.research_memory.paths import repo_local_path
    from molgap.screen_policy import canonical_fingerprint

    destination = Path(destination).absolute()
    prefix = PurePosixPath(remote_manifest_path).parent
    resumed = resume_checkpoint_sha256 is not None
    native = destination.parent / "_resume_preflight" / context.arm_id if resumed else destination
    remote_native = prefix.parent / "_resume_preflight" / context.arm_id if resumed else prefix
    actual_resume = native
    remote_resume = remote_native
    # Older retrievals retained the original native proof beside the output,
    # with actual-resume proof in its separate runtime directory.
    if resumed and (destination / "runtime_certificate.json").is_file():
        native = destination
    _safe_local(native)
    version = context.platform_version
    if not isinstance(version, str) or not version.isascii() or not version.isdecimal():
        raise ValueError("Strict dependency retrieval requires an exact numeric version")
    certificate_id = manifest.get("runtime", {}).get("runtime_certificate_id")
    from molgap.experiment_spec import _digest
    _digest(certificate_id, "runtime_certificate_id")

    transfers, plans = [], []
    def announce(plan):
        plans.append(plan)
        if on_plan is not None:
            on_plan(plan)
    def metadata(names, *, remote_root=remote_native, local_root=None):
        local_root = native if local_root is None else local_root
        retained, missing = {}, []
        for name in names:
            path = repo_local_path(local_root, name)
            _safe_local(path)
            if path.is_file():
                retained[name] = path.read_bytes()
            else:
                missing.append(name)
        if not missing:
            return retained
        announce({"phase": "native_metadata", "files": [
            {"remote_path": (remote_root / name).as_posix(), "size_bytes": None}
            for name in missing], "unknown_size_files": len(missing),
            "known_download_bytes": 0, "reused_bytes": sum(len(raw) for raw in retained.values())})
        with TemporaryDirectory(prefix=".native-metadata-", dir=destination.parent) as temporary:
            paths = [(remote_root / name).as_posix() for name in missing]
            retrieve_exact_metadata(api, account=context.account, kernel=context.run_reference,
                version=int(version), paths=paths, destination=Path(temporary), http_session=http_session)
            transfers.extend(paths)
            retained.update({name: repo_local_path(Path(temporary), remote).read_bytes()
                    for name, remote in zip(missing, paths)})
        return retained

    # The output manifest authenticates the certificate; the certificate binds
    # provenance. Keep unvalidated metadata outside the retained arm directory.
    from molgap.experiment_family_workflow import _json_bytes
    payloads = metadata(["runtime_certificate.json", "runtime_provenance.json"])
    certificate, provenance = (_json_bytes(payloads[name]) for name in
        ("runtime_certificate.json", "runtime_provenance.json"))
    if (canonical_fingerprint(certificate) != certificate_id
            or certificate.get("provenance_sha256") != canonical_fingerprint(provenance)):
        raise ValueError("Native metadata differs from the manifest-bound certificate")
    from molgap.experiment_launch import publish_immutable_bytes
    for name, payload in payloads.items():
        publish_immutable_bytes(native / name, payload)
    if resumed:
        output_provenance = metadata(["runtime_provenance.json"], remote_root=prefix,
            local_root=destination)["runtime_provenance.json"]
        if canonical_fingerprint(_json_bytes(output_provenance)) != certificate["provenance_sha256"]:
            raise ValueError("Continued output provenance differs from its native certificate")
        publish_immutable_bytes(destination / "runtime_provenance.json", output_provenance)
    if resumed and not (actual_resume / "actual_resume_certificate.json").is_file():
        payload = metadata(["actual_resume_certificate.json"], remote_root=remote_resume,
            local_root=actual_resume)["actual_resume_certificate.json"]
        publish_immutable_bytes(actual_resume / "actual_resume_certificate.json", payload)

    recipe = repo_local_path(destination, manifest["artifacts"]["contract"]["path"])
    for _ in range(4):
        inventory = inspect_retained_native_qualification(native, recipe_path=recipe,
            provenance=provenance, context=context, resume_checkpoint_sha256=resume_checkpoint_sha256,
            resume_directory=actual_resume, inventory_only=True)
        if inventory["status"] == "DEPENDENCIES_VERIFIED":
            return {"status": "DEPENDENCIES_VERIFIED", "native_root": str(native),
                "known_local_bytes": inventory["known_local_bytes"],
                "retrieval_plans": plans,
                "downloaded_files": transfers, "network_accessed": bool(transfers),
                "scientific_acceptance": "NOT_EVALUATED", "native_qualification": "NOT_EVALUATED"}
        missing = [item for item in inventory["dependencies"] if not item["present"] and item["sha256"] is not None]
        # Profile JSON can disclose a further pinned trace. Fetch its frontier
        # before tensor proofs, without enumerating unrelated worker files.
        selected = [item for item in missing if Path(item["path"]).suffix == ".json"] or missing
        if not selected:
            raise ValueError("Native dependency has no retained hash binding")
        groups, sizes = {}, {}
        for item in selected:
            path = Path(item["local_path"])
            local_root, remote_root = ((actual_resume, remote_resume)
                if resumed and path.is_relative_to(actual_resume) else (native, remote_native))
            relative = path.relative_to(local_root).as_posix()
            remote = (remote_root / relative).as_posix()
            groups.setdefault(local_root, {})[remote] = (relative, item["sha256"])
            sizes[remote] = item["size_bytes"]
        for local_root, files in groups.items():
            result = retrieve_pinned_exact_files(api, context=context, remote_manifest_path=remote_manifest_path,
                files=files, destination=local_root, http_session=http_session, sizes=sizes, on_plan=announce)
            transfers.extend(item["path"] for item in result["files"] if item["state"] != "ALREADY_RETAINED")
    raise ValueError("Native dependency inventory did not resolve within its bounded frontiers")


def retrieve_family_outputs(api, *, context: RunContext, remote_manifest_path: str,
                            local_manifest: Path, manifest_sha256: str,
                            destination: Path, http_session=None, on_plan=None, _plan=None) -> dict:
    """Use an already authenticated owning-account KaggleApi.

    This function is called by the platform adapter/skill, not experiment_cli.
    local_manifest is the independently retained small remote manifest. No
    kernel submission, retry, inference, or platform-version guess occurs here.
    """
    manifest, required = _family_files(context, remote_manifest_path, local_manifest,
                                       manifest_sha256)
    version = context.platform_version
    transport = (retrieve_pinned_exact_files if isinstance(version, str) and version.isascii()
                 and version.isdecimal() else retrieve_selected_kaggle_files)
    options = {"on_plan": on_plan, "sizes": {remote_manifest_path: local_manifest.stat().st_size}, "_plan": _plan}
    result = transport(
        api, context=context, remote_manifest_path=remote_manifest_path,
        files=required, destination=destination, http_session=http_session,
        **(options if transport is retrieve_pinned_exact_files else {}),
    )
    result.update({"producer_version": manifest["context"]["platform_version"],
                   "manifest_sha256": manifest_sha256})
    return result


def _family_files(context, remote_manifest_path, local_manifest, manifest_sha256):
    """Keep CLI preflight and the original retriever on the same manifest checks."""
    _safe_local(Path(local_manifest).absolute())
    if file_digest(local_manifest) != manifest_sha256:
        raise ValueError("Pinned remote manifest hash mismatch")
    manifest = _json(Path(local_manifest))
    if manifest.get("format") != "molgap-family-output-v1":
        raise ValueError("Unsupported output protocol; use the owning legacy retriever")
    _check_context(manifest["context"], context)
    profile = artifact_adapter(manifest["adapter"], (context.family_name, context.family_version))
    # The shared session already defines final-only outputs without prediction
    # payloads. Retrieval transports that profile, while the owning inspector
    # still validates the pinned recipe's role/selection requirements.
    roles = ROLES - {"predictions"} if (profile.protocol == "family-session" and
        "predictions" not in manifest["artifacts"]) else ROLES
    if profile.protocol == "family-session" and "trace_context" in manifest["artifacts"]:
        roles = roles | {"trace_context"}
        if manifest["artifacts"]["trace_context"]["path"] != manifest["artifacts"]["trace"]["path"] + ".context.json":
            raise ValueError("Trace companion is not bound to the declared trace")
    if profile.protocol == "family-session":
        from molgap.family_training_recipe import AUX_EMA_ROLES
        for model_role, pred_role in AUX_EMA_ROLES.values():
            if model_role in manifest["artifacts"] or pred_role in manifest["artifacts"]:
                roles = roles | ({model_role, pred_role} if "predictions" in manifest["artifacts"] else {model_role})
    if profile.protocol == "family-session" and "data_open" in manifest["artifacts"]:
        roles = roles | {"data_open"}
    if set(manifest["artifacts"]) != roles:
        raise ValueError("Incomplete retention manifest")
    prefix = PurePosixPath(remote_manifest_path).parent
    # A failed payload download must leave its pinned manifest for safe reentry.
    required = {remote_manifest_path: ("output_manifest.json", manifest_sha256)}
    for role, item in manifest["artifacts"].items():
        _path(item["path"])
        from molgap.experiment_spec import _digest
        _digest(item["sha256"], role)
        remote = (prefix / item["path"]).as_posix()
        if remote in required:
            raise ValueError("Aliased retention roles")
        required[remote] = (item["path"], item["sha256"])
    if profile.protocol == "family-session" and "trace_context" not in manifest["artifacts"]:
        # Older StageRecorder producers retained this immutable companion but
        # omitted its role. Pin its exact canonical bytes from the bound producer
        # context; transport must still retrieve and verify the real remote file.
        relative = manifest["artifacts"]["trace"]["path"] + ".context.json"
        remote = (prefix / relative).as_posix()
        if remote in required:
            raise ValueError("Aliased trace companion")
        pin = hashlib.sha256(json_bytes({"context": manifest["context"], "stage_id": "downstream"})).hexdigest()
        required[remote] = (relative, pin)
    return manifest, required


# What a paused (STOP_FOR_COST) arm retains; matches experiment_resume's required/sidecar files.
PAUSED_ARM_FILES = ("pause_receipt.json", "last_checkpoint.pt", "canonical_trace.json",
    "canonical_trace.json.context.json", "selected_model.pt", "development_predictions.pt",
    "runtime_certificate.json", "runtime_provenance.json", "training_contract.json",
    "data_open_provenance.json",
    "allocation_costs.json", "allocation_ledger.json", "invocation_cost_state.json", "preflight_costs.json")


def retrieve_paused_arm(api, *, context: RunContext, remote_root: str, destination: Path,
                        extra_files: tuple[str, ...] = (), http_session=None, on_plan=None) -> dict:
    """Fetch a paused arm's declared files at the receipt version; digests are observed at download.

    A paused run has no output_manifest.json, so nothing pre-pins these bytes. The
    pause receipt is read back and must carry this exact run context and the
    checkpoint digest of the bytes just received. Integrity holds from receipt only.
    """
    version = context.platform_version
    prefix = PurePosixPath(remote_root) / context.arm_id
    files = {(prefix / name).as_posix(): (name, None) for name in (*PAUSED_ARM_FILES, *extra_files)}
    result = retrieve_pinned_exact_files(api, context=context, remote_manifest_path=(prefix / "pause_receipt.json").as_posix(),
        files=files, destination=destination, http_session=http_session, on_plan=on_plan, observe=True)
    receipt = _json(destination / "pause_receipt.json")
    _check_context(receipt["context"], context)
    if (receipt.get("status") != "PAUSED"
            or receipt.get("checkpoint_sha256") != file_digest(destination / "last_checkpoint.pt")):
        raise ValueError("Pause receipt does not match the retrieved checkpoint")
    result.update(status="PAUSED_RETRIEVED", producer_version=version, digest_basis="observed_at_download",
                  files_observed={item["path"]: {k: item[k] for k in ("sha256", "bytes") if k in item}
                                  for item in result["files"]})
    return result


def retrieve_execution_retention(api, *, context, spec, remote_manifest_path: str,
                                 local_manifest: Path, manifest_sha256: str,
                                 destination: Path, http_session=None, _plan=None) -> dict:
    """Thin Kaggle adapter for the shared execution-retention retriever."""
    return _retrieve_execution_retention(
        api,
        context=context,
        spec=spec,
        remote_manifest_path=remote_manifest_path,
        local_manifest=local_manifest,
        manifest_sha256=manifest_sha256,
        destination=destination,
        http_session=http_session,
        _plan=_plan,
    )


class _FiniteParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's message may echo a credential-bearing argument.
        raise ValueError("Invalid retrieval arguments")


def _retrieve_all_arms(argv, *, status_only=False):
    """Resolve the original receipt and retrieve a complete registered run."""
    from contextlib import redirect_stderr, redirect_stdout
    import io
    import json
    from molgap.common.paths import MachinePaths
    from molgap.common.kaggle import kernel_source
    from molgap.experiment_launch import canonical_json, publish_immutable_bytes
    from molgap.experiment_package import _PackageVerification
    from molgap.experiment_run import _original_run, RunReconciliationRequired
    from molgap.experiment_run_acceptance import _continuation_options
    from molgap.kaggle_submission import connect_kaggle
    from molgap.common.paths import CredentialBindingError

    parser = _FiniteParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--all-arms", action="store_true", help="Fetch manifests, all arms and execution costs")
    parser.add_argument("--status", action="store_true", help="Observe latest scheduler state alongside receipt version; requires credentials, no --execute")
    for name in ("run-id", "attempt-id"):
        parser.add_argument("--" + name, required=True)
    for name in ("profile", "repo-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--credentials", type=Path)
    parser.add_argument("--continuation-receipt", type=Path)
    parser.add_argument("--resume-prepared", type=Path)
    parser.add_argument("--remote-root", default="experiment",
                        help="Registered bootstrap output prefix; override only for a known legacy layout")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--arm", action="append", default=[],
                        help="Retrieve only this arm (repeatable); a run that mixes paused and finished arms needs one call per kind. Skips the run-level execution retention")
    parser.add_argument("--paused", action="store_true",
                        help="Retrieve a STOP_FOR_COST run's paused files (unstrict only, no bulk fallback; checks checkpoint_sha256 with digest basis observed_at_download, retains data_open_provenance.json, not scientific acceptance)")
    parser.add_argument("--execute", action="store_true",
                        help="Download missing manifests, arm outputs and execution costs; default is local planning")
    stage = "arguments"
    try:
        args = parser.parse_args(argv)
        if args.credentials and not (args.execute or status_only):
            raise ValueError("Use credentials with --execute or --status")
        if args.paused and (args.strict or args.resume_prepared is not None):
            raise ValueError("A paused run has no strict evidence; retrieve it unstrict")
        _path(args.remote_root)
        if args.resume_prepared is not None and not (args.strict or status_only):
            raise ValueError("Resume retrieval needs strict mode")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            stage = "original_run"
            verification = _PackageVerification()
            paths = MachinePaths.from_file(args.profile).outside_checkout(args.repo_root)
            spec, options, prepared = _original_run(args.profile, args.repo_root,
                args.run_id, args.attempt_id, _verification=verification)
            if args.resume_prepared is not None and args.continuation_receipt is None:
                from molgap.kaggle_submission import bound_resume_submission
                args.continuation_receipt, _ = bound_resume_submission(
                    args.repo_root / args.resume_prepared, spec, options)
            options = _continuation_options(spec, options, args.continuation_receipt, args.repo_root, verification)
            contexts = {arm["arm_id"]: RunContext.from_launch(spec, options["receipt_path"], options["package_dir"],
                expected_package_identity=options["expected_package_identity"], arm_id=arm["arm_id"],
                _verification=verification) for arm in spec.to_dict()["arms"]}
            if args.arm:
                if not set(args.arm) <= set(contexts):
                    raise ValueError("Unknown arm")
                contexts = {arm: contexts[arm] for arm in args.arm}
            context = next(iter(contexts.values()))
            version = context.platform_version
            if (context.platform != "kaggle" or not isinstance(version, str)
                    or not version.isascii() or not version.isdecimal() or int(version) < 1):
                raise ValueError("A reconciled numeric Kaggle version is required")
            stage = "credentials"
            credentials = (args.credentials or paths.kaggle_credential(context.account)) if (args.execute or status_only) else None
            pinned = prepared.parent / "operations/remote_manifest" / ("version" + version)
            destination = paths.artifact_root / "retrieved" / args.run_id / args.attempt_id / ("version" + version)
            if args.paused:
                stage = "paused_retrieval"
                _safe_local(destination)
                from molgap.experiment_package import read_packaged_text
                from molgap.family_training_recipe import aux_ema_names
                workflow = json.loads((prepared.parent / "inputs/workflow_plan.json").read_text(encoding="utf-8"))
                arm_extras = {}
                for job in workflow.get("arms", []):
                    rec = json.loads(read_packaged_text(options["package_dir"], job["recipe"], _verification=verification))
                    arm_extras[job["arm_id"]] = tuple(f for d in rec.get("auxiliary_ema_decays", []) for f in aux_ema_names(d)[4:6])
                if not args.execute:
                    result = {"status": "READY_FOR_RETRIEVAL", "paused": True, "version": version,
                              "files": list(PAUSED_ARM_FILES), "arms": sorted(contexts),
                              **({"auxiliary_files": {k: list(v) for k, v in arm_extras.items() if v}} if any(arm_extras.values()) else {})}
                else:
                    api = connect_kaggle(credentials)
                    if api.get_config_value(api.CONFIG_NAME_USER) != context.account:
                        raise CredentialBindingError("Credential owner differs from receipt account " + context.account)
                    paused = {arm: retrieve_paused_arm(api, context=contexts[arm], remote_root=args.remote_root,
                        extra_files=arm_extras.get(arm, ()), destination=destination / arm) for arm in contexts}
                    result = {"status": "PAUSED_RETRIEVED", "version": version, "paused_root": str(destination), "scientific_acceptance": False,
                              "arms": {arm: {"digest_basis": item["digest_basis"], "files": item["files_observed"]}
                                       for arm, item in paused.items()}}
            else:
                names = {arm: args.remote_root + "/" + arm + "/output_manifest.json" for arm in contexts}
                if not args.arm:
                    names["_execution"] = args.remote_root + "/execution_retention.json"
                missing = [name for name in names.values() if not (pinned / name).is_file()]
                stage = "scheduler"
                if status_only or (args.execute and missing):
                    api = connect_kaggle(credentials)
                    if api.get_config_value(api.CONFIG_NAME_USER) != context.account:
                        raise CredentialBindingError("Credential owner differs from receipt account " + context.account)
                    source = kernel_source(api, context.run_reference)
                    latest_version = source.metadata.current_version_number if source is not None else None
                    # Kaggle status has no version parameter. Only output downloads
                    # bind an exact version; a newer active run must not block them.
                    observed = api.kernels_status(context.run_reference)
                    scheduler = str(observed.status).lower().split(".")[-1]
                    if status_only or (latest_version == int(version)
                            and scheduler not in {"complete", "error", "failed", "cancelled", "canceled", "cancel_acknowledged"}):
                        result = {"status": "OBSERVED" if status_only else "WAIT_REMOTE_TERMINAL",
                            "kernel": context.run_reference, "version": version, "scheduler": scheduler,
                            "scheduler_scope": "latest", "observed_latest_version": latest_version,
                            "submitted": False, "downloaded_files": 0}
                    else:
                        result = None
                        stage = "remote_manifests"
                        retrieve_exact_metadata(api, account=context.account, kernel=context.run_reference,
                            version=int(version), paths=missing, destination=pinned)
                else:
                    result = None
        if result is not None:
            print(canonical_json(result))
            return 0
        if not args.paused and missing and not args.execute:
            # Hashes of the remote manifests are unknown until fetched; the journal binds only
            # kernel and version. The human runs this command, which pins and then retrieves.
            command = ["--all-arms", "--profile", str(args.profile),
                "--repo-root", str(args.repo_root), "--run-id", args.run_id, "--attempt-id", args.attempt_id,
                "--remote-root", args.remote_root, "--execute"]
            for arm in args.arm or []:  # keep the selected arms: the printed command must not fetch the others
                command += ["--arm", arm]
            if args.resume_prepared is not None:
                command += ["--resume-prepared", str(args.resume_prepared)]
            elif args.continuation_receipt is not None:
                command += ["--continuation-receipt", str(args.continuation_receipt)]
            if args.strict:
                command.insert(1, "--strict")
            print(canonical_json({"status": "READY_FOR_RETRIEVAL", "version": version,
                "kernel": context.run_reference, "missing_manifests": missing,
                "pin_directory": str(pinned), "execution_root": str(destination / "_execution"),
                "pin_command": "python platforms/local/run.py --profile " + str(args.profile)
                    + " --script platforms/kaggle/retrieve_family_outputs.py -- " + " ".join(command),
                "next_action": "Human runs pin_command (credentials resolve from the profile's kaggle_credentials for the receipt account, or add --credentials FILE): it fetches these exact-version "
                    "manifests (including execution_retention.json) into pin_directory, then retrieves every arm"}))
            return 0
        common = ["--run-id", args.run_id, "--attempt-id", args.attempt_id, "--profile", str(args.profile),
                  "--repo-root", str(args.repo_root)]
        if credentials:
            common += ["--credentials", str(credentials)]
        if args.execute:
            common += ["--execute"]
        if args.continuation_receipt:
            common += ["--continuation-receipt", str(args.continuation_receipt)]
        results, code = {}, 0
        stage = "retained_outputs"
        for arm, remote in names.items():
            local = pinned / remote
            extra = ["--arm", context.arm_id if arm == "_execution" else arm,
                "--local-manifest", str(local), "--remote-manifest-path", remote,
                "--manifest-sha256", file_digest(local), "--destination", str(destination / arm)]
            if arm == "_execution":
                extra += ["--execution-retention"]
            else:
                if args.strict:
                    extra += ["--strict"]
                if args.resume_prepared:
                    extra += ["--resume-prepared", str(args.resume_prepared)]
                # The metadata step already fetched these exact bytes. Retain them
                # at the final destination so the transport does not download twice.
                _family_files(contexts[arm], remote, local, file_digest(local))
                if args.execute:
                    publish_immutable_bytes(destination / arm / "output_manifest.json", local.read_bytes())
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                status = main([*common, *extra], _verification=verification)
            results[arm] = json.loads(buffer.getvalue())
            code = max(code, status)
    except Exception as error:
        print(canonical_json({"status": "RECONCILIATION_REQUIRED" if isinstance(error, RunReconciliationRequired) else "BLOCKED",
                              "stage": stage, "error": type(error).__name__,
                              **({"detail": str(error)} if isinstance(error, (ExactMetadataRetrievalError, CredentialBindingError)) else {})}))
        return 2
    print(canonical_json({"status": "BLOCKED" if code else (
        "RETRIEVED" if args.execute else "READY_FOR_RETRIEVAL"),
        "arms": {arm: value for arm, value in results.items() if arm != "_execution"},
        **({"execution_retention": results["_execution"], "execution_root": str(destination / "_execution")}
           if "_execution" in results else {})}))
    return code


def _resolve_kernel_credentials(owner: str, explicit: Path | None, profile: Path | None, key_dir: Path | None) -> Path:
    from molgap.kaggle_unified import resolve_owner_credentials
    return resolve_owner_credentials(owner, explicit, profile_path=profile, key_dir=key_dir)


def _fetch_one_kernel(kernel: str, credentials: Path, destination: Path | None, summarize: bool = False) -> dict:
    import json
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from molgap.common.kaggle import kernel_source
    from molgap.kaggle_output_retrieval import _list_selected_urls
    from molgap.kaggle_submission import connect_kaggle
    from molgap.research_memory.trace import atomic_write
    owner = kernel.partition("/")[0]
    api = connect_kaggle(credentials)
    meta = kernel_source(api, kernel).metadata
    status = api.kernels_status(kernel)
    result = {"kernel": kernel, "scheduler_status": str(status.status).split(".")[-1],
              "failure_message": status.failure_message, "latest_version": meta.current_version_number,
              "scope": "latest", "scientific_acceptance": False,
              "observed_at": datetime.now(timezone.utc).isoformat()}
    if destination is not None:
        version = meta.current_version_number
        if result["scheduler_status"] in {"QUEUED", "RUNNING"}:
            raise ValueError("kernel is " + result["scheduler_status"] + ", not finished")
        if destination.exists() and next(destination.iterdir(), None) is not None:
            raise ValueError("destination is not empty: " + str(destination))
        context = SimpleNamespace(account=owner, run_reference=kernel, platform_version=version)
        names = _list_selected_urls(api, context, None)
        if names.keys() & {"_kernel_retrieval.json", "_kernel_log.json"}:
            raise ValueError("remote output already has reserved file name(s): " + ", ".join(sorted(names.keys() & {"_kernel_retrieval.json", "_kernel_log.json"})))
        from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
        request = ApiListKernelSessionOutputRequest()
        request.user_name, request.kernel_slug, request.page_size = owner, kernel.split("/")[1], 1
        with api.build_kaggle_client() as client:  # the scheduler log, the only output of a failed run
            log = client.kernels.kernels_api_client.list_kernel_session_output(request).log or ""
        destination.mkdir(parents=True, exist_ok=True)
        atomic_write(destination / "_kernel_log.json", log.encode())
        files = [{"path": "_kernel_log.json"}] + (retrieve_pinned_exact_files(api, context=context,
            remote_manifest_path="log", files={name: (name, None) for name in names},
            destination=destination, observe=True)["files"] if names else [])
        total_bytes = 0
        for item in files:
            local_file = destination / item["path"]
            item["sha256"] = file_digest(local_file)
            item["bytes"] = local_file.stat().st_size
            total_bytes += item["bytes"]
        result.update(version=version, files=files, total_bytes=total_bytes, destination=str(destination))
        atomic_write(destination / "_kernel_retrieval.json", json.dumps(result, indent=1, sort_keys=True).encode())
        if summarize:
            from molgap.kaggle_unified import summarize_retrieved_tree
            result["summary"] = summarize_retrieved_tree(destination, write=True)
    return result


def _retrieve_kernel(argv):
    """Kernel-only mode: status or parallel download of one or more kernels with sha256 manifests."""
    from concurrent.futures import ThreadPoolExecutor
    import json
    parser = _FiniteParser(allow_abbrev=False)
    parser.add_argument("--kernel", action="append", required=True, help="owner/slug (repeatable)")
    parser.add_argument("--credentials", type=Path, help="Explicit kaggle.json (auto-resolved by owner when omitted)")
    parser.add_argument("--profile", type=Path, default=Path("D:/molgap-machine-profile.json"))
    parser.add_argument("--key-dir", type=Path)
    parser.add_argument("--destination", type=Path, help="New/empty dir (single --kernel only)")
    parser.add_argument("--destination-root", type=Path, help="Parent dir for parallel multi-kernel download (<root>/<slug>)")
    parser.add_argument("--workers", type=int, default=3, help="Max parallel kernel downloads (default 3)")
    parser.add_argument("--summarize", action="store_true", help="Write a compact _summary.json into each download")
    try:
        args = parser.parse_args(argv)
        kernels = list(args.kernel)
        if args.destination is not None and args.destination_root is not None:
            raise ValueError("Pass at most one of --destination or --destination-root")
        if len(kernels) > 1 and args.destination is not None:
            raise ValueError("Use --destination-root when passing multiple --kernel arguments")
        if len(kernels) == 1 and args.destination_root is None:
            owner = kernels[0].partition("/")[0]
            cred = _resolve_kernel_credentials(owner, args.credentials, args.profile, args.key_dir)
            result = _fetch_one_kernel(kernels[0], cred, args.destination, args.summarize)
            print(json.dumps(result, sort_keys=True))
            return 0
        if args.credentials is not None and len({k.partition("/")[0] for k in kernels}) > 1:
            raise ValueError("Omit --credentials for multi-account batch retrieval so each owner resolves its own key")
        seen_slugs: set[str] = set()
        jobs = []
        for kernel in kernels:
            owner, sep, slug = kernel.partition("/")
            if not sep or not owner or not slug:
                raise ValueError("Invalid kernel ref (expected owner/slug): " + kernel)
            if args.destination_root is not None and slug in seen_slugs:
                raise ValueError("Duplicate kernel slug under --destination-root: " + slug)
            seen_slugs.add(slug)
            cred = _resolve_kernel_credentials(owner, args.credentials, args.profile, args.key_dir)
            dest = (args.destination_root / slug) if args.destination_root is not None else None
            jobs.append((kernel, cred, dest))
        def run_one(job):
            kernel, cred, dest = job
            try:
                return _fetch_one_kernel(kernel, cred, dest, args.summarize), True
            except Exception as error:
                return {"kernel": kernel, "status": "BLOCKED", "error": type(error).__name__,
                        **({"reason": str(error)} if isinstance(error, ValueError) else {})}, False
        with ThreadPoolExecutor(max_workers=max(1, min(args.workers, len(jobs)))) as pool:
            outcomes = list(pool.map(run_one, jobs))
        results = [item for item, _ in outcomes]
        ok = all(flag for _, flag in outcomes)
        payload = {"status": "RETRIEVED" if ok else "PARTIAL_OR_BLOCKED", "kernels": results,
                   "total_bytes": sum(r.get("total_bytes", 0) for r in results)}
        if args.destination_root is not None:
            from molgap.research_memory.trace import atomic_write
            args.destination_root.mkdir(parents=True, exist_ok=True)
            atomic_write(args.destination_root / "_batch_retrieval.json",
                         json.dumps(payload, indent=1, sort_keys=True).encode())
        print(json.dumps(payload, sort_keys=True))
        return 0 if ok else 2
    except Exception as error:
        print(json.dumps({"status": "BLOCKED", "error": type(error).__name__, **({"reason": str(error)} if isinstance(error, ValueError) else {})}))
        return 2


def main(argv=None, *, _verification=None):
    """Validate an original run locally, or explicitly retrieve its pinned files."""
    from contextlib import redirect_stderr, redirect_stdout
    import io
    import sys
    requested = list(sys.argv[1:] if argv is None else argv)
    if "--kernel" in requested:
        return _retrieve_kernel(requested)
    if ("--all-arms" in requested or "--status" in requested
            or (any(flag in requested for flag in ("-h", "--help")) and "--arm" not in requested)):
        return _retrieve_all_arms([item for item in requested if item not in {"--all-arms", "--status"}],
                                  status_only="--status" in requested)
    from molgap.common.paths import MachinePaths
    from molgap.experiment_launch import canonical_json
    from molgap.experiment_run import _original_run, RunReconciliationRequired
    from molgap.experiment_package import _PackageVerification
    from molgap.kaggle_output_retrieval import _selected_files, plan_pinned_files
    progress_stream = sys.stderr
    def announce(plan):
        print(canonical_json({"retrieval_plan": plan}), file=progress_stream, flush=True)

    parser = _FiniteParser(description=main.__doc__, allow_abbrev=False,
        epilog="Normal run: --all-arms --profile FILE --repo-root DIR --run-id ID --attempt-id v1 --strict --credentials FILE --execute. "
               "Use --all-arms --help for run-level options. Per-arm arguments below are for explicit historical pins.")
    parser.add_argument("--all-arms", action="store_true", help="Fetch exact-version manifests, all arms and execution costs")
    parser.add_argument("--status", action="store_true", help="Observe latest scheduler state alongside receipt version; no downloads or submission")
    for name in ("run-id", "attempt-id", "arm", "manifest-sha256", "remote-manifest-path"):
        parser.add_argument("--" + name, required=True)
    for name in ("profile", "local-manifest", "destination"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--credentials", type=Path)
    parser.add_argument("--continuation-receipt", type=Path)
    parser.add_argument("--resume-prepared", type=Path)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--execution-retention", action="store_true",
        help="Retrieve the execution bundle from an independently pinned execution_retention.json; --arm selects its frozen run context")
    parser.add_argument("--execute", action="store_true")
    stage = "arguments"
    try:
        args = parser.parse_args(argv)
        if args.execution_retention and (args.strict or args.resume_prepared is not None):
            raise ValueError("Execution retention does not use native dependency retrieval")
        if bool(args.credentials) != args.execute:
            raise ValueError("Explicit credentials are required only with --execute")
        if (args.resume_prepared is not None and (not args.strict or args.continuation_receipt is None)
                or args.strict and args.continuation_receipt is not None and args.resume_prepared is None):
            raise ValueError("Strict continuation retrieval requires its original resume preparation")
        # SDK diagnostics may contain credentials or signed URLs. Only the
        # adapter's finite JSON receipt is allowed on either output stream.
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            stage = "original_run"
            verification = _verification if _verification is not None else _PackageVerification()
            paths = MachinePaths.from_file(args.profile).outside_checkout(args.repo_root)
            spec, options, prepared = _original_run(
                args.profile, args.repo_root, args.run_id, args.attempt_id, _verification=verification)
            from molgap.experiment_run_acceptance import _continuation_options
            options = _continuation_options(spec, options, args.continuation_receipt,
                args.repo_root, verification)
            context = RunContext.from_launch(spec, options["receipt_path"], options["package_dir"],
                expected_package_identity=options["expected_package_identity"], arm_id=args.arm,
                _verification=verification)
            if context.platform != "kaggle":
                raise ValueError("Expected an original Kaggle run")
            stage = "manifest"
            _path(args.remote_manifest_path)
            if args.execution_retention:
                from molgap.experiment_retention import (
                    RETENTION_FILENAME, _load_json, _manifest_bytes,
                    validate_execution_retention_manifest,
                )
                if PurePosixPath(args.remote_manifest_path).name != RETENTION_FILENAME:
                    raise ValueError("Expected the execution retention manifest path")
                _safe_local(args.local_manifest.absolute())
                if file_digest(args.local_manifest) != args.manifest_sha256:
                    raise ValueError("Pinned remote manifest hash mismatch")
                manifest = _load_json(args.local_manifest, "execution retention manifest")
                if _manifest_bytes(manifest) != args.local_manifest.read_bytes():
                    raise ValueError("Execution retention manifest must use canonical JSON bytes")
                if spec.identity != context.spec_identity:
                    raise ValueError("Execution retention Spec identity mismatch")
                validate_execution_retention_manifest(manifest, spec,
                    package_identity=context.package_identity, source_commit=context.source_commit,
                    source_archive_sha256=context.source_archive_sha256)
                if (not isinstance(context.platform_version, str)
                        or not context.platform_version.isascii()
                        or not context.platform_version.isdecimal()
                        or int(context.platform_version) < 1):
                    raise ValueError("Execution retention requires an exact numeric version")
                prefix = PurePosixPath(args.remote_manifest_path).parent
                references = [manifest["allocation_ledger"]["root"],
                    *manifest["allocation_ledger"]["arms"].values()]
                if manifest["execution_report"] is not None:
                    references.append(manifest["execution_report"])
                files = {args.remote_manifest_path: (RETENTION_FILENAME, args.manifest_sha256),
                    **{(prefix / item["path"]).as_posix(): (item["path"], item["sha256"])
                        for item in references}}
                manifest_name = RETENTION_FILENAME
                producer_version = context.platform_version
            else:
                manifest, files = _family_files(context, args.remote_manifest_path,
                                               args.local_manifest, args.manifest_sha256)
                manifest_name = "output_manifest.json"
                producer_version = manifest["context"]["platform_version"]
            files = _selected_files(files)
            # _family_files checks known producer versions against the receipt.
            # A normal pre-launch producer has no version; retain that null and
            # bind retrieval through the reconciled receipt and pinned bytes.
            if context.platform_version is None:
                raise ValueError("An exact reconciled receipt version is required")
            resume_checkpoint = None
            if args.strict:
                from molgap.experiment_spec import _digest
                _digest(manifest.get("runtime", {}).get("runtime_certificate_id"), "runtime_certificate_id")
                if not context.platform_version.isascii() or not context.platform_version.isdecimal():
                    raise ValueError("Strict dependency retrieval requires an exact numeric version")
                if args.resume_prepared is not None:
                    from molgap.experiment_workflow_resume import resolve_terminal_resume
                    bindings = resolve_terminal_resume({"spec": spec, "options": options, "prepared": prepared,
                        "outputs": {arm["arm_id"]: {"output_dir": str(args.destination.parent / arm["arm_id"])}
                            for arm in spec.to_dict()["arms"]}}, args.resume_prepared, None)
                    resume_checkpoint = _json(bindings[args.arm]["resume_bundle"])["artifacts"]["checkpoint"]["sha256"]
                    _digest(resume_checkpoint, "resume checkpoint.sha256")
            stage = "destination"
            destination = args.destination.absolute()
            _safe_local(destination)
            artifact_root = paths.artifact_root
            run = prepared.parent
            if (destination == artifact_root or not destination.is_relative_to(artifact_root)
                    or destination.is_relative_to(run) or run.is_relative_to(destination)):
                raise ValueError("Destination must be under artifact_root, outside the frozen run")
            if destination.exists():
                if not destination.is_dir():
                    raise ValueError("Destination must be a directory")
                retained_manifest = destination / manifest_name
                _safe_local(retained_manifest)
                if next(destination.iterdir(), None) is not None and (
                        not retained_manifest.is_file()
                        or file_digest(retained_manifest) != args.manifest_sha256):
                    raise ValueError("Existing retrieval must retain the original pinned manifest")
            # Conflicts with already retained bytes must fail before authentication
            # even when executing; the transport announces the plan itself then.
            plan = plan_pinned_files(files, destination,
                sizes={args.remote_manifest_path: args.local_manifest.stat().st_size})
            result = {"status": "READY_FOR_RETRIEVAL", "executed": False,
                      "network_accessed": False, "scientific_acceptance": False,
                      "producer_version": producer_version,
                      "manifest_sha256": args.manifest_sha256,
                      "retrieval_plan": None if args.execute else plan}
            if args.strict:
                result["native_dependencies"] = "resolved from pinned certificate before proof transfer"
            if args.execute:
                stage = "platform_retrieval"
                from molgap.kaggle_submission import connect_kaggle
                api = connect_kaggle(args.credentials)
                retriever = retrieve_execution_retention if args.execution_retention else retrieve_family_outputs
                result = retriever(api, context=context,
                    remote_manifest_path=args.remote_manifest_path, local_manifest=args.local_manifest,
                    manifest_sha256=args.manifest_sha256, destination=destination,
                    _plan=plan,
                    **({"spec": spec} if args.execution_retention else {"on_plan": announce}))
                if args.strict:
                    stage = "native_dependencies"
                    result["native_dependencies"] = retrieve_native_dependencies(api, context=context,
                        manifest=manifest, remote_manifest_path=args.remote_manifest_path,
                        destination=destination, resume_checkpoint_sha256=resume_checkpoint, on_plan=announce)
                    result["network_accessed"] = (result.get("network_accessed", False)
                        or result["native_dependencies"]["network_accessed"])
                if not args.execution_retention:
                    stage = "retrieval_mapping"
                    from molgap.experiment_run_acceptance import record_run_retrieval
                    mapping = record_run_retrieval(args.profile, args.repo_root, args.run_id, args.attempt_id,
                        context=context, destination=destination, manifest_sha256=args.manifest_sha256,
                        continuation_receipt=args.continuation_receipt,
                        _verification=verification, _retained_files=result["files"])
                    result["retrieval_mapping"] = str(mapping)
                result.update(status="RETRIEVED", executed=True, scientific_acceptance=False)
            encoded = canonical_json(result)
    except Exception as error:
        # Only the transport's explicitly sanitized error may expose its text.
        status = "RECONCILIATION_REQUIRED" if isinstance(error, RunReconciliationRequired) else "BLOCKED"
        print(canonical_json({"status": status, "stage": stage,
                              "error": "Retrieval checks or operation failed",
                              **({"detail": str(error)} if isinstance(error, ExactMetadataRetrievalError) else {})}))
        return 2
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
