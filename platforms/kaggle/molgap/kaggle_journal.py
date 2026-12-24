"""Durable submission bindings shared with the optional historical submitter."""
import os
from pathlib import Path
from .experiment_family_workflow import _json
from .common.io import _safe_local, publish_immutable_bytes
from .experiment_launch import canonical_json
from .training_reproducibility import sha256_file


def _bind_operation_directory(prepared, output, binding, *, publish=False):
    """One immutable prepared release owns one recovery journal location."""
    pointer = prepared.with_name(prepared.name + ".submission_owner.json")
    _safe_local(pointer)
    payload = canonical_json({"prepared": os.path.normcase(str(prepared.resolve())),
                              "operations": os.path.normcase(str(output.resolve())),
                              "binding": binding}).encode("utf-8")
    # An output-local lock alone permits concurrent callers to choose two fresh
    # journals, both observe platform absence, and both dispatch a mutation.
    if pointer.exists() and pointer.read_bytes() != payload:
        raise ValueError("Prepared release owns another submission journal; reconcile its operation directory")
    if publish:
        publish_immutable_bytes(pointer, payload)


def prepared_submission_owner(prepared):
    """Read the operation location selected by the first submission."""
    prepared = Path(prepared).absolute()
    pointer = prepared.with_name(prepared.name + ".submission_owner.json")
    _safe_local(pointer)
    if not pointer.exists():
        return None, None
    owner = _json(pointer)
    operations, binding = Path(owner["operations"]), owner["binding"]
    _safe_local(operations)
    _bind_operation_directory(prepared, operations, binding)
    return operations, binding


def bound_resume_submission(prepared, spec, options):
    """Return the exact successor receipt and retained authority of a prepared resume."""
    prepared = Path(prepared).absolute()
    operations, binding = prepared_submission_owner(prepared)
    if binding is None or "continuation" not in binding:
        raise ValueError("Resume preparation has no bound submission journal")
    continuation = binding["continuation"]
    authority = Path(continuation["authority_path"])
    _safe_local(authority)
    if (sha256_file(options["receipt_path"]) != continuation["original_receipt_sha256"]
            or sha256_file(authority) != continuation["authority_sha256"]):
        raise ValueError("Original receipt or recovery authority changed")
    identity = options["expected_package_identity"]
    if binding["package_identity"] != identity or _bound_submission_status(
            operations, spec, options["package_dir"], identity, binding,
            _verification=options.get("_verification")) is None:
        raise ValueError("Resume submission requires the original package and a BOUND successor journal")
    return operations / "launch_receipt.json", authority


# Journal phase machine; the key order is the timing order. A move not listed here, and not to an
# uncertain phase (always recordable), raises before the journal is written.
PHASE_NEXT = {"NEW": ("SOURCE_SUBMITTING",), "SOURCE_SUBMITTING": ("SOURCE_PUBLISHED",),
    "SOURCE_PUBLISHED": ("SOURCE_PENDING", "KERNEL_SUBMITTING"), "SOURCE_PENDING": ("SOURCE_PUBLISHED", "KERNEL_SUBMITTING"),
    "SOURCE_UNKNOWN": ("SOURCE_PENDING", "SOURCE_PUBLISHED", "KERNEL_SUBMITTING"),
    "KERNEL_SUBMITTING": ("SOURCE_PENDING", "SOURCE_PUBLISHED", "KERNEL_ACCEPTED"),
    "SUBMIT_UNKNOWN": ("SOURCE_PENDING", "KERNEL_ACCEPTED"), "KERNEL_ACCEPTED": ("BOUND",), "BOUND": ()}


def _bound_submission_status(output, spec, package, package_identity, binding, *, _verification=None):
    """Return a locally verified bound receipt without consulting or mutating Kaggle."""
    journal = output / "submission_state.json"
    _safe_local(journal)
    if not journal.is_file():
        return None
    state = _json(journal)
    if state.get("phase") != "BOUND":
        return None
    if state.get("binding") != binding:
        raise ValueError("BOUND submission journal identity differs from prepared inputs")
    response = state.get("kernel_response")
    if (type(response) is not dict or response.get("status") != "submitted"
            or response.get("reconciliation_required") is not False
            or response.get("kernel") != binding["kernel"]
            or type(response.get("kernel_id")) is not int or response["kernel_id"] <= 0
            or type(response.get("version_number")) is not int or response["version_number"] <= 0
            or response["version_number"] != binding.get("continuation", {}).get("kernel_version", 1)):
        raise ValueError("BOUND submission journal has no valid kernel response identity")

    from .experiment_launch import read_launch_receipt
    receipt = read_launch_receipt(output / "launch_receipt.json", spec, package,
                                  expected_package_identity=package_identity, _verification=_verification)
    fact = lambda value: {"value": value, "missing_reason": None}
    arms = [arm["arm_id"] for arm in spec.to_dict()["arms"]]
    expected_runs = fact([{"arm_ids": arms, "canonical_reference": response["kernel"],
        "platform_version": fact(str(response["version_number"])),
        "run_identity": f"kernel{response['kernel_id']}/version{response['version_number']}"}])
    if (receipt["submission_state"] != "ACCEPTED"
            or receipt["canonical_platform_reference"] != fact(response["kernel"])
            or receipt["platform_version"] != fact(str(response["version_number"]))
            or receipt["physical_runs"] != expected_runs):
        raise ValueError("BOUND launch receipt differs from the journaled kernel identity")
    retirement = state.get("source_copy_retirement", {"status": "NOT_REQUESTED"})
    return {"status": "SUBMISSION_BOUND", "binding": binding,
            "kernel": response["kernel"], "kernel_id": response["kernel_id"],
            "version": response["version_number"], "submitted": True,
            "native_qualification": "NOT_EVALUATED",
            "source_copy_retirement": {"status": retirement.get("status", "PENDING")}}
