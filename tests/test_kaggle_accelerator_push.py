from __future__ import annotations

import json
from pathlib import Path

import pytest

from molgap import kaggle_accelerator_push


class _Response:
    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {"error": None, "invalidDatasetSources": []}


@pytest.mark.parametrize("response_payload", [
    {"error": None, "invalidDatasetSources": []},
    {"error": None, "ref": "owner/actual-title-slug", "versionNumber": 2,
     "url": "https://www.kaggle.com/code/owner/actual-title-slug", "invalidDatasetSources": []},
])
def test_push_kernel_sends_machine_shape_without_exposing_key(
    tmp_path: Path, monkeypatch, response_payload
) -> None:
    package = tmp_path / "package"
    package.mkdir()
    (package / "script.py").write_text("print('ok')\n", encoding="utf-8")
    (package / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": "owner/kernel",
                "title": "Kernel title",
                "code_file": "script.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": "true",
                "enable_internet": "false",
                "dataset_sources": ["owner/data"],
            }
        ),
        encoding="utf-8",
    )
    credentials = tmp_path / "kaggle.json"
    credentials.write_text(
        json.dumps({"username": "owner", "key": "secret-value"}),
        encoding="utf-8",
    )
    captured = {}
    events = []

    def fake_post(url, *, auth, json, timeout, headers=None):
        events.append("post")
        captured.update({"url": url, "auth": auth, "json": json, "timeout": timeout})
        return _Response()

    def before_post():
        events.append("before_post")

    monkeypatch.setattr(kaggle_accelerator_push.requests, "post", fake_post)
    monkeypatch.setattr(_Response, "json", lambda self: response_payload)
    result = kaggle_accelerator_push.push_kernel_with_accelerator(
        package_dir=package,
        credential_path=credentials,
        accelerator="NvidiaTeslaT4",
        _before_post=before_post,
    )

    assert result["status"] == "submitted"
    assert captured["json"]["machineShape"] == "NvidiaTeslaT4"
    assert captured["json"]["enableTpu"] is False
    assert captured["json"]["enableGpu"] is True
    assert "secret-value" not in json.dumps(result)
    assert result["kernel"] == response_payload.get("ref")
    assert result["requested_kernel"] == "owner/kernel"
    assert result["reconciliation_required"] is ("ref" not in response_payload)
    assert events == ["before_post", "post"]

    if "ref" not in response_payload:
        def timeout(*args, **kwargs):
            events.append("post")
            raise kaggle_accelerator_push.requests.Timeout("response lost")
        monkeypatch.setattr(kaggle_accelerator_push.requests, "post", timeout)
        unknown = kaggle_accelerator_push.push_kernel_with_accelerator(package_dir=package,
            credential_path=credentials, accelerator="NvidiaTeslaT4", _before_post=before_post)
        assert unknown["status"] == "submission_unknown"
        assert unknown["kernel"] is None and unknown["reconciliation_required"]
        assert "secret-value" not in json.dumps(unknown)
        assert events[-2:] == ["before_post", "post"]

        events.clear()
        with pytest.raises(FileNotFoundError):
            kaggle_accelerator_push.push_kernel_with_accelerator(
                package_dir=package,
                credential_path=tmp_path / "missing-kaggle.json",
                accelerator="NvidiaTeslaT4",
                _before_post=before_post,
            )
        assert events == []


def test_observed_identity_uses_actual_slug_and_keeps_version():
    result = kaggle_accelerator_push._observed_identity({
        "ref": "owner/title-generated-slug",
        "url": "https://www.kaggle.com/code/owner/title-generated-slug?scriptVersionId=123",
        "versionNumber": 2, "kernelId": 77,
    }, "owner")
    assert result["kernel"] == "owner/title-generated-slug"
    assert result["script_version_id"] == "123"
    assert result["version_number"] == 2
    assert result["kernel_id"] == 77


def test_conflicting_response_identity_is_not_guessed():
    result = kaggle_accelerator_push._observed_identity({
        "ref": "owner/requested-slug", "url": "https://www.kaggle.com/code/owner/other-slug",
    }, "owner")
    assert result["kernel"] is None
    assert result["identity_conflicts"] == ["response_ref_url_conflict"]


def test_push_kernel_rejects_unverified_tpu_batch_path(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="executed both script and notebook"):
        kaggle_accelerator_push.push_kernel_with_accelerator(
            package_dir=tmp_path,
            credential_path=tmp_path / "kaggle.json",
            accelerator="TpuV5E8",
        )


# --- Unified model-agnostic Dual-T4 engine (molgap.kaggle_unified)
import runpy
from types import SimpleNamespace

from molgap import kaggle_unified as ku


def _arm(arm_id, **extra):
    return {"arm_id": arm_id, "entry": "exp/train.py", "args": ["--out", "{arm_out}", "--data", "{dataset:ckpt}"], **extra}


def _stage(tmp_path, name, *arms, **options):
    manifest = {"owner": "owner", "slug": "unified-probe", "datasets": {"ckpt": {"ref": "unified-ckpts"}}, "arms": list(arms)}
    return ku.stage_dual_t4_bundle(manifest, tmp_path / name, repo_root=tmp_path / "repo", allow_dirty=True, **options)


def test_unified_stage_pairs_arms_and_bootstrap_fails_closed_on_missing_resume(tmp_path: Path) -> None:
    (tmp_path / "repo" / "exp").mkdir(parents=True)
    (tmp_path / "repo" / "exp" / "train.py").write_text("import sys\nprint(sys.argv)\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exactly 2 arms"):
        _stage(tmp_path, "solo-blocked", _arm("solo"))
    assert _stage(tmp_path, "solo", _arm("solo"), allow_idle_gpu=True)["idle_gpu"] is True
    with pytest.raises(ValueError, match="combines kernel and dataset"):
        _stage(tmp_path, "both", _arm("a", resume={"kernel": "owner/prev-kernel", "dataset": "owner/prev-data"}), _arm("b"))
    pair = (_arm("arm0", resume={"dataset": "other/arm0-resume"}), _arm("arm1"))
    first, second = _stage(tmp_path, "pair-1", *pair), _stage(tmp_path, "pair-2", *pair)
    assert first["archive_digest"] == second["archive_digest"] and first["kernel_py_digest"] == second["kernel_py_digest"]
    metadata = json.loads((tmp_path / "pair-1" / "kernel" / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert metadata["dataset_sources"] == ["other/arm0-resume", "owner/unified-ckpts"] and metadata["is_private"] is True
    restore = runpy.run_path(str(tmp_path / "pair-1" / "kernel" / "kernel.py"), run_name="probe")["restore_resume_files"]
    previous = tmp_path / "input" / "datasets" / "other" / "arm0-resume" / "arm0"
    previous.mkdir(parents=True)
    for name in ("last_checkpoint.pt", "train_log.jsonl"):
        (previous / name).write_text(name, encoding="utf-8")
    restored = restore(first["arms"], tmp_path / "input", tmp_path / "working")
    assert restored == {"arm0": ["last_checkpoint.pt", "train_log.jsonl"]}
    assert not (tmp_path / "working" / "arm1").exists()
    with pytest.raises(RuntimeError, match="silent fresh restart"):
        restore(first["arms"], tmp_path / "empty-input", tmp_path / "working-2")
    (tmp_path / "input" / "other" / "arm0").mkdir(parents=True)
    (tmp_path / "input" / "other" / "arm0" / "last_checkpoint.pt").write_text("dup", encoding="utf-8")
    with pytest.raises(ValueError, match="Multiple previous"):
        restore(first["arms"], tmp_path / "input", tmp_path / "working-3")


class _DatasetApi:
    def __init__(self, flatten=False):
        self.flatten, self.staged = flatten, {}

    def dataset_create_new(self, folder, *, public, **_):
        assert public is False
        self.staged = {p.relative_to(folder).as_posix(): p.stat().st_size for p in Path(folder).rglob("*")
                       if p.is_file() and p.name != "dataset-metadata.json"}
        return SimpleNamespace(ref="/datasets/owner/resume-ckpts", error=None)

    def dataset_list_files(self, slug, page_token=None, page_size=100):
        files = sorted((name.rsplit("/", 1)[-1] if self.flatten else name, size) for name, size in self.staged.items())
        page = files[:1] if page_token is None else files[1:]
        return SimpleNamespace(files=[SimpleNamespace(name=n, total_bytes=b) for n, b in page],
                               next_page_token="p2" if page_token is None else None)


def _status_sequence(monkeypatch, *outcomes):
    import molgap.common.kaggle as common
    queue = list(outcomes)

    def status(_api, _ref):
        value = queue.pop(0) if queue else {"status": "ready"}
        if isinstance(value, Exception):
            raise value
        return value
    monkeypatch.setattr(common, "dataset_status", status)
    monkeypatch.setattr(common, "dataset_details", lambda _api, _ref: SimpleNamespace(current_version_number=1, is_private=True))
    monkeypatch.setattr(ku, "_sleep", lambda _seconds: None)


@pytest.mark.parametrize("flatten", [False, True])
def test_unified_private_upload_verifies_nested_layout(tmp_path: Path, monkeypatch, flatten) -> None:
    (tmp_path / "ckpt").mkdir()
    (tmp_path / "ckpt" / "last_checkpoint.pt").write_bytes(b"weights")
    options = dict(slug="owner/resume-ckpts", mounts=[f"arm0={tmp_path / 'ckpt'}"], require_paths=["arm0/last_checkpoint.pt"])
    plan, code = ku.upload_private_dataset(**options, _api=object())
    assert (plan["status"], plan["anti_flatten_manifest"], code) == ("DRY_RUN", "_dataset_layout.json", 0)
    _status_sequence(monkeypatch, {"status": "ready"})
    assert ku.upload_private_dataset(**options, execute=True, _api=_DatasetApi())[1] == 2
    _status_sequence(monkeypatch, None)
    assert ku.upload_private_dataset(**options, update=True, execute=True, _api=_DatasetApi())[1] == 2
    transient = RuntimeError("indexing")
    transient.platform_error = {"http_status": 403}
    _status_sequence(monkeypatch, None, transient, {"status": "pending"}, {"status": "ready"})
    api = _DatasetApi(flatten=flatten)
    result, code = ku.upload_private_dataset(**options, execute=True, _api=api)
    assert set(api.staged) == {"_dataset_layout.json", "arm0/last_checkpoint.pt"}
    assert (result["status"], code) == (("LAYOUT_MISMATCH", 1) if flatten else ("READY_VERIFIED", 0))
    assert result["layout_check"]["required_missing"] == (["arm0/last_checkpoint.pt"] if flatten else [])


def test_unified_summary_reads_status_pause_gates_and_curve(tmp_path: Path) -> None:
    arm = tmp_path / "kernel" / "run" / "A1"
    arm.mkdir(parents=True)
    (arm.parent / "status.json").write_text(json.dumps({"status": {"A1": {"exit_code": 2}}, "paused": True}), encoding="utf-8")
    (arm / "PAUSED.json").write_text(json.dumps({"epoch": 3, "reason": "wall"}), encoding="utf-8")
    (arm / "gate1.json").write_text(json.dumps({"verdict": "PASS", "detail": {"x": 1}}), encoding="utf-8")
    (arm / "last_checkpoint.pt").write_bytes(b"0123456789")
    (arm / "train_log.jsonl").write_text("".join(json.dumps({"epoch": e, "dev_mae": v, "loss": 1.0 / e}) + "\n"
                                                 for e, v in ((1, 0.2), (2, 0.1), (3, 0.15))), encoding="utf-8")
    summary = ku.summarize_retrieved_tree(tmp_path, write=True)
    item = summary["arms"]["kernel/run/A1"]
    assert summary["runs"][0]["paused"] is True and item["checkpoints"] == {"last_checkpoint.pt": 10}
    assert item["records"] == {"PAUSED.json": {"epoch": 3, "reason": "wall"}, "gate1.json": {"verdict": "PASS"}}
    assert item["train_log"]["records"] == 3 and item["train_log"]["final"]["epoch"] == 3
    assert item["train_log"]["best"]["dev_mae"] == {"min": 0.1, "epoch": 2}
    assert (tmp_path / "_summary.json").is_file()


def test_unified_submit_checks_quota_by_default_and_pushes_a_stage_once(tmp_path: Path, monkeypatch) -> None:
    import molgap.common.kaggle as common
    (tmp_path / "repo" / "exp").mkdir(parents=True)
    (tmp_path / "repo" / "exp" / "train.py").write_text("print(1)\n", encoding="utf-8")
    cred = tmp_path / "kaggle.json"
    cred.write_text(json.dumps({"username": "owner", "key": "k"}), encoding="utf-8")
    quota, posts, live, lose = [], [], {"status": "KernelWorkerStatus.RUNNING"}, []
    monkeypatch.setattr(common, "_quota", lambda _http, hours: quota.append(hours) or {})
    monkeypatch.setattr(common, "kernel_source", lambda _api, _ref: SimpleNamespace() if posts else None)  # exists after a push
    api = SimpleNamespace(kernels_status=lambda _ref: SimpleNamespace(status=live["status"]))

    def push(*, package_dir, credential_path, accelerator, _before_post):
        _before_post()  # the real push calls this right before the POST
        posts.append(1)
        if lose:
            raise RuntimeError("connection reset")
        return {"status": "submitted", "version_number": len(posts)}

    def submit(stage, **options):
        return ku.submit_dual_t4_bundle(tmp_path / stage, credentials=cred, execute=True, _api_for=lambda _o: api,
                                        _push=push, **options)
    _stage(tmp_path, "s1", _arm("a"), _arm("b"))
    assert ku.submit_dual_t4_bundle(tmp_path / "s1")[0]["min_quota_hours"] == 11.0  # default: the kernel's wall cap
    result, code = submit("s1")
    assert (result["status"], code, quota, len(posts)) == ("SUBMITTED", 0, [11.0], 1)
    assert json.loads((tmp_path / "s1" / "push_intent.json").read_text(encoding="utf-8"))["version_number"] == 1
    assert submit("s1")[0]["status"] == "ALREADY_PUSHED" and len(posts) == 1  # a rerun never posts again
    assert submit("s1", new_push=True)[1] == 2 and len(posts) == 1  # not while a version runs
    _stage(tmp_path, "s2", _arm("a"), _arm("b"))
    assert submit("s2")[1] == 2 and len(posts) == 1  # nor from another stage dir of the same kernel
    live["status"] = "KernelWorkerStatus.COMPLETE"
    assert submit("s1", new_push=True)[0]["status"] == "SUBMITTED" and len(posts) == 2
    assert (tmp_path / "s1" / "push_intent.1.json").is_file() and quota == [11.0, 11.0]
    lose.append(1)
    with pytest.raises(RuntimeError, match="connection reset"):
        submit("s2", min_quota_hours=0)  # 0 skips the quota check
    assert quota == [11.0, 11.0]
    assert submit("s2")[1:] == (1,) and len(posts) == 3  # outcome unknown: no second POST


def test_kernel_download_pins_the_pushed_version(tmp_path: Path, monkeypatch, capsys) -> None:
    import sys
    import molgap.common.kaggle as common
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "platforms" / "kaggle"))
    import kernel_download as kd
    seen = []

    class _Client:
        def __enter__(self):
            return SimpleNamespace(kernels=SimpleNamespace(kernels_api_client=SimpleNamespace(
                list_kernel_session_output=lambda _request: SimpleNamespace(log="log"))))

        def __exit__(self, *_):
            return False
    state = {"status": "KernelWorkerStatus.RUNNING"}
    api = SimpleNamespace(build_kaggle_client=_Client, kernels_status=lambda _ref: SimpleNamespace(
        status=state["status"], failure_message=None))
    monkeypatch.setattr(common, "connect_kaggle", lambda _path: api)
    monkeypatch.setattr(common, "kernel_source", lambda _api, _ref: SimpleNamespace(metadata=SimpleNamespace(current_version_number=5)))
    monkeypatch.setattr(kd, "_list_selected_urls", lambda _api, context, _required: seen.append(context.platform_version) or {})
    cred = tmp_path / "kaggle.json"
    cred.write_text(json.dumps({"username": "owner", "key": "k"}), encoding="utf-8")
    fetch = lambda name, **kw: kd._fetch_one_kernel("owner/k", cred, tmp_path / name, **kw)  # noqa: E731
    with pytest.raises(ValueError, match="not finished"):
        fetch("latest")  # the latest version is still running
    with pytest.raises(ValueError, match="not the latest"):
        fetch("older", version=3)  # Kaggle lists files and the log for the latest version only
    state["status"] = "KernelWorkerStatus.COMPLETE"
    assert fetch("done")["version"] == 5 and seen == [5]
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "push_receipt.json").write_text(json.dumps({"requested_kernel": "owner/k", "version_number": 5}), encoding="utf-8")
    assert kd.retrieve_kernels(["--stage-dir", str(stage), "--credentials", str(cred), "--destination", str(tmp_path / "out")]) == 0
    assert seen == [5, 5]
    assert kd.retrieve_kernels(["--kernel", "owner/k", "--version", "4", "--destination-root", str(tmp_path / "root"),
                                "--credentials", str(cred)]) == 2  # the batch path keeps the pin too
    (stage / "push_receipt.json").write_text(json.dumps({"requested_kernel": "owner/k", "version_number": 5,
                                                        "reconciliation_required": True}), encoding="utf-8")
    assert kd.retrieve_kernels(["--stage-dir", str(stage), "--credentials", str(cred)]) == 2  # an unconfirmed push
    (stage / "push_receipt.json").write_text(json.dumps({"requested_kernel": "owner/k", "version_number": None}), encoding="utf-8")
    assert kd.retrieve_kernels(["--stage-dir", str(stage), "--credentials", str(cred)]) == 2  # unknown version: no guess
