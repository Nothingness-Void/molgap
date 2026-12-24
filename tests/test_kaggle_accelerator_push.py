from __future__ import annotations

import json
from pathlib import Path

import pytest

from molgap import kaggle_accelerator_push


class _Response:
    def raise_for_status(self) -> None: return None
    def json(self) -> dict: return {"error": None, "invalidDatasetSources": []}


@pytest.mark.parametrize("response_payload", [
    {"error": None, "invalidDatasetSources": []},
    {"error": None, "ref": "owner/actual-title-slug", "versionNumber": 2,
     "url": "https://www.kaggle.com/code/owner/actual-title-slug", "invalidDatasetSources": []},
])
def test_push_kernel_sends_machine_shape_without_exposing_key(tmp_path: Path, monkeypatch, response_payload) -> None:
    package = tmp_path / "package"
    package.mkdir()
    (package / "script.py").write_text("print('ok')\n", encoding="utf-8")
    (package / "kernel-metadata.json").write_text(json.dumps({
        "id": "owner/kernel", "title": "Kernel title", "code_file": "script.py", "language": "python", "kernel_type": "script",
        "is_private": "true", "enable_internet": "false", "dataset_sources": ["owner/data"]}), encoding="utf-8")
    credentials = tmp_path / "kaggle.json"
    credentials.write_text(json.dumps({"username": "owner", "key": "secret-value"}), encoding="utf-8")
    captured, events = {}, []

    def fake_post(url, *, auth, json, timeout, headers=None):
        events.append("post")
        captured.update({"url": url, "auth": auth, "json": json, "timeout": timeout})
        return _Response()

    push = lambda path=credentials: kaggle_accelerator_push.push_kernel_with_accelerator(  # noqa: E731
        package_dir=package, credential_path=path, accelerator="NvidiaTeslaT4", _before_post=lambda: events.append("before_post"))
    monkeypatch.setattr(kaggle_accelerator_push.requests, "post", fake_post)
    monkeypatch.setattr(_Response, "json", lambda self: response_payload)
    result = push()

    assert result["status"] == "submitted" and captured["json"]["machineShape"] == "NvidiaTeslaT4"
    assert captured["json"]["enableTpu"] is False and captured["json"]["enableGpu"] is True
    assert "secret-value" not in json.dumps(result) and result["kernel"] == response_payload.get("ref")
    assert result["requested_kernel"] == "owner/kernel" and result["reconciliation_required"] is ("ref" not in response_payload)
    assert events == ["before_post", "post"]

    if "ref" not in response_payload:
        def timeout(*args, **kwargs):
            events.append("post")
            raise kaggle_accelerator_push.requests.Timeout("response lost")
        monkeypatch.setattr(kaggle_accelerator_push.requests, "post", timeout)
        unknown = push()
        assert unknown["status"] == "submission_unknown"
        assert unknown["kernel"] is None and unknown["reconciliation_required"]
        assert "secret-value" not in json.dumps(unknown)
        assert events[-2:] == ["before_post", "post"]

        events.clear()
        with pytest.raises(FileNotFoundError):
            push(tmp_path / "missing-kaggle.json")
        assert events == []


def test_observed_identity_uses_the_actual_slug_and_never_guesses_a_conflict():
    kept = kaggle_accelerator_push._observed_identity({
        "ref": "owner/title-generated-slug",
        "url": "https://www.kaggle.com/code/owner/title-generated-slug?scriptVersionId=123",
        "versionNumber": 2, "kernelId": 77,
    }, "owner")
    assert (kept["kernel"], kept["script_version_id"], kept["version_number"], kept["kernel_id"]) == ("owner/title-generated-slug", "123", 2, 77)
    clash = kaggle_accelerator_push._observed_identity({
        "ref": "owner/requested-slug", "url": "https://www.kaggle.com/code/owner/other-slug",
    }, "owner")
    assert (clash["kernel"], clash["identity_conflicts"]) == (None, ["response_ref_url_conflict"])


def test_push_kernel_rejects_unverified_tpu_batch_path(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="executed both script and notebook"):
        kaggle_accelerator_push.push_kernel_with_accelerator(package_dir=tmp_path, credential_path=tmp_path / "kaggle.json", accelerator="TpuV5E8")


# --- Unified model-agnostic Dual-T4 engine (molgap.kaggle_unified)
import runpy
from types import SimpleNamespace

from molgap import kaggle_unified as ku


def _arm(arm_id, **extra):
    return {"arm_id": arm_id, "entry": "exp/train.py", "args": ["--out", "{arm_out}", "--data", "{dataset:ckpt}"], **extra}


def _stage(tmp_path, name, *arms, **options):
    manifest = {"owner": "owner", "slug": "unified-probe", "datasets": {"ckpt": {"ref": "unified-ckpts"}}, "arms": list(arms)}
    return ku.stage_dual_t4_bundle(manifest, tmp_path / name, repo_root=tmp_path / "repo", allow_dirty=True, **options)


def test_two_stage_lane_pairs_with_a_one_stage_lane_and_resumes_on_its_card(tmp_path: Path, monkeypatch, capsys) -> None:
    import shutil
    import subprocess
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "platforms" / "kaggle"))
    monkeypatch.setattr(sys, "path", list(sys.path))  # the kernel puts its temporary source tree on the path
    import pair
    script = ("import helper, os, sys\nfrom pathlib import Path\nstage, out = sys.argv[1], Path(sys.argv[2])\n"
              "(out / 'gpu').write_text(os.environ['CUDA_VISIBLE_DEVICES'])\n"
              "if stage == 'A':\n    (out / 'a.txt').write_text(str(helper.VALUE))\n"
              "elif stage == 'B':\n    assert (out.parent / 'A' / 'a.txt').read_text() == str(helper.VALUE)\n"
              "    if not (out / 'ckpt.pt').exists():\n        (out / 'ckpt.pt').write_text('half')\n        sys.exit(2)\n"
              "    (out / 'done').write_text('ok')\n")
    chain = {"entry": "exp/train.py", "est_hours": 2, "stages": [{"name": n, "args": [n, "{arm_out}"]} for n in "AB"],
             "resume": {"dataset": "me/chain-resume", "require_resume": False, "required_files": ["ckpt.pt", "a.txt"], "optional_files": []}}
    lanes = [{"arm": "exp/solo.json", "id": "solo"}, {"arm": "exp/chain.json", "id": "chain"}]
    files = {"exp/train.py": script, "exp/helper.py": "VALUE = 7\n", "exp/lost.py": "import nosuchmodule_xyz\n",
             "exp/solo.json": json.dumps({"entry": "exp/train.py", "args": ["S", "{arm_out}"], "est_hours": 1}),
             "exp/chain.json": json.dumps(chain), "ok.json": json.dumps({"owner": "me", "slug": "pair-probe", "lanes": lanes})}
    repo = tmp_path / "repo"
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text, encoding="utf-8")
    for step in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
        subprocess.run(["git", "-C", str(repo), *step], check=True, capture_output=True)
    for arm, reason in (({"entry": "exp/lost.py"}, "nosuchmodule_xyz"), ({"args": ["{source}/exp/missing.cfg"]}, "not embedded")):
        with pytest.raises(ValueError, match=reason):  # a missing module or file fails before any push
            _stage(tmp_path, "bad", _arm("solo"), _arm("x", **arm))
    with pytest.raises(ValueError, match="exactly 2 arms"):
        _stage(tmp_path, "one", _arm("solo"))
    with pytest.raises(ValueError, match="combines kernel and dataset"):
        _stage(tmp_path, "both", _arm("a", resume={"kernel": "owner/prev-kernel", "dataset": "owner/prev-data"}), _arm("b"))
    first, second = (_stage(tmp_path, f"d{n}", _arm("a"), _arm("b")) for n in (1, 2))
    assert first["archive_digest"] == second["archive_digest"] and first["kernel_py_digest"] == second["kernel_py_digest"]
    cli = lambda verb: pair.main([verb, str(repo / "ok.json"), "--repo-root", str(repo), "--artifact-root", str(tmp_path / "art")])  # noqa: E731
    assert cli("plan") == 0 and "exp/helper.py" in capsys.readouterr().out  # the sibling module is packed
    assert cli("push") == 0  # a dry run: it stages at HEAD
    ns = runpy.run_path(str(next((tmp_path / "art").rglob("kernel.py"))), run_name="probe")
    meta = json.loads(next((tmp_path / "art").rglob("kernel-metadata.json")).read_text(encoding="utf-8"))
    assert meta["dataset_sources"] == ["me/chain-resume"] and meta["is_private"] is True
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: "Tesla T4\nTesla T4")  # the kernel asks nvidia-smi
    run = lambda name, release=ns["RELEASE"]: (ns["run_kernel"](release, [], root=tmp_path / name), tmp_path / name / "working" / release["run_name"])[1]  # noqa: E731
    one = run("r1")
    assert (one / "solo" / "gpu").read_text() == "0" and json.loads((one / "status.json").read_text())["paused"]
    assert (one / "chain" / "A" / "gpu").read_text() == (one / "chain" / "B" / "gpu").read_text() == "1"  # both stages used one card
    assert (one / "chain" / "stage_A.done").exists() and not (one / "chain" / "stage_B.done").exists()  # B paused with a checkpoint
    shutil.copytree(one, tmp_path / "r2" / "input" / "prev")  # the pushed resume dataset, mounted
    two = run("r2")
    assert (two / "chain" / "B" / "done").read_text() == "ok" and not (two / "chain" / "A" / "gpu").exists()  # A was skipped
    shutil.copytree(two, tmp_path / "r3" / "input" / "prev")
    assert not (run("r3") / "chain" / "B" / "gpu").exists()  # a finished chain starts nothing again
    for name, earlier in (("x", one), ("y", two)):
        shutil.copytree(earlier, tmp_path / "r4" / "input" / name)
    with pytest.raises(ValueError, match="Multiple previous"):
        run("r4")  # two earlier copies of one file are never guessed between
    arms = ns["RELEASE"]["arms"]
    strict = {**ns["RELEASE"], "arms": [arms[0], {**arms[1], "resume": {**arms[1]["resume"], "require_resume": True}}]}
    with pytest.raises(RuntimeError, match="silent fresh restart"):
        run("r5", strict)  # a resume with nothing to resume from stops before any GPU worker


def test_a_fixed_dataset_brings_what_its_shards_pickle_and_what_the_image_lacks(tmp_path: Path) -> None:
    for rel, text in {"exp/train.py": "", "src/molgap/__init__.py": "", "src/molgap/pcqm_wedge.py": "import torch_geometric\n", "src/molgap/training_reproducibility.py": ""}.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")
    manifest = {"owner": "owner", "slug": "fixed-probe", "data_preset": "pcqm500k", "arms": [{"arm_id": n, "entry": "exp/train.py"} for n in "ab"]}
    receipt = ku.stage_dual_t4_bundle(manifest, tmp_path / "stage", repo_root=tmp_path, allow_dirty=True, check_imports=False)
    packed = runpy.run_path(str(tmp_path / "stage" / "kernel" / "kernel.py"), run_name="probe")["RELEASE"]
    assert "src/molgap/pcqm_wedge.py" in receipt["embedded_files"]  # nothing in the lane named it
    assert [p["module"] for p in packed["pip_packages"]] == ["torch_geometric"]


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
    quota, posts, live, lose, uploads = [], [], {"status": "KernelWorkerStatus.RUNNING"}, [], []
    missing_ds: set[str] = set()
    monkeypatch.setattr(common, "dataset_status", lambda _api, ref: None if ref == "owner/b-resume" or ref in missing_ds else {"status": "ready"})
    monkeypatch.setattr(ku, "upload_private_dataset", lambda **kw: uploads.append(kw) or ({}, 0))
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
    resume = {"dataset": "owner/b-resume", "local_dir": str(tmp_path), "required_files": ["B/last_checkpoint.pt"], "optional_files": []}
    _stage(tmp_path, "s_bad_rk", _arm("a", resume={"kernel": "owner/unified-probe"}), _arm("b"))
    assert submit("s_bad_rk")[1] == 2 and not posts  # premature resume.kernel blocked before POST
    _stage(tmp_path, "s1", _arm("a"), _arm("b", resume=resume))
    missing_ds.add("owner/unified-ckpts")
    assert submit("s1")[1] == 2 and not posts  # missing mounted dataset blocked before POST
    missing_ds.clear()
    assert ku.submit_dual_t4_bundle(tmp_path / "s1")[0]["min_quota_hours"] == 11.0  # default: the kernel's wall cap
    result, code = submit("s1")
    assert (result["status"], code, quota, len(posts)) == ("SUBMITTED", 0, [11.0], 1)
    assert uploads[0]["includes"] == ["last_checkpoint.pt"] and uploads[0]["require_paths"] == ["b/B/last_checkpoint.pt"]  # nested files upload by name
    assert json.loads((tmp_path / "s1" / "push_intent.json").read_text(encoding="utf-8"))["version_number"] == 1
    assert submit("s1")[0]["status"] == "ALREADY_PUSHED" and len(posts) == 1  # a rerun never posts again
    assert submit("s1", new_push=True)[1] == 2 and len(posts) == 1  # not while a version runs
    _stage(tmp_path, "s2", _arm("a"), _arm("b"))
    assert submit("s2")[1] == 2 and len(posts) == 1  # nor from another stage dir of the same kernel
    for odd in ("KernelWorkerStatus.CANCEL_REQUESTED", None):  # only a finished state lets a push through
        live["status"] = odd
        assert submit("s2")[1] == 2 and len(posts) == 1
    wrong = tmp_path / "wrong.json"
    wrong.write_text(json.dumps({"username": "someone-else", "key": "k"}), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match requested owner"):
        ku.submit_dual_t4_bundle(tmp_path / "s2", credentials=wrong, execute=True, _api_for=lambda _o: api, _push=push)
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


def test_no_new_file_pushes_kernels_on_its_own() -> None:
    import subprocess
    found = subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[1]), "grep", "--untracked", "-lE", r"kernels/push|kernels push|kernels_push|dataset_create_new|dataset_create_version|push_kernel_with_accelerator\(|kaggle_accelerator_push import",
                            "--", "src", "platforms", "experiments"], capture_output=True, text=True).stdout.split()
    legacy = {"experiments/pcqm_route_b/kaggle/archive/submit_wave1_when_ready.ps1", "experiments/pcqm_stage1b_matched_500k_20261202/submit.py",
              "experiments/pcqm_stage1b_matched_500k_20261202/transfer.py", "platforms/kaggle/molgap/kaggle_accelerator_push.py", "platforms/kaggle/molgap/kaggle_unified.py"}
    extra = {name for name in found if name.endswith((".py", ".ps1", ".sh", ".bat"))} - legacy
    assert not extra, f"push through platforms/kaggle/pair.py instead: {sorted(extra)}"


def test_a_lost_push_at_an_earlier_commit_blocks_the_next_push(tmp_path: Path) -> None:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "platforms" / "kaggle"))
    import pair
    lost, new = tmp_path / "k-aaaaaaaa", tmp_path / "k-bbbbbbbb"
    lost.mkdir()
    new.mkdir()
    (lost / "push_intent.json").write_text(json.dumps({"state": "UNKNOWN"}), encoding="utf-8")
    assert pair.unconfirmed(new, "k") == lost and pair.unconfirmed(lost, "k") is None  # its own record is the push gate's business
    (lost / "push_intent.json").write_text(json.dumps({"state": "SUBMITTED"}), encoding="utf-8")
    assert pair.unconfirmed(new, "k") is None
    real_pair = Path(__file__).resolve().parents[1] / "experiments/pcqm_c1_passes40_500k_20261216/pair_s42.json"
    if real_pair.is_file():  # regression guard: real training closure must never pull unbundled lazy deps (e.g. torch_cluster)
        assert pair.main(["plan", str(real_pair), "--repo-root", str(real_pair.parents[2])]) == 0


def test_retrieved_pair_run_reads_terminal_and_closes_with_staged_files(tmp_path: Path) -> None:
    import subprocess, sys
    from types import SimpleNamespace
    from molgap import experiment_cli_close as cli
    repo, run = tmp_path / "repo", tmp_path / "dest" / "run"
    (repo / "experiments/q").mkdir(parents=True)
    spec = {"arms": [{"arm_id": "A"}, {"arm_id": "B"}]}
    (repo / "experiments/q/experiment.json").write_text(json.dumps(spec), encoding="utf-8")
    for arm, stage in (("A", "B"), ("B", "main")):  # A has stages, so its files sit one folder down
        (run / arm / stage).mkdir(parents=True)
        (run / arm / stage / "selected_model.pt").write_bytes(b"w")
    adapter, row = Path(__file__).resolve().parents[1] / "platforms/kaggle/adapter.py", {"exit_code": 0, "paused": False, "complete": True}

    def verdict(**arms):
        (run / "status.json").write_text(json.dumps({"status": {a: {**row, **v} for a, v in arms.items()}, "elapsed_s": 5}), encoding="utf-8")

    def states(root):
        data, _ = cli._run_adapter(adapter, "status", repo, "experiments/q", ["--retrieved-root", str(root)])
        return {a: s["state"] for a, s in data["arms"].items()}

    verdict(A={}, B={})
    assert states(run.parent) == states(run) == {"A": "COMPLETE", "B": "COMPLETE"}  # the destination or the run folder
    assert cli._arms_and_weights(SimpleNamespace(retrieved_root=run), "experiments/q", adapter, spec, repo) is None
    verdict(A={}, B={"exit_code": 1, "complete": False})
    assert cli._arms_and_weights(SimpleNamespace(retrieved_root=run), "experiments/q", adapter, spec, repo)[0]["arms"] == ["B"]  # no failure evidence yet
    (run / "B/main/train_log.jsonl").write_text("{}\n", encoding="utf-8")
    assert cli._arms_and_weights(SimpleNamespace(retrieved_root=run), "experiments/q", adapter, spec, repo) is None
    verdict(A={"exit_code": 2, "paused": True, "complete": False}, B={})
    assert states(run) == {"A": "PAUSED", "B": "COMPLETE"}
    (run / "A/B/selected_model.pt").unlink()
    verdict(A={}, B={})
    assert cli._arms_and_weights(SimpleNamespace(retrieved_root=run), "experiments/q", adapter, spec, repo)[0]["arms"] == ["A"]  # no retained weight
    (run / "A/B/completion.json").write_text("{}", encoding="utf-8")
    assert cli._arms_and_weights(SimpleNamespace(retrieved_root=run), "experiments/q", adapter, {**spec, "cpu_test": True}, repo) is None  # a route test keeps only its completion record


def test_pair_close_writes_a_closure_package_the_terminal_pipeline_accepts(tmp_path: Path, monkeypatch, capsys) -> None:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "platforms" / "kaggle"))
    monkeypatch.setattr(sys, "path", list(sys.path))
    import pair
    from test_terminal_trace_closure import create_candidate_arm, setup_mock_repo
    from molgap.kaggle_unified import DATA_PRESETS
    from molgap.research_memory.terminal_wiring import close_terminal_arm
    setup_mock_repo(tmp_path)
    arm = create_candidate_arm(tmp_path, "exp_legacy", "TB-legacy", "run-legacy:1", "ev-legacy-1", include_trace_artifact=False)
    exp, run, preset = arm["exp_dir"], tmp_path / "dest" / "run", DATA_PRESETS["pcqm500k"]["fixed"]  # what the kernel mounted
    run.mkdir(parents=True)
    (exp / "experiment.json").write_text(json.dumps({"arms": [{"arm_id": "A"}, {"arm_id": "B"}]}), encoding="utf-8")
    (run.parent / "_kernel_retrieval.json").write_text(json.dumps({"kernel": "o/k", "version": 3, "files": []}), encoding="utf-8")
    done = {"exit_code": 0, "paused": False, "complete": True}

    def kernel(digest=preset["witness_digest"], b=done, owner=preset["ref"].split("/")[0]):
        (run / "status.json").write_text(json.dumps({"status": {"A": done, "B": b}, "elapsed_s": 7200}), encoding="utf-8")
        (run / "run_provenance.json").write_text(json.dumps({"owner": owner, "datasets": {"fixed": {**preset, "witness_digest": digest}},
                                                             "arms": [{"resume": {"required_files": ["last_checkpoint.pt"]}}]}), encoding="utf-8")

    facts = {"effect_meV": None, "ci_meV": None, "failure_mode": None, "search_terms": ["pair"], "source": None}
    judgement = {"trajectory": str(arm["traj_path"]), "action_id": "act-1", "run_id": "run-legacy:1", "evidence_id": "ev-legacy-1", "scope": "500k",
                 "outcome": "INCONCLUSIVE", "verdict": "INCONCLUSIVE", "decision_ref": "experiments/exp_legacy/decision.md", "facts": facts,
                 "v5_outcome": dict.fromkeys(("execution_status", "artifact_status", "comparison_status", "scientific_status", "transfer_status",
                                              "budget_decision", "full_handoff_status"), "x"),
                 "next_allowed_actions": [], "reopen_conditions": ["new authority"], "gate": {"batch_size": 256, "passes": 35, "precision": "bf16"}}

    def close(*flags, drop=(), **change):
        body = {k: v for k, v in {**judgement, **change}.items() if k not in drop}
        (tmp_path / "j.json").write_text(json.dumps(body), encoding="utf-8")
        code = pair.main(["close", "--retrieved", str(run.parent), "--judgement", str(tmp_path / "j.json"), "--repo-root", str(tmp_path), *flags])
        return code, capsys.readouterr().out

    kernel()
    assert close()[0] == 0 and not (exp / "rml_closure").exists()  # a dry run writes nothing
    unknown = {"role_use": {"official_validation": "untouched", "test_dev": "unknown", "test_challenge": "untouched"}}
    for message, call in (("judgement needs", lambda: close(drop=("reopen_conditions",))), ("untouched, consumed or not_applicable", lambda: close(roles=unknown))):
        code, out = call()
        assert code == 2 and message in out
    kernel(digest="0" * 64)
    assert "cannot be shown untouched" in close()[1]  # a mounted dataset that is not the accepted mirror
    kernel(owner="someone-else")
    assert "cannot be shown untouched" in close()[1]  # the same name under another account
    kernel(b={**done, "complete": False})
    assert "positive outcome" in close(outcome="POSITIVE_UNDER_CONTRACT")[1] and "failure_mode" in close()[1]  # an unfinished arm
    assert "KEEP needs" in close(verdict="KEEP", facts={**facts, "failure_mode": "paused"})[1]  # unfinished weights are never kept
    kernel()
    assert "KEEP needs" in close(verdict="KEEP", outcome="INFRASTRUCTURE_ONLY")[1]  # only a cpu_test experiment may keep an infrastructure-only outcome
    code, out = close("--execute")
    made = json.loads(out)
    assert code == 0 and (exp / "train_config.json").is_file() and (exp / "evidence/pair_run.json").is_file() and "--route archive" in made["next"] and "only with the user's yes" in made["next"]
    assert "never overwritten" in close("--execute")[1]
    assert close_terminal_arm(repo_root=tmp_path, trajectory=arm["traj_path"], terminal=tmp_path / made["terminal"])["pipeline_status"] == "COMPLETE"
