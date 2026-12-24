"""Synthetic disposable-cache recovery; no actual machine storage is touched."""
import json
import os
from pathlib import Path
import stat
from types import SimpleNamespace

import pytest

from molgap import local_storage
from molgap.local_storage import (clean_local_storage, clean_tier1_storage,
                                  cleanup_tier1_on_closure, main, tier1_ephemeral_dir)
from test_machine_paths import profile


def retired(paths, suffix="b" * 32):
    path = paths.artifact_root / "source-packages/runtime-cache" / (".incomplete-" + "a" * 64 + "-" + suffix)
    path.mkdir(parents=True)
    (path / "source.tar.gz").write_bytes(b"reproducible source cache")
    return path


def test_default_dry_run_and_explicit_disposable_removal(tmp_path):
    paths = profile(tmp_path)
    target = retired(paths)
    scratch = paths.scratch_root / "molgap-live"
    scratch.mkdir(parents=True)
    (scratch / "result.pt").write_bytes(b"possible unique state")
    first = clean_local_storage(paths, tmp_path / "code")
    assert first["status"] == "DRY_RUN" and not first["executed"]
    by_path = {row["path"]: row for row in first["candidates"]}
    assert by_path[str(target)]["disposition"] == "DISPOSABLE_RETIRED_CACHE"
    assert by_path[str(scratch)]["reason"] == "SCRATCH_LIVENESS_UNKNOWN"
    assert target.exists() and (scratch / "result.pt").exists()
    with pytest.raises(ValueError, match="explicit"):
        clean_local_storage(paths, tmp_path / "code", execute=True)
    result = clean_local_storage(paths, tmp_path / "code", candidates=[target], execute=True)
    assert result["status"] == "REMOVED" and result["executed"]
    assert not target.exists() and (scratch / "result.pt").exists()


@pytest.mark.parametrize("extra", ["checkpoint.pt", "nested"])
def test_unknown_payloads_and_nested_objects_block_the_whole_selection(tmp_path, extra):
    paths = profile(tmp_path)
    safe = retired(paths)
    uncertain = retired(paths, "c" * 32)
    if extra == "nested":
        (uncertain / "SOURCE_FILES.json").mkdir()
    else:
        (uncertain / extra).write_bytes(b"preserve")
    result = clean_local_storage(paths, tmp_path / "code", candidates=[safe, uncertain], execute=True)
    assert result["status"] == "BLOCKED" and not result["executed"]
    assert (safe / "source.tar.gz").exists() and uncertain.exists()


@pytest.mark.parametrize("relative", ["runs/question/v1/operations/journal.json",
    "runs/question/v1/local_preparation_failures/prepared-old", "source-packages/runtime-cache/" + "a" * 64])
def test_locks_stages_journals_failed_preparations_and_live_caches_are_report_only(tmp_path, relative):
    paths = profile(tmp_path)
    target = paths.artifact_root / relative
    target.parent.mkdir(parents=True)
    target.write_bytes(b"preserve")
    result = clean_local_storage(paths, tmp_path / "code", candidates=[target], execute=True)
    assert result["status"] == "BLOCKED" and not result["executed"]
    assert target.read_bytes() == b"preserve"


def test_outside_paths_roots_traversal_and_lookalikes_are_never_removed(tmp_path):
    paths = profile(tmp_path)
    target = retired(paths)
    selections = [paths.data_root, paths.artifact_root, paths.scratch_root,
                  tmp_path / "outside", target / ".." / target.name]
    for selected in selections:
        result = clean_local_storage(paths, tmp_path / "code", candidates=[selected], execute=True)
        assert result["status"] == "BLOCKED" and not result["executed"]
    assert (target / "source.tar.gz").exists()


@pytest.mark.parametrize("link_target", ["sidecar", "ancestor"])
def test_symlinks_and_windows_reparse_paths_block_without_following(tmp_path, monkeypatch, link_target):
    paths = profile(tmp_path)
    target = retired(paths)
    blocked = {"sidecar": target / "source.tar.gz", "ancestor": target.parent}[link_target]
    original = Path.lstat

    def reparse(path, *args, **kwargs):
        if path == blocked:
            return SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=0x400)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", reparse)
    result = clean_local_storage(paths, tmp_path / "code", candidates=[target], execute=True)
    assert result["status"] == "BLOCKED" and not result["executed"]
    assert (target / "source.tar.gz").read_bytes() == b"reproducible source cache"


def test_candidate_changed_after_planning_blocks_before_first_unlink(tmp_path, monkeypatch):
    from molgap import local_storage
    paths = profile(tmp_path)
    first = retired(paths)
    second = retired(paths, "c" * 32)
    original = local_storage._inspect
    calls = []

    def mutate(path, machine):
        calls.append(path)
        if len(calls) == 3:
            (second / "source.tar.gz").write_bytes(b"changed payload")
        return original(path, machine)

    monkeypatch.setattr(local_storage, "_inspect", mutate)
    result = clean_local_storage(paths, tmp_path / "code", candidates=[first, second], execute=True)
    assert result["status"] == "BLOCKED" and not result["executed"]
    assert (first / "source.tar.gz").exists() and second.exists()


def test_cli_profile_dry_run_and_discovery_bound(tmp_path, capsys):
    paths = profile(tmp_path)
    target = retired(paths)
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps({"format": "molgap-machine-paths-v1", **{
        key: str(getattr(paths, key)) for key in ("python", "data_root", "artifact_root", "scratch_root")}}))
    assert main(["--profile", str(profile_path), "--repo-root", str(tmp_path / "code")]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "DRY_RUN" and target.exists()
    for index in range(130):
        (target.parent / ("unknown-" + str(index))).mkdir()
    result = clean_local_storage(paths, tmp_path / "code")
    assert result["truncated"] and len(result["candidates"]) == 128
    assert main(["--profile", str(profile_path), "--repo-root", str(tmp_path / "code"), "--execute"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "BLOCKED" and target.exists()


def test_storage_report_is_read_only_and_counts_exact_duplicates_once(tmp_path, capsys):
    paths = profile(tmp_path)
    block = b"p" * (1 << 20)
    for arm in ("bond_local", "pair_update_norm"):
        directory = paths.artifact_root / "retrieved/run-1/v1" / arm
        directory.mkdir(parents=True)
        (directory / "repeat-a.pt").write_bytes(block)
    unique = paths.artifact_root / "retrieved/run-1/v1/bond_local/selected_model.pt"
    unique.write_bytes(block + b"unique")
    alias = paths.artifact_root / "acceptance/run-1/repeat-a.pt"
    alias.parent.mkdir(parents=True)
    os.link(paths.artifact_root / "retrieved/run-1/v1/bond_local/repeat-a.pt", alias)
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps({"format": "molgap-machine-paths-v1", **{
        key: str(getattr(paths, key)) for key in ("python", "data_root", "artifact_root", "scratch_root")}}))
    before = sorted(p.relative_to(tmp_path).as_posix() for p in paths.artifact_root.rglob("*"))
    assert main(["--profile", str(profile_path), "--repo-root", str(tmp_path / "code"), "--report"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert before == sorted(p.relative_to(tmp_path).as_posix() for p in paths.artifact_root.rglob("*"))
    assert report["status"] == "REPORT" and not report["executed"]
    (group,) = report["duplicate_groups"]
    assert group["copies"] == 2 and group["duplicate_bytes"] == len(block)
    run = next(row for row in report["runs"] if row["run"] == "retrieved/run-1")
    assert run["by_category"] == {"native_proof_copy": 2 * len(block), "selected_model": len(block) + 6}
    assert main(["--profile", str(profile_path), "--repo-root", str(tmp_path / "code"),
                 "--report", "--execute"]) == 1
    capsys.readouterr()
    # Matching artifacts may be overwritten by resume copy2 writers. No broad
    # dedupe mutation is safe, including names other than last_checkpoint.pt.
    resumable = [paths.artifact_root / "retrieved/run-1/v1" / arm / "last_checkpoint.pt"
                 for arm in ("bond_local", "pair_update_norm")]
    for path in resumable:
        path.write_bytes(b"r" * (1 << 20) + b"state")
    dry = [str(p) for p in ("--profile", profile_path, "--repo-root", tmp_path / "code", "--dedupe")]
    assert main(dry) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["status"] == "DRY_RUN" and preview["reclaimable_bytes"] is None
    assert preview["duplicate_bytes"] == len(block) + resumable[0].stat().st_size
    twins = [paths.artifact_root / "retrieved/run-1/v1" / arm / "repeat-a.pt"
             for arm in ("bond_local", "pair_update_norm")]
    assert twins[0].stat().st_ino != twins[1].stat().st_ino
    staged = twins[1].with_name(twins[1].name + ".dedupe-tmp")
    staged.write_bytes(b"preexisting recovery bytes")
    assert main([*dry, "--execute"]) == 1
    done = json.loads(capsys.readouterr().out)
    assert done["status"] == "BLOCKED" and not done["executed"]
    assert twins[0].stat().st_ino != twins[1].stat().st_ino
    assert resumable[0].stat().st_ino != resumable[1].stat().st_ino
    assert all(p.read_bytes() == block for p in twins) and unique.read_bytes() == block + b"unique"
    assert staged.read_bytes() == b"preexisting recovery bytes"
    import shutil
    # Existing resume-style in-place writes cannot modify another independent copy.
    shutil.copy2(unique, twins[1])
    assert twins[0].read_bytes() == block
    assert twins[1].read_bytes() == block + b"unique"


def _tier1_lease(directory, pid=999_999_999, clean=True):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "ephemeral_lease.json").write_text(json.dumps({"pid": pid, "auto_clean_on_closure": clean}))
    return directory


def _tier1_link(target, link):
    try:
        os.symlink(target, link, target_is_directory=True)
    except OSError:
        import subprocess
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
    return link


def test_tier1_ephemeral_dir_leases_reclaims_dead_owner_and_honors_opt_out(tmp_path):
    paths = profile(tmp_path)
    target = tier1_ephemeral_dir(paths, "arm-a", experiment="exp")
    lease = target / "ephemeral_lease.json"; record = json.loads(lease.read_bytes())
    assert target == paths.scratch_root / "ephemeral/arm-a"
    assert record["pid"] == os.getpid() and record["auto_clean_on_closure"] is True
    assert record["experiment"] == "exp"
    with pytest.raises(ValueError, match="live process"):
        tier1_ephemeral_dir(paths, "arm-a")
    (target / "stale.pt").write_bytes(b"stale")
    record["pid"] = 999_999_999
    lease.write_text(json.dumps(record))
    assert tier1_ephemeral_dir(paths, "arm-a").is_dir()
    assert not (target / "stale.pt").exists()
    lease.write_text(json.dumps(dict(record, auto_clean_on_closure=False)))
    with pytest.raises(ValueError, match="forbade closure cleanup"):
        tier1_ephemeral_dir(paths, "arm-a")
    lease.unlink()
    with pytest.raises(ValueError, match="no verifiable lease"):
        tier1_ephemeral_dir(paths, "arm-a")


def test_tier1_storage_dry_run_then_execute_removes_only_eligible_entries(tmp_path, monkeypatch):
    paths = profile(tmp_path)
    scratch = paths.scratch_root / "ephemeral"
    dead = _tier1_lease(scratch / "dead")
    (dead / "payload.pt").write_bytes(b"stale")
    live = _tier1_lease(scratch / "live", pid=424_242)
    opted = _tier1_lease(scratch / "opted", clean=False)
    loose = scratch / "loose.bin"; loose.write_bytes(b"scratch")
    (scratch / ".lock").write_bytes(b"")
    (scratch / "arm.dedupe-tmp").write_bytes(b"recovery")
    direct = paths.scratch_root / "direct.bin"; direct.write_bytes(b"scratch root")
    target = tmp_path / "outside/target"; target.mkdir(parents=True)
    (target / "keep.bin").write_bytes(b"keep")
    link = _tier1_link(target, scratch / "alias")
    cache = paths.artifact_root / "source-packages/runtime-cache" / (
        ".incomplete-" + "a" * 64 + "-" + "b" * 32)
    cache.mkdir(parents=True)
    for name in local_storage._CACHE_FILES:
        (cache / name).write_bytes(b"generated")
    unmanaged = paths.artifact_root / "runs"; unmanaged.mkdir(parents=True)
    (unmanaged / "evidence.json").write_bytes(b"preserve")
    for name in ("diagnostics", "retirement", "official_eval"):
        (paths.artifact_root / name).mkdir()
    stray_dir = paths.artifact_root / "unmanaged"; stray_dir.mkdir()
    (paths.artifact_root / "stray.bin").write_bytes(b"not a directory")
    original = local_storage._pid_alive
    monkeypatch.setattr(local_storage, "_pid_alive",
                        lambda pid: int(pid) == 424_242 or original(pid))
    dry = clean_tier1_storage(paths, tmp_path / "code")
    assert dry["status"] == "DRY_RUN" and not dry["executed"] and dry["receipt"] is None
    reasons = {row["path"]: row["reason"] for row in dry["skipped"]}
    assert reasons[str(live)] == "LIVE_OWNER" and reasons[str(opted)] == "CLOSURE_OPT_OUT"
    assert reasons[str(scratch / ".lock")] == "LOCK_OR_TEMPORARY"
    planned = {row["path"] for row in dry["candidates"]}
    assert {str(dead), str(loose), str(direct), str(link), str(cache)} <= planned
    assert set(dry["unmanaged_artifact_top_level"]) == {"unmanaged"}
    assert dead.exists() and cache.exists() and link.exists()
    assert target.joinpath("keep.bin").read_bytes() == b"keep"
    done = clean_tier1_storage(paths, tmp_path / "code", execute=True, reason="manual test")
    assert done["status"] == "REMOVED" and done["executed"]
    receipt = Path(done["receipt"]); persisted = json.loads(receipt.read_bytes())
    assert persisted["status"] == "REMOVED" and persisted["executed"]
    assert set(persisted["removed"]) == planned
    assert not dead.exists() and not loose.exists() and not direct.exists()
    assert not cache.exists() and not link.exists()
    assert target.joinpath("keep.bin").read_bytes() == b"keep"
    assert live.exists() and opted.exists()
    assert (scratch / ".lock").exists() and (scratch / "arm.dedupe-tmp").exists()
    assert (unmanaged / "evidence.json").read_bytes() == b"preserve"
    assert receipt.parent.name == "tier1-retirement"


def test_cleanup_tier1_on_closure_opt_out_default_and_explicit_profile(tmp_path, monkeypatch):
    paths = profile(tmp_path)
    stale = _tier1_lease(paths.scratch_root / "ephemeral/closure")
    monkeypatch.setenv("MOLGAP_CLOSURE_CLEAN_TIER1", "0")
    disabled = cleanup_tier1_on_closure(tmp_path / "code", profile=paths)
    assert disabled == {"status": "SKIPPED", "executed": False,
                       "removed_count": 0, "skipped_count": 0, "free_gb": None,
                       "low_disk_warning": None, "receipt": None, "unmanaged_count": 0}
    assert stale.exists()
    monkeypatch.delenv("MOLGAP_CLOSURE_CLEAN_TIER1")
    default = cleanup_tier1_on_closure(tmp_path / "code")
    assert default["status"] == "SKIPPED" and default["removed_count"] == 0
    assert stale.exists()
    result = cleanup_tier1_on_closure(tmp_path / "code", profile=paths)
    assert set(result) == {"status", "executed", "removed_count", "skipped_count",
                           "free_gb", "low_disk_warning", "receipt", "unmanaged_count"}
    assert result["status"] == "REMOVED" and result["executed"]
    assert result["removed_count"] == 1 and result["skipped_count"] == 0
    assert result["unmanaged_count"] == 0
    assert result["free_gb"] is not None and type(result["low_disk_warning"]) is bool
    assert not stale.exists() and Path(result["receipt"]).is_file()


def test_reclaim_storage_prunes_closed_and_protects_open_and_weights(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "reclaim_storage", Path(__file__).resolve().parents[1] / "platforms/local/reclaim_storage.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    repo = tmp_path / "repo"
    (repo / "research_memory/derived").mkdir(parents=True)
    (repo / "research_memory/derived/trajectory_index.json").write_text(json.dumps({"trajectories": [
        {"trajectory_id": "T-closed-demo-20261201", "family_id": "closed-demo-20261201",
         "outcome": "NEGATIVE_UNDER_CONTRACT", "record_path": "experiments/pcqm_closed_demo_20261201/rml_finalized/trajectory.json",
         "decision_ref": "experiments/pcqm_closed_demo_20261201/decision.md"},
        {"trajectory_id": "T-open-pending-20261201", "family_id": "open-pending-20261201",
         "outcome": "POSITIVE_UNDER_CONTRACT", "record_path": "experiments/pcqm_open_pending_20261201/rml_finalized/trajectory.json",
         "decision_ref": "experiments/pcqm_open_pending_20261201/decision.md"},
    ]}), encoding="utf-8")
    (repo / "CURRENT_STATE.md").write_text(
        "## Open Acceptance Items\n- open-pending-20261201 width screen is still pending.\n", encoding="utf-8"
    )

    art = tmp_path / "artifacts"
    closed = art / "closed-demo-20261201"
    (closed / "snapshots").mkdir(parents=True)
    (closed / "verify_work_old").mkdir(parents=True)
    (closed / "profile_qualification").mkdir(parents=True)
    disposable = [
        closed / "native_proofs.zip",
        closed / "repeat-a.pt",
        closed / "last_checkpoint.pt",
        closed / "arm__checkpoint.pt",
        closed / "snapshot_pass40.pt",
        closed / "train_shard_0001.pt",
        closed / "snapshots/pass_12.pt",
        closed / "verify_work_old/tmp_tensor.pt",
    ]
    protected = [
        closed / "selected_model.pt",
        closed / "best_model.pt",
        closed / "ema_weights.pt",
        closed / "predictions.pt",
        closed / "metrics.json",
        closed / "source.tar.gz",
    ]
    for p in disposable + protected:
        p.write_bytes(b"x" * 64)

    guarded = art / "open-pending-20261201"
    guarded.mkdir(parents=True)
    guarded_ckpt = guarded / "last_checkpoint.pt"
    guarded_ckpt.write_bytes(b"y" * 64)

    dry = mod.run_reclamation(repo, profile=None, artifact_root=art, auto_closed=True, min_age_hours=0.0, execute=False)
    assert dry["status"] == "DRY_RUN" and dry["planned_files"] == len(disposable)
    assert all(p.exists() for p in disposable)

    done = mod.run_reclamation(repo, profile=None, artifact_root=art, auto_closed=True, min_age_hours=0.0, execute=True)
    assert done["status"] == "REMOVED" and done["removed_files"] == len(disposable)
    assert Path(done["receipt"]).is_file()
    assert not any(p.exists() for p in disposable)
    assert all(p.exists() for p in protected)
    assert guarded_ckpt.exists()



def test_resources_route_rejects_only_on_hard_limits_and_survives_a_broken_tool(tmp_path, monkeypatch, capsys):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "platforms" / "local"))
    import resources as res
    for facts in res.FACTS.values():
        assert {"gpu", "gpus", "vram_gb", "wall_cap_h", "internet"} <= set(facts)  # the real file carries every key route reads
    small = {"gpu": "x", "gpus": 1, "vram_gb": 8, "wall_cap_h": 0, "internet": True}
    sandbox = {"gpu": "y", "gpus": 2, "vram_gb": 16, "wall_cap_h": 11, "internet": True}
    dark = {"gpu": "z", "gpus": None, "vram_gb": None, "wall_cap_h": None, "internet": False}
    monkeypatch.setattr(res, "FACTS", {"small": dict(small, monitor=True), "sandbox": dict(sandbox, monitor=True, quota=True),
                                      "dark": dict(dark, monitor=True, opt_in="live")})
    provider = SimpleNamespace(quota_hours=lambda: 5.0)
    monkeypatch.setitem(sys.modules, "platforms.sandbox.resource_monitor", provider)
    monkeypatch.setitem(sys.modules, "platforms.small.resource_monitor", SimpleNamespace(collect=lambda alert: ([], {"gpu": "fine"})))
    monkeypatch.setitem(sys.modules, "platforms.dark.resource_monitor", SimpleNamespace(collect=lambda alert: ([], {"live": True})))

    def route(*flags):
        assert res.main(["route", *flags]) == 0
        return {line.split()[0]: line for line in capsys.readouterr().out.splitlines()}

    out = route("--hours", "4", "--gpus", "2")
    assert "REJECT" in out["small"] and "OK" in out["sandbox"] and "unchecked: gpus, vram_gb, wall_cap_h" in out["dark"]
    assert "capped at 11 h" in route("--hours", "12")["sandbox"]
    assert "5.0 h of quota" in route("--hours", "12", "--resumable")["sandbox"]  # resumable pays one capped run; quota is short
    out = route("--hours", "1", "--internet")
    assert "REJECT" in out["dark"] and "OK" in out["small"]

    def broken():
        raise TimeoutError("slow")

    provider.quota_hours = broken
    assert "OK" in route("--hours", "20", "--resumable")["sandbox"] and "unchecked: quota" in route("--hours", "1")["sandbox"]
    provider.collect = lambda alert: broken()
    assert res.main([]) == 3
    state = json.loads(capsys.readouterr().out)
    assert state["small"] == {"gpu": "fine"} and state["sandbox"] is None and "not asked" in state["dark"]
    assert [(a["rule"], a["target"]) for a in state["alerts"]] == [("source_error", "sandbox")]
    assert res.main(["--dark"]) == 3
    assert json.loads(capsys.readouterr().out)["dark"] == {"live": True}


def test_resources_state_raises_each_alert_and_clears_it_again(tmp_path, monkeypatch, capsys):
    """A fixture machine with every problem at once; then each problem is removed and its alert goes."""
    if not (Path(__file__).resolve().parents[1] / "platforms/kaggle/check_logs.py").is_file():
        pytest.skip("Kaggle check_logs integration is absent from this isolated checkout")
    import sys
    import time
    from datetime import datetime, timedelta, timezone
    sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "platforms" / name) for name in ("local", "kaggle")]
    import resources as cli
    from platforms.kaggle import resource_monitor as cloud
    from platforms.local import resource_monitor as res
    ls, check_logs = res.local_sched, cloud.check_logs
    art, queue, staged = tmp_path / "art", tmp_path / "sched", tmp_path / "staged"
    (tmp_path / "profile.json").write_text(json.dumps({"artifact_root": str(staged)}))  # pairs live where pair.py stages
    monkeypatch.delenv("MOLGAP_ARTIFACT_ROOT", raising=False)
    monkeypatch.setattr(cloud, "DEFAULT_PROFILE", tmp_path / "profile.json")
    for module, name, value in ((res, "ART", art), (ls, "ROOT", queue), (res.gpu_lock, "jobs", lambda: []),
                                (res.gpu_lock, "used_mib", lambda: 100), (res.gpu_lock, "holder", lambda: None)):
        monkeypatch.setattr(module, name, value)
    monkeypatch.setenv("MOLGAP_SCHED_NO_DAEMON", "1")
    quota = [{"account": "k1", "remaining_hours": 5.0}, {"account": "k2", "error": "HTTPError"}]
    monkeypatch.setattr(cloud.check_quota, "quota_rows", lambda: quota)
    if (Path(__file__).resolve().parents[1] / "platforms/colab/resource_monitor.py").is_file():  # no live Colab call in a fixture machine
        from platforms.colab import resource_monitor as colab
        monkeypatch.setattr(colab, "ART", art)
        monkeypatch.setattr(colab, "_scan", lambda: ([{"id": "z", "balance": 50.0, "rate_hourly": 0.0, "gpus": [], "active": [], "error": None}], 6.77))
    statuses = {"o/slow": ("RUNNING", ""), "o/bad": ("ERROR", "out of memory"), "o/lost": ("COMPLETE", "")}
    monkeypatch.setattr(check_logs, "_load_accounts", lambda key_dir, overrides: {})
    monkeypatch.setattr(check_logs, "_query_scheduler", lambda ref, accounts: statuses[ref])  # an old stage must not ask

    def stage(kernel, hours_ago, pushed):
        folder = staged / "kaggle" / "o" / f"{kernel.split('/')[1]}-0123abcd"
        folder.mkdir(parents=True, exist_ok=True)
        at = (datetime.now(timezone.utc) - timedelta(hours=hours_ago)).isoformat()
        (folder / "push_intent.json").write_text(json.dumps({"kernel": kernel, "state": pushed, "at": at}))
        (folder / "build_receipt.json").write_text(json.dumps({"wall_cap_hours": 4, "arms": [{"arm_id": "a"}, {"arm_id": "b"}]}))

    def submit(label, *opts):
        monkeypatch.setattr(sys, "argv", ["x", "submit", "--label", label, *opts, "--", "python", "-c", "pass"])
        assert ls.main() == 0
        return capsys.readouterr().out.strip()

    def watch(name, *kinds, age_min=0, **more):
        ls.put(path := art / "watch" / f"{name}.json", {"platform": "colab", "alerts": [{"t": 0, "kind": kind, "text": kind} for kind in kinds], **more})
        os.utime(path, (time.time() - age_min * 60,) * 2)

    def run():
        code = cli.main([])
        state = json.loads(capsys.readouterr().out)
        return code, sorted((a["rule"], a["target"]) for a in state["alerts"]), state

    for kernel, hours_ago, pushed in (("o/slow", 6, "SUBMITTED"), ("o/bad", 1, "SUBMITTED"), ("o/lost", 1, "POSTING"), ("o/old", 200, "UNKNOWN")):
        stage(kernel, hours_ago, pushed)
    broke, waits, stale = submit("broke"), submit("waits", "--gpu"), submit("broke")  # one failure alert per label
    ls.put(ls.jp(broke), {**ls.get(ls.jp(broke)), "state": "FAILED", "rc": 3, "ended": time.time()})
    ls.put(ls.jp(stale), {**ls.get(ls.jp(stale)), "state": "FAILED", "ended": time.time() - 7 * 3600, "submitted": 1})
    ls.put(ls.jp(waits), {**ls.get(ls.jp(waits)), "submitted": 2, "reason": "needs 8 GB free RAM"})  # an old GPU job that cannot start
    (art / "watch").mkdir(parents=True)
    watch("e.wait", "waiting_capacity")
    watch("e.dead", "waiting_capacity", age_min=30, raised=[])
    watch("e.end", "waiting_capacity", "gave_up", done=True, age_min=30)

    code, found, state = run()
    assert code == 3 and found == sorted([("job_failed", broke), ("kernel_failed", "o/bad"), ("kernel_stalled", "o/slow"), ("push_unconfirmed", "o/lost"),
                                          ("quota_unreadable", "k2"), ("scheduler_down", "local_sched"), ("local_gpu_blocked", waits), ("watch_stale", "e.dead"),
                                          ("watch_waiting_capacity", "e.wait"), ("watch_gave_up", "e.end"), *[("colab_account_unused", "z")] * ("colab" in cli.FACTS)])
    assert sorted(p["kernel"] for p in state["kaggle"]["pairs"]) == ["o/bad", "o/lost", "o/slow"]
    assert "free RAM" in str(state["alerts"]) and state["kaggle"]["pairs"][0]["arms"] == ["a", "b"]

    for jid, end in ((broke, "DONE"), (waits, "CANCELLED")):  # the newer success also retires the old failure
        ls.put(ls.jp(jid), {**ls.get(ls.jp(jid)), "state": end})
    quota.pop()
    statuses.update({"o/slow": ("COMPLETE", ""), "o/bad": ("COMPLETE", "")})
    stage("o/lost", 1, "SUBMITTED")
    monkeypatch.setattr(res, "ART", tmp_path / "no-watches")
    if "colab" in cli.FACTS:
        monkeypatch.setattr(colab, "ART", tmp_path / "no-watches")
    code, found, _ = run()
    assert code == 3 and found == [("local_gpu_idle", "local")]  # every problem is gone; now the card has nothing to do


def test_dashboard_adds_this_machine_in_live_mode_only(tmp_path, monkeypatch):
    if not (Path(__file__).resolve().parents[1] / "platforms/kaggle/dashboard.py").is_file():
        pytest.skip("Kaggle dashboard is absent from this isolated checkout")
    import subprocess
    import sys
    import types
    kaggle = Path(__file__).resolve().parents[1] / "platforms" / "kaggle"
    # the web service runs `python -S`: the dashboard must import without site-packages or the local tools
    check = "import sys; sys.path.insert(0, sys.argv[1]); import dashboard; assert not {'resources', 'psutil'} & set(sys.modules)"
    subprocess.run([sys.executable, "-S", "-c", check, str(kaggle)], check=True)
    sys.path.insert(0, str(kaggle))
    import dashboard
    monkeypatch.setattr(dashboard, "fetch_live_snapshot", lambda **kwargs: {"accounts": [], "kernels": []})
    asked = []
    tools = types.ModuleType("resources")
    tools.collect = lambda: asked.append(1) or {"alerts": [{"rule": "kernel_failed", "target": "o/x", "detail": "oom"}]}
    monkeypatch.setitem(sys.modules, "resources", tools)
    state = dashboard.LiveState(key_dir=tmp_path, cred_overrides=None, explicit_targets=None, attempt_id="v1",
                                scan_limit=1, read_timeout=1, min_interval=10)
    assert state.get()["machine"]["alerts"][0]["target"] == "o/x"
    assert state.get(force=True)["machine"]["alerts"] and len(asked) == 1  # at most once a minute
    state._machine_at -= 61
    assert state.get()["machine"] and len(asked) == 2
    monkeypatch.setitem(sys.modules, "resources", None)  # a host without the local tools
    state._machine_at -= 61
    assert "unavailable" in state.get()["machine"]
    assert "renderMachine(d.machine)" in state.page and 'id="machine"' in state.page


def test_reclaim_guards_fail_closed_and_closed_slugs_match_one_way(tmp_path):
    """N5: no worktree list means no deletion; a short directory name must not match a longer closed slug."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("reclaim_storage_n5", Path(__file__).resolve().parents[1] / "platforms/local/reclaim_storage.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fake = tmp_path / "not_a_repo"
    (fake / ".git").mkdir(parents=True)  # git cannot list worktrees here
    with pytest.raises(RuntimeError):
        mod._active_worktree_guards(fake, set())
    closed = {"demo-closed-100k-20261201"}
    assert mod._slug_matches("pcqm_demo_closed_100k_20261201_extra", closed)
    assert not mod._slug_matches("pcqm_demo", closed)
    for kept in ("source.tar.gz", "best_model.pt", "selected_model.pt", "live_ema.pt", "predictions.npz"):
        assert mod._is_protected_file(kept), kept  # results and weights survive a closed experiment's reclaim
    assert not mod._is_protected_file("optimizer_scratch.bin")
