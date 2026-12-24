"""platforms/cpu_test_job.py: a paused-and-resumed run ends with the weights an uninterrupted run reaches."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "platforms"))
import cpu_test_job as job  # noqa: E402


def test_pause_then_resume_equals_an_uninterrupted_run(tmp_path):
    fast = ["--steps", "60", "--step-seconds", "0.001"]
    assert job.main(["--out", str(tmp_path / "a"), *fast]) == 0
    assert job.main(["--out", str(tmp_path / "b"), *fast, "--pause-after-seconds", "0.01"]) == 2
    assert (tmp_path / "b/PAUSED.json").is_file() and (tmp_path / "b/last_checkpoint.pt").is_file()
    assert job.main(["--out", str(tmp_path / "b"), *fast, "--pause-after-seconds", "0.01"]) == 0  # a resume ignores the one-time pause
    read = lambda d: json.loads((tmp_path / d / "completion.json").read_text())["weights_sha256"]  # noqa: E731
    assert read("a") == read("b") and not (tmp_path / "b/PAUSED.json").exists()


def test_the_job_leaves_its_final_weights_and_the_gate_takes_a_target_branch(tmp_path):
    import subprocess
    assert job.main(["--out", str(tmp_path), "--steps", "20", "--step-seconds", "0"]) == 0 and (tmp_path / "selected_model.pt").is_file()
    gate = Path(__file__).resolve().parents[1] / "platforms/local/close_experiment_gate.py"
    assert "--target-branch" in subprocess.run([sys.executable, str(gate), "--help"], capture_output=True, text=True, encoding="utf-8", check=True).stdout


def test_cpu_test_experiments_close_without_hand_made_inputs(tmp_path, monkeypatch, capsys):
    """pair.py close and platforms/ims/close.py generate the judgement, decision.md and RML plan for a cpu_test experiment; the terminal pipeline takes the result."""
    import shutil
    from test_terminal_trace_closure import setup_mock_repo
    from molgap.research_memory.terminal_wiring import close_terminal_arm
    repo_root = Path(__file__).resolve().parents[1]
    monkeypatch.setattr(sys, "path", [*sys.path, str(repo_root / "platforms/kaggle"), str(repo_root / "platforms/ims")])
    ims_descriptor = repo_root / "platforms/ims/platform.json"
    kaggle_descriptor = repo_root / "platforms/kaggle/platform.json"
    if ims_descriptor.is_file():
        import close as ims_close
    if kaggle_descriptor.is_file():
        import pair
    setup_mock_repo(tmp_path)
    write = lambda path, obj: (path.parent.mkdir(parents=True, exist_ok=True), path.write_text(json.dumps(obj), encoding="utf-8"))  # noqa: E731
    closers = []
    if kaggle_descriptor.is_file():
        write(tmp_path / "experiments/infra_cpu_test_p/experiment.json", {"cpu_test": True, "logical_run_id": "p-run", "arms": [{"arm_id": "a"}, {"arm_id": "b"}]})
        (tmp_path / "experiments/infra_cpu_test_p/protocol.md").write_text("route test\n", encoding="utf-8")
        kernel = tmp_path / "kaggle"
        done = {"exit_code": 0, "paused": False, "complete": True}
        write(kernel / "run/status.json", {"status": {"a": done, "b": done}, "elapsed_s": 36})
        write(kernel / "_kernel_retrieval.json", {"kernel": "o/k", "version": 1, "files": []})
        closers.append(("infra_cpu_test_p", pair, ["close", "--retrieved", str(kernel)]))
        # no experiment.json: the arms come from the lanes of the pair file that names the retrieved kernel
        write(tmp_path / "experiments/infra_cpu_test_n/run_spec.json", {"cpu_test": True})
        (tmp_path / "experiments/infra_cpu_test_n/protocol.md").write_text("route test\n", encoding="utf-8")
        lanes = tmp_path / "kaggle_n"
        write(lanes / "run/status.json", {"status": {"a": done, "b": done}, "elapsed_s": 36})
        write(lanes / "_kernel_retrieval.json", {"kernel": "o/n", "version": 1, "files": []})
        assert pair.main(["close", "--retrieved", str(lanes), "--experiment", "experiments/infra_cpu_test_n", "--repo-root", str(tmp_path)]) == 2
        assert "pair file" in capsys.readouterr().out
        for arm in ("a", "b"):
            write(tmp_path / f"experiments/infra_cpu_test_n/{arm}.json", {"entry": "t.py"})
        write(tmp_path / "experiments/infra_cpu_test_n/pair.json", {"owner": "o", "slug": "n", "lanes": [
            {"arm": f"experiments/infra_cpu_test_n/{arm}.json", "id": arm} for arm in ("a", "b")]})
        closers.append(("infra_cpu_test_n", pair, ["close", "--retrieved", str(lanes)]))
    if ims_descriptor.is_file():
        write(tmp_path / "experiments/infra_cpu_test_i/run_spec.json", {"cpu_test": True, "run_id": "i-run", "resources": {"ngpus": 0}, "sealed_roles": {"test_dev_read": False}})
        (tmp_path / "experiments/infra_cpu_test_i/protocol.md").write_text("route test\n", encoding="utf-8")
        ims = tmp_path / "ims"
        write(ims / "retrieval.json", {"observation": {"submission": {"training_job": "1.ccpbs1"}}})
        assert job.main(["--out", str(ims / "training"), "--steps", "40", "--step-seconds", "0.001", "--pause-after-seconds", "0.01"]) == 2
        assert job.main(["--out", str(ims / "training"), "--steps", "40", "--step-seconds", "0.001"]) == 0
        assert json.loads((ims / "training/completion.json").read_text())["elapsed_s"] > 0.01
        closers.append(("infra_cpu_test_i", ims_close, ["--retrieved", str(ims)]))
    run = lambda mod, *argv: (mod.main(list(argv) + ["--repo-root", str(tmp_path)]), json.loads(capsys.readouterr().out))  # noqa: E731
    for exp, mod, where in closers:
        flags = [*where, "--experiment", f"experiments/{exp}"]
        code, out = run(mod, *flags)
        assert code == 0 and out["status"] == "DRY_RUN" and not (tmp_path / f"experiments/{exp}/rml").exists()  # a dry run writes nothing
        code, out = run(mod, *flags, "--execute")
        assert code == 0 and out["status"] == "PACKAGE_WRITTEN" and out["train_config"] == "written", out
        exp_dir = tmp_path / "experiments" / exp
        terminal = json.loads((exp_dir / "rml_closure/terminal.json").read_text())
        assert terminal["evidence"]["scope"] == "cpu_test_route" and terminal["decision"]["outcome"] == "INFRASTRUCTURE_ONLY" and terminal["decision"]["facts"]["effect_meV"] is None
        assert terminal["costs"][0]["measurement"]["wall_hours"]["status"] == "measured"
        assert close_terminal_arm(repo_root=tmp_path, trajectory=exp_dir / "rml/trajectory.json", terminal=exp_dir / "rml_closure/terminal.json")["pipeline_status"] == "COMPLETE"
    if ims_descriptor.is_file():
        stale = json.loads((ims / "training/completion.json").read_text())
        stale.pop("elapsed_s")
        write(ims / "training/completion.json", stale)
        shutil.rmtree(tmp_path / "experiments/infra_cpu_test_i/rml_closure")
        code, out = run(ims_close, "--retrieved", str(ims), "--experiment", "experiments/infra_cpu_test_i", "--execute")
        assert code == 2 and "elapsed_s" in out["reason"]
