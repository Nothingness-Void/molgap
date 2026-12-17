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
    import close as ims_close
    import pair
    setup_mock_repo(tmp_path)
    write = lambda path, obj: (path.parent.mkdir(parents=True, exist_ok=True), path.write_text(json.dumps(obj), encoding="utf-8"))  # noqa: E731
    for name, spec in (("infra_cpu_test_p", {"cpu_test": True, "logical_run_id": "p-run", "arms": [{"arm_id": "a"}, {"arm_id": "b"}]}),
                       ("infra_cpu_test_i", {"cpu_test": True, "run_id": "i-run", "resources": {"ngpus": 0}, "sealed_roles": {"test_dev_read": False}})):
        write(tmp_path / f"experiments/{name}" / ("experiment.json" if name.endswith("_p") else "run_spec.json"), spec)
        (tmp_path / f"experiments/{name}/protocol.md").write_text("route test\n", encoding="utf-8")
    kernel = tmp_path / "kaggle"
    done = {"exit_code": 0, "paused": False, "complete": True}
    write(kernel / "run/status.json", {"status": {"a": done, "b": done}, "elapsed_s": 36})
    write(kernel / "_kernel_retrieval.json", {"kernel": "o/k", "version": 1, "files": []})
    ims = tmp_path / "ims"
    write(ims / "retrieval.json", {"observation": {"submission": {"training_job": "1.ccpbs1"}}})
    assert job.main(["--out", str(ims / "training"), "--steps", "40", "--step-seconds", "0.001", "--pause-after-seconds", "0.01"]) == 2  # paused, then resumed: elapsed_s adds both parts
    assert job.main(["--out", str(ims / "training"), "--steps", "40", "--step-seconds", "0.001"]) == 0
    assert json.loads((ims / "training/completion.json").read_text())["elapsed_s"] > 0.01
    run = lambda mod, *argv: (mod.main(list(argv) + ["--repo-root", str(tmp_path)]), json.loads(capsys.readouterr().out))  # noqa: E731
    for exp, mod, where in (("infra_cpu_test_p", pair, ["close", "--retrieved", str(kernel)]), ("infra_cpu_test_i", ims_close, ["--retrieved", str(ims)])):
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
    stale = json.loads((ims / "training/completion.json").read_text())
    stale.pop("elapsed_s")
    write(ims / "training/completion.json", stale)
    shutil.rmtree(tmp_path / "experiments/infra_cpu_test_i/rml_closure")
    code, out = run(ims_close, "--retrieved", str(ims), "--experiment", "experiments/infra_cpu_test_i", "--execute")
    assert code == 2 and "elapsed_s" in out["reason"]  # a run that predates the field is refused, not given an invented wall time
