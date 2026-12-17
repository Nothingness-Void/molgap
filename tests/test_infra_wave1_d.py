"""Wave 1 task D: encoding, seed, archived records, hand-queued gate layout, experiment index."""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_RUNNERS = {"run", "Popen", "check_output", "check_call", "call"}
# Wave 1 task C edits pair.py push; add encoding="utf-8" to the git call in stage_dir() when C merges, then drop this entry.
_DEFERRED = {"platforms/kaggle/pair.py"}


def _subprocess_calls():
    for top in ("src", "platforms"):
        for path in sorted((ROOT / top).rglob("*.py")):
            if "archive" in path.parts:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _RUNNERS
                        and isinstance(node.func.value, ast.Name) and node.func.value.id == "subprocess"):
                    yield path, node


def test_every_text_subprocess_call_names_utf8():
    """U1: a text-mode child read with the console code page garbles Chinese paths; name the codec."""
    bad = []
    for path, node in _subprocess_calls():
        words = {k.arg: k.value for k in node.keywords}
        text = words.get("text") or words.get("universal_newlines")
        if path.relative_to(ROOT).as_posix() in _DEFERRED:
            continue
        if text is not None and not (isinstance(text, ast.Constant) and text.value is False) and "encoding" not in words:
            bad.append(f"{path.relative_to(ROOT).as_posix()}:{node.lineno}")
    assert not bad, "text-mode subprocess calls without encoding=: " + ", ".join(bad)


def test_importing_molgap_puts_child_pythons_in_utf8_mode():
    """U1: `-I` children ignore the variable, but anything started from a molgap process inherits it."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONUTF8"}
    probe = "import os, sys; sys.path.insert(0, sys.argv[1]); import molgap; print(os.environ.get('PYTHONUTF8'))"
    done = subprocess.run([sys.executable, "-I", "-c", probe, str(ROOT / "src")], env=env, capture_output=True,
                          text=True, encoding="utf-8", errors="replace")
    assert done.stdout.strip() == "1", done.stdout + done.stderr


def test_bond_local_backbone_init_follows_the_experiment_seed():
    """U6: seed 42 is bit-identical to the old fixed backbone; any other seed now changes the init."""
    from types import SimpleNamespace
    from molgap.gptrans_bond_local import construct_family_model
    from molgap.gptrans_bond_pair_norm import construct_family_model as pair_norm
    from molgap.v4_runtime import state_dict_sha256
    digest = lambda build, seed: state_dict_sha256(build(SimpleNamespace(seed=seed), None).state_dict())  # noqa: E731
    old_seed42 = "a65034dae2d01d82eb0074eba8f2ee697d93ca259188ae45a4213e9041d1ed1b"  # the pinned hash of the old fixed backbone
    assert digest(construct_family_model, 42) == old_seed42
    assert digest(construct_family_model, 43) != old_seed42
    assert digest(construct_family_model, 43) == digest(construct_family_model, 43)
    assert digest(pair_norm, 43) != digest(pair_norm, 42)


def test_rml_git_helpers_decode_utf8_in_a_chinese_path(tmp_path, monkeypatch):
    """N1: git prints UTF-8; a console-code-page decode made the root and log text mojibake, so queries saw nothing."""
    from molgap.research_memory import cards
    from molgap.research_memory.cli import _root
    repo = tmp_path / "中文仓库"
    repo.mkdir()
    git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)  # noqa: E731
    git("init", "-q")
    git("-c", "user.name=t", "-c", "user.email=t@example.org", "commit", "-q", "--allow-empty", "-m", "研究记录")
    monkeypatch.chdir(repo)
    assert _root(None) == repo.resolve()
    assert cards._git(repo, "log", "-1", "--format=%s").strip() == "研究记录"


def test_archived_records_skip_artifact_checks_and_are_listed(tmp_path):
    """U11: an archived record's missing files are skipped and named; any other missing file still fails."""
    from molgap.research_memory.paths import resolve_repo_pointer, tolerate_archived_records, verify_bound_artifact
    from molgap.research_memory.portability import missing_locally_claimed_artifacts
    (tmp_path / "research_memory").mkdir()
    (tmp_path / "research_memory/archived_artifacts.json").write_text(json.dumps({"archived": ["experiments/old/"]}), encoding="utf-8")
    gone, other = "experiments/old/w.pt", "experiments/new/w.pt"
    claim = lambda loc: {"artifacts": [{"availability": "local", "locator": loc}]}  # noqa: E731
    records = {"evidence": [(tmp_path / "e.json", claim(gone)), (tmp_path / "f.json", claim(other))]}
    for check in (lambda p: resolve_repo_pointer(tmp_path, p), lambda p: verify_bound_artifact(tmp_path, p, "0" * 64)):
        with pytest.raises(ValueError):
            check(gone)  # never tolerated outside the check's own scope
    with tolerate_archived_records() as skipped:
        assert resolve_repo_pointer(tmp_path, gone) == (tmp_path / gone).resolve()
        verify_bound_artifact(tmp_path, gone, "0" * 64)
        for check in (lambda p: resolve_repo_pointer(tmp_path, p), lambda p: verify_bound_artifact(tmp_path, p, "0" * 64)):
            with pytest.raises(ValueError):
                check(other)  # not registered
        assert [m.split(": ")[1] for m in missing_locally_claimed_artifacts(tmp_path, records)] == [other]
    assert set(skipped) == {gone}


def test_gate_accepts_hand_queued_layout(tmp_path, monkeypatch):
    """U13: records in rml/rml_finalized and no train_config.json are a layout, not three false failures."""
    import importlib.util
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location("gate_u13", ROOT / "platforms/local/close_experiment_gate.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    exp = tmp_path / "experiments/q"
    (exp / "evidence").mkdir(parents=True)
    (exp / "rml/rml_finalized").mkdir(parents=True)
    (exp / "decision.md").write_text("decision\n", encoding="utf-8")
    (exp / "evidence/result.json").write_text("{}", encoding="utf-8")
    record = "experiments/q/rml/rml_finalized/trajectory.json"
    (tmp_path / record).write_text(json.dumps({"trajectory_id": "T-q"}), encoding="utf-8")
    index = tmp_path / "research_memory/derived/trajectory_index.json"
    index.parent.mkdir(parents=True)
    index.write_text(json.dumps({"trajectories": [{"trajectory_id": "T-q", "record_path": record}]}), encoding="utf-8")
    monkeypatch.setattr(gate, "run", lambda *a, **k: (0, ""))  # the frozen check itself is not under test
    args, meta = SimpleNamespace(verdict=None), gate.manual_layout(exp)
    assert meta["trajectory_id"] == "T-q"
    assert gate.gate_evidence(args, tmp_path, exp, meta)[0] == [] and gate.gate_rml(args, tmp_path, exp, meta)[0] == []
    index.write_text(json.dumps({"trajectories": []}), encoding="utf-8")  # an unindexed record is still a real failure
    assert gate.gate_rml(args, tmp_path, exp, meta)[0]
    (exp / "decision.md").unlink()
    assert gate.gate_evidence(args, tmp_path, exp, meta)[0] == ["decision.md"]


def test_reindex_lists_missing_experiments_and_is_idempotent(tmp_path, capsys):
    """W6: the index command names every unindexed folder once; a longer name is not hidden by a shorter indexed one."""
    from molgap import experiment_cli as cli
    for name, entry in (("pcqm_x", "README.md"), ("pcqm_x_long", "decision.md"), ("pcqm_b", "decision.md"), ("_hidden", "README.md"), ("empty", None)):
        (tmp_path / "experiments" / name).mkdir(parents=True)
        entry and (tmp_path / "experiments" / name / entry).write_text("x\n", encoding="utf-8")
    index = tmp_path / "experiments/README.md"
    index.write_text("# Experiments\n\n## Additional experiment records\n\n- [pcqm_x](pcqm_x/README.md)\n- [pcqm_z](pcqm_z/decision.md)\n\ntail text\n", encoding="utf-8")
    run = lambda *extra: (cli.main(["reindex", "--repo-root", str(tmp_path), *extra]), json.loads(capsys.readouterr().out))  # noqa: E731
    code, out = run()
    assert code == 0 and out["state"] == "DRY_RUN" and out["added"] == ["pcqm_b", "pcqm_x_long"] and "pcqm_b" not in index.read_text(encoding="utf-8")
    assert run("--execute")[1]["added"] == ["pcqm_b", "pcqm_x_long"]
    text = index.read_text(encoding="utf-8")
    assert text.index("(pcqm_b/") < text.index("(pcqm_x/") < text.index("(pcqm_x_long/") < text.index("(pcqm_z/") < text.index("tail text")
    assert run("--execute")[1]["added"] == [] and index.read_text(encoding="utf-8") == text
