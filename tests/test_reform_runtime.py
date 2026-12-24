"""A/B migration checks use generated files and independent child interpreters."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from molgap.local_runtime import launch_local

ROOT = Path(__file__).resolve().parents[1]


def test_two_workspaces_select_their_own_sources_not_inherited_editable(tmp_path,monkeypatch,capfd):
    roots=[]
    for name in ("a","b"):
        root=tmp_path/name;package=root/"src/molgap";package.mkdir(parents=True)
        (package/"__init__.py").write_text(f"MARKER={name!r}\n")
        (package/"probe.py").write_text("from molgap import MARKER\nprint(MARKER)\n")
        roots.append(root)
    monkeypatch.setenv("PYTHONPATH",str(roots[1]/"src"));monkeypatch.setenv("MOLGAP_LAUNCH_BANNER","1")
    for name,root in zip(("a","b"),roots):
        assert launch_local(root,"molgap.probe")==0
        output,logs=capfd.readouterr();assert output.strip()==name
        info=json.loads(logs.strip());assert Path(info["molgap_module"])==root/"src/molgap/__init__.py"
        assert info["package_identity"] is None
    assert "PYTHONPATH" in __import__('os').environ


@pytest.mark.parametrize("exit_code", [0, 7])
def test_child_scratch_is_cleaned_after_success_or_failure(tmp_path,capfd,exit_code):
    import os
    root=tmp_path/"checkout";package=root/"src/molgap";package.mkdir(parents=True)
    (package/"__init__.py").write_text("")
    (package/"probe.py").write_text(
        "import os, sys, tempfile\nfrom pathlib import Path\n"
        "scratch = Path(tempfile.gettempdir())\n"
        "assert all(Path(os.environ[key]) == scratch for key in ('TMP', 'TEMP', 'TMPDIR'))\n"
        "nested = Path(tempfile.mkdtemp())\n(nested / 'payload').write_bytes(b'temporary')\n"
        "print(scratch)\nsys.exit(int(sys.argv[1]))\n")
    before={key:os.environ.get(key) for key in ("TMP","TEMP","TMPDIR")}
    scratch=tmp_path/"external-scratch"
    retained=scratch/"existing-run"/"retained.bin"
    retained.parent.mkdir(parents=True);retained.write_bytes(b"existing artifact")
    assert launch_local(root,"molgap.probe",[exit_code],scratch_root=scratch)==exit_code
    output,_=capfd.readouterr()
    child_scratch=Path(output.strip())
    assert child_scratch.parent==scratch and not child_scratch.exists()
    assert retained.read_bytes()==b"existing artifact"
    assert list(scratch.iterdir())==[retained.parent]
    assert before=={key:os.environ.get(key) for key in before}


def test_platform_script_uses_selected_checkout_and_cannot_escape(tmp_path,capfd):
    root=tmp_path/"checkout";package=root/"src/molgap";package.mkdir(parents=True)
    (package/"__init__.py").write_text("MARKER='selected-platform-checkout'\n")
    entry=root/"platforms/local/probe.py";entry.parent.mkdir(parents=True)
    entry.write_text("from molgap import MARKER\nprint(MARKER)\n")
    assert launch_local(root,None,script="platforms/local/probe.py")==0
    assert capfd.readouterr().out.strip()=="selected-platform-checkout"
    (root/"experiments/e1").mkdir(parents=True);(root/"experiments/e1/probe.py").write_text("print(1)")
    assert launch_local(root,None,script="experiments/e1/probe.py")==0
    for script in ("../escape.py","src/molgap/__init__.py","platforms/local/probe.py/.."):
        with pytest.raises(ValueError):launch_local(root,None,script=script)
    with pytest.raises(ValueError):launch_local(root,"molgap.probe",script="platforms/local/probe.py")


import ast

_SUBPROCESS_RUNNERS = {"run", "Popen", "check_output", "check_call", "call"}


def _subprocess_calls():
    for top in ("src", "platforms"):
        for path in sorted((ROOT / top).rglob("*.py")):
            if {"archive", "_records"} & set(path.parts):
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _SUBPROCESS_RUNNERS
                        and isinstance(node.func.value, ast.Name) and node.func.value.id == "subprocess"):
                    yield path, node


def test_every_text_subprocess_call_names_utf8():
    """U1: a text-mode child read with the console code page garbles Chinese paths; name the codec."""
    bad = []
    for path, node in _subprocess_calls():
        words = {k.arg: k.value for k in node.keywords}
        text = words.get("text") or words.get("universal_newlines")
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
