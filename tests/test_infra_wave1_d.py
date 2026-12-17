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
