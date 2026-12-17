from __future__ import annotations

import ast
import functools
import importlib.util
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from conftest import CLI_MODULES
from molgap.constants import REPO_ROOT

ACTIVE_ROOTS = ("production", "experiments", "platforms")
EXCLUDED_PARTS = {
    "history",       # frozen phase 1-7 reproduction
    "_closed",       # settled experiments
    "_retired",      # replaced production evidence
    "_records",      # downloaded remote payloads
    "_staging",      # generated source snapshots, not active implementation
    "packages",      # generated Kaggle copies, not source entrypoints
    "bundle",        # frozen remote wheel/notebook payloads
    "__pycache__",
}
ROOT_POINTER = re.compile(
    r"`((?:(?:production|experiments|platforms|models|src|tests|data)/[^`\n]+)"
    r"|(?:AGENTS|CURRENT_STATE|ROADMAP|TRACKS|ARCHITECTURE|NAMING|README)\.md)`"
)
MARKDOWN_LINK = re.compile(r"(?<!!)\[[^\]]+\]\(([^)\n]+)\)")
REPO_POINTER_ROOTS = {
    "data",
    "experiments",
    "models",
    "platforms",
    "production",
    "src",
    "tests",
}
REPO_CONTROL_DOCS = {
    "AGENTS.md",
    "ARCHITECTURE.md",
    "CURRENT_STATE.md",
    "NAMING.md",
    "README.md",
    "ROADMAP.md",
    "TRACKS.md",
}
TOP_LEVEL_POINTER_DOCS = (
    "AGENTS.md",
    "CURRENT_STATE.md",
    "ROADMAP.md",
    "TRACKS.md",
    "ARCHITECTURE.md",
    "NAMING.md",
    "README.md",
    "experiments/README.md",
    "production/README.md",
    "platforms/README.md",
)

SLOT_DIR = "experiments/pcqm_k1_slot_readout_diagnostic"


def experiment_is_indexed(index: str, experiment: Path) -> bool:
    if f"`{experiment.name}/`" in index:
        return True
    owner = REPO_ROOT / "experiments/README.md"
    return any(
        target is not None and target.resolve().is_relative_to(experiment.resolve())
        for target in (resolve_doc_pointer(owner, p) for p in MARKDOWN_LINK.findall(index))
    )


def has_main_guard(source: str) -> bool:
    for node in ast.parse(source).body:
        if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
            continue
        test = node.test
        if len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq):
            continue
        left, right = test.left, test.comparators[0]
        if isinstance(right, ast.Name):
            left, right = right, left
        if (isinstance(left, ast.Name) and left.id == "__name__"
                and isinstance(right, ast.Constant) and right.value == "__main__"):
            return True
    return False


def active_python_files() -> list[Path]:
    files: list[Path] = []
    for root in ACTIVE_ROOTS:
        # Prune excluded directories instead of listing their thousands of files.
        for directory, dirnames, filenames in os.walk(REPO_ROOT / root):
            dirnames[:] = [name for name in dirnames if name not in EXCLUDED_PARTS]
            files.extend(Path(directory, name) for name in filenames if name.endswith(".py"))
    return sorted(files)


def argparse_clis() -> list[Path]:
    return [
        path
        for path in active_python_files()
        if "parse_args(" in path.read_text(encoding="utf-8", errors="ignore")  # a file that only names argparse is a library
    ]


def _has_active_file(path: Path) -> bool:
    for _, dirnames, filenames in os.walk(path):
        dirnames[:] = [name for name in dirnames if name not in EXCLUDED_PARTS]
        if any(name not in EXCLUDED_PARTS for name in filenames):
            return True
    return False


@functools.cache
def active_experiment_dirs() -> list[Path]:
    return sorted(
        path
        for path in (REPO_ROOT / "experiments").iterdir()
        if path.is_dir() and not path.name.startswith("_")
        # Import caches can remain after a tracked experiment is moved.
        and _has_active_file(path)
    )


def resolve_doc_pointer(document: Path, raw_pointer: str) -> Path | None:
    pointer = raw_pointer.split("#", maxsplit=1)[0]
    if any(token in pointer for token in ("*", "<", ">")):
        return None
    normalized = pointer.replace("\\", "/")
    first = normalized.split("/", maxsplit=1)[0]
    if first in REPO_POINTER_ROOTS or normalized in REPO_CONTROL_DOCS:
        return REPO_ROOT / normalized
    return document.parent / normalized


def test_active_experiments_have_indexed_entrypoints() -> None:
    missing = [
        path.name
        for path in active_experiment_dirs()
        if not any((path / name).is_file() for name in ("README.md", "protocol.md"))
    ]
    assert not missing, "active experiments missing an entrypoint:\n" + "\n".join(missing)
    index = (REPO_ROOT / "experiments/README.md").read_text(encoding="utf-8")
    unindexed = [path.name for path in active_experiment_dirs() if not experiment_is_indexed(index, path)]
    assert not unindexed, "experiments missing from index:\n" + "\n".join(unindexed)


def test_top_level_document_pointers_exist() -> None:
    failures: list[str] = []
    for relative in TOP_LEVEL_POINTER_DOCS:
        document = REPO_ROOT / relative
        text = document.read_text(encoding="utf-8", errors="ignore")
        for match in ROOT_POINTER.finditer(text):
            pointer = match.group(1).split("#", maxsplit=1)[0].rstrip("/")
            if any(token in pointer for token in ("*", "<", ">")):
                continue
            parts = Path(pointer).parts
            if (len(parts) > 1 and parts[0] == "platforms"
                    and parts[1] in {"ims", "kaggle"}
                    and not (REPO_ROOT / "platforms" / parts[1]).is_dir()):
                continue
            if not (REPO_ROOT / pointer).exists():
                failures.append(f"{relative}: {match.group(1)}")
    assert not failures, "missing top-level document pointers:\n" + "\n".join(failures)


def test_cli_aliases_are_complete_and_importable() -> None:
    # Aliases are loaded lazily. Detect a moved entry before its caller imports it.
    for alias, relative in CLI_MODULES.items():
        path = REPO_ROOT / relative
        assert path.is_file(), f"{alias} points to missing CLI: {relative}"
        spec = importlib.util.spec_from_file_location(f"probe_{alias}", path)
        assert spec is not None and spec.loader is not None


def test_argparse_clis_have_a_guarded_entrypoint() -> None:
    # Parsers may be constructed inline inside main(), so only require a guarded
    # entrypoint here. Representative subprocess tests below prove --help.
    failures: list[str] = []
    for path in argparse_clis():
        source = path.read_text(encoding="utf-8", errors="ignore")
        if not has_main_guard(source):
            failures.append(str(path.relative_to(REPO_ROOT)))
    assert not failures, "argparse CLIs missing main guard:\n" + "\n".join(failures)


@pytest.mark.parametrize("source, expected", (
    ("if __name__=='__main__': main()", True),
    ('if "__main__" == __name__: main()', True),
    ('# if __name__ == "__main__": main()', False),
    ('text = "__name__ == __main__"', False),
    ('if __name__ != "__main__": main()', False),
))
def test_main_guard_check_is_syntax_aware(source, expected):
    assert has_main_guard(source) is expected


def test_experiment_index_accepts_markdown_links_without_prefix_collisions():
    experiment = REPO_ROOT / SLOT_DIR
    assert experiment_is_indexed("[entry](pcqm_k1_slot_readout_diagnostic/README.md)", experiment)
    assert not experiment_is_indexed("[entry](pcqm_k1_slot_readout_diagnostic_other/README.md)", experiment)
    assert not experiment_is_indexed("[entry](pcqm_k1_slot_readout_diagnostic/../other/README.md)", experiment)


CLI_HELP_SCRIPTS = (
        "production/03_train/scripts/training/train_encoder.py",
        "production/04_evaluate/scripts/evaluation/build_model_report_table.py",
        "production/04_evaluate/scripts/evaluation/benchmark_routed_v4_latency.py",
        "production/04_evaluate/scripts/evaluation/benchmark_repaired_2m_latency.py",
        "production/04_evaluate/scripts/evaluation/smoke_test_repaired_2m_inference.py",
        "production/04_evaluate/scripts/evaluation/verify_repaired_2m_public_inference.py",
        "production/04_evaluate/scripts/evaluation/compare_dft_vs_ml_cost.py",
        "production/04_evaluate/scripts/evaluation/benchmark_experimental_values.py",
        "production/04_evaluate/scripts/evaluation/build_presentation_evidence.py",
        "production/07_database/scripts/build_database.py",
)


@pytest.fixture(scope="module")
def cli_help_results():
    """Start every --help process in parallel once; each parametrized test reads its own result."""
    def run(relative):
        try:
            return subprocess.run([sys.executable, str(REPO_ROOT / relative), "--help"], cwd=REPO_ROOT,
                                  text=True, capture_output=True, timeout=30, check=False)
        except subprocess.TimeoutExpired as exc:  # fails only this script's test
            return exc
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip(CLI_HELP_SCRIPTS, pool.map(run, CLI_HELP_SCRIPTS)))


@pytest.mark.parametrize("relative", CLI_HELP_SCRIPTS)
def test_representative_cli_help(relative: str, cli_help_results) -> None:
    result = cli_help_results[relative]
    if isinstance(result, subprocess.TimeoutExpired):
        pytest.fail(str(result))
    assert result.returncode == 0, f"{relative}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "usage:" in result.stdout.lower()


def test_src_molgap_ast_never_imports_platforms_or_experiments() -> None:
    import ast
    violations: list[str] = []
    for path in sorted((REPO_ROOT / "src/molgap").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".", 1)[0] in {"platforms", "experiments"}:
                        violations.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if node.module.split(".", 1)[0] in {"platforms", "experiments"}:
                    violations.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}: from {node.module}")
    assert not violations, "src/molgap must not import platforms/ or experiments/:\n" + "\n".join(violations)


def test_src_molgap_family_ratchet_and_zero_orchestration_literals() -> None:
    family_re = re.compile(r"\b(gptrans|demol|tgt|sswl|ppgn|grit|cutlass|k1)\b")
    task_re = re.compile(r"\b(pcqm|homo|lumo|gap)\b|pcqm4mv2")
    total_lines = 0
    for path in sorted((REPO_ROOT / "src/molgap").rglob("*.py")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        fam_hits = sum(1 for ln in lines if family_re.search(ln))
        total_lines += fam_hits
        if rel in {
            "src/molgap/experiment_cli.py",
            "src/molgap/experiment_spec.py",
            "src/molgap/research_memory/roles.py",
            "src/molgap/common/spec.py",
        }:
            assert fam_hits == 0, f"{rel} must have 0 family-name hits (got {fam_hits})"
        if rel in {
            "src/molgap/experiment_cli.py",
            "src/molgap/experiment_spec.py",
            "src/molgap/research_memory/roles.py",
        }:
            task_hits = sum(1 for ln in lines if task_re.search(ln))
            assert task_hits == 0, f"{rel} must have 0 task-literal hits (got {task_hits})"
    assert total_lines <= 40, f"family-name ratchet exceeded: {total_lines} > 40"
