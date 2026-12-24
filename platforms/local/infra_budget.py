"""Report infrastructure size against docs/operations/INFRA_BUDGET.json.

Going past a limit only warns: the exit code is always 0 and the printed counts are the measurements.
Test limits are exact; the others have 3% headroom. total_py_lines leaves tests out.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HEADROOM = 1.03
TEST_KEYS = ("test_files", "test_functions", "active_test_lines", "test_files_mentioning_hash", "kaggle_test_lines")
BUDGET = ROOT / "docs/operations/INFRA_BUDGET.json"
VERSION = re.compile(r"molgap-[a-z0-9-]+-v[0-9]+")


def read(path):
    return path.read_text(encoding="utf-8", errors="replace")


def metrics():
    src = sorted((ROOT / "src/molgap").rglob("*.py"))
    docs = sorted((ROOT / "docs/operations").glob("*.md"))
    tests = sorted((ROOT / "tests").rglob("*.py"))
    platforms = [p for p in (ROOT / "platforms").rglob("*.py") if "_records" not in p.parts]
    kaggle_docs = [ROOT / "platforms/kaggle/README.md", ROOT / "skills/kaggle-molgap-workloads/SKILL.md"]
    texts = {path: read(path) for path in src}
    lines = lambda paths: sum(len(read(p).splitlines()) for p in paths)
    archive = (ROOT / "archive").rglob("*.py")
    scripts = (ROOT / "scripts").rglob("*.py")
    src_lines = sum(len(t.splitlines()) for t in texts.values())
    platforms_lines = lines(platforms)
    test_lines = lines(tests)
    archive_lines = lines(archive)
    return {
        "src_py_files": len(src),
        "src_py_lines": src_lines,
        "research_memory_lines": sum(len(t.splitlines()) for p, t in texts.items()
                                     if "research_memory" in p.relative_to(ROOT / "src/molgap").parts[:1]),
        "src_hashlib_files": sum("hashlib" in t for t in texts.values()),
        "gitattributes_text_rules": sum("-text" in l for l in read(ROOT / ".gitattributes").splitlines()),
        "test_files": len(tests),
        "test_functions": sum(len(re.findall(r"^\s*(?:async )?def test_", read(p), re.MULTILINE)) for p in tests),
        "test_files_mentioning_hash": sum(bool(re.search("sha256|hashlib", read(p))) for p in tests),
        "format_version_strings": len(set(VERSION.findall("\n".join(texts.values())))),
        "docs_operations_files": len(docs),
        "docs_operations_lines": lines(docs),
        "platforms_py_lines": platforms_lines,
        "core_plus_platforms_lines": src_lines + platforms_lines,
        "active_test_lines": test_lines,
        "archive_py_lines": archive_lines,
        "total_py_lines": src_lines + platforms_lines + archive_lines + lines(scripts),
        "kaggle_doc_lines": lines(p for p in kaggle_docs if p.is_file()),
        "kaggle_test_lines": lines(sorted((ROOT / "tests").glob("test_kaggle_*.py"))),
    }


def main():
    import argparse
    argparse.ArgumentParser(description="Print measured infra counts against docs/operations/INFRA_BUDGET.json. Warns past a limit (3% headroom except test limits); always exit 0.").parse_args()
    now = metrics()
    limits = json.loads(read(BUDGET))["limits"]
    over = {k: (v, limits[k]) for k, v in now.items() if k in limits and v > int(limits[k] * (1 if k in TEST_KEYS else HEADROOM))}
    for key, value in now.items():
        print(f"{key:30} {value:>8} / {limits.get(key, '-')}")
    for key, (value, limit) in over.items():
        print(f"OVER BUDGET: {key} {value} > {limit}{'' if key in TEST_KEYS else ' plus 3% headroom'} (warning only)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
