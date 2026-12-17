"""Run the submit acceptance matrix (pytest -m acceptance) and write a platform x experiment table.

  python scripts/acceptance_matrix.py [--out D:/molgap-artifacts/infra_reform/matrix.md]

PASS = the cell passed; FAIL = it fails today (xfail, reason names the pitfall); XPASS = a strict xfail now passes, so remove its marker;
ERROR = the harness broke (not a product verdict). Exit 0 unless a cell is ERROR or XPASS."""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def run(junit: Path) -> None:
    subprocess.run([sys.executable, "-m", "pytest", "tests/acceptance/test_matrix.py", "-m", "acceptance", "-q", "-p", "no:cacheprovider",
                    f"--junitxml={junit}", "-o", "junit_family=xunit2"], cwd=REPO, check=False)


def rows(junit: Path) -> list[tuple[str, str, str, str, str]]:
    from tests.acceptance.test_matrix import CELLS
    meta = {c[0]: c for c in CELLS}
    out = []
    for case in ET.parse(junit).getroot().iter("testcase"):
        cid = re.search(r"\[(.+)\]", case.get("name", ""))
        cell = meta.get(cid.group(1)) if cid else None
        if cell is None:
            continue
        skipped, failure, error = case.find("skipped"), case.find("failure"), case.find("error")
        if skipped is not None and skipped.get("type") == "pytest.xfail":
            status, why = "FAIL", skipped.get("message", "")
        elif failure is not None:
            status, why = "XPASS" if "XPASS(strict)" in (failure.get("message") or "") else "ERROR", (failure.get("message") or "")[:160]
        elif error is not None:
            status, why = "ERROR", (error.get("message") or "")[:160]
        else:
            status, why = "PASS", ""
        out.append((cell[1], cell[2], cell[0], status, why.replace("|", "/")))
    return sorted(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("D:/molgap-artifacts/infra_reform/matrix.md"))
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    junit = args.out.with_suffix(".junit.xml")
    run(junit)
    table = rows(junit)
    lines = ["# Submit acceptance matrix", "", "Entry: `platforms/local/run.py -- submit --experiment experiments/<q> --dry-run`, one real finished config per cell.", "",
             "| platform | experiment | cell | result | reason |", "|---|---|---|---|---|"]
    lines += [f"| {p} | {e} | {c} | {s} | {w} |" for p, e, c, s, w in table]
    n = {s: sum(1 for r in table if r[3] == s) for s in ("PASS", "FAIL", "XPASS", "ERROR")}
    lines += ["", "Totals: " + ", ".join(f"{k} {v}" for k, v in n.items())]
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 1 if n["ERROR"] or n["XPASS"] or not table else 0


if __name__ == "__main__":
    raise SystemExit(main())
