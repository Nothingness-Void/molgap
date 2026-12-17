"""Add a top-level "submit" {owner, slug, pair} to each Kaggle experiment config that lacks one (U3).

Only format-type configs (no contract, no schema_version) with profile.platform "kaggle" are touched, and only by appending that key:
the new text must parse to the old object plus "submit", in the same key order, or the script stops. Layout, indent and newline style stay.
owner/slug come from kaggle.kernel, else authority.account plus logical_run_id (what the adapter derives anyway); no guess beyond that.
Default prints the diffs and a summary and writes nothing; --apply writes the files."""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "platforms/kaggle"))
from lanes import ID, stated_ids  # noqa: E402


def plan(spec: dict, name: str):
    """(submit dict, source) or (None, reason)."""
    owner, slug = stated_ids(spec)
    source = "kaggle.kernel"
    if not (owner and slug):
        owner, slug, source = (spec.get("authority") or {}).get("account"), spec.get("logical_run_id"), "authority.account + logical_run_id"
    for label, value in (("owner", owner), ("slug", slug)):
        if not isinstance(value, str) or not ID.fullmatch(value):
            return None, f"{label} {value!r} missing or not a Kaggle id (6-50 of A-Za-z0-9_-)"
    return {"owner": owner, "slug": slug, "pair": f"experiments/{name}/pair.json"}, source


def append_key(text: str, submit: dict) -> str:
    m = re.match(r"\{(\r?\n)([ \t]+)\"", text)
    end = text.rstrip()
    if end.endswith("}") and re.match(r'\{"', text) and "\n" not in end:  # a one-line file stays one line
        return f'{end[:-1]},"submit":{json.dumps(submit, separators=(",", ":"))}}}' + text[len(end):]
    if not m or not end.endswith("}"):
        raise ValueError("unrecognised layout (not an indented JSON object)")
    nl, ind = m.group(1), m.group(2)
    fields = f",{nl}".join(f'{ind}{ind}"{k}": {json.dumps(v)}' for k, v in submit.items())
    return f'{end[:-1].rstrip()},{nl}{ind}"submit": {{{nl}{fields}{nl}{ind}}}{nl}}}' + text[len(end):]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-root", type=Path, default=ROOT)
    ap.add_argument("--apply", action="store_true", help="write the files (default: only print)")
    args = ap.parse_args(argv)
    done, skipped, untouched = [], [], 0
    for path in sorted((args.repo_root / "experiments").glob("*/experiment.json")):
        raw = path.read_bytes().decode("utf-8")
        old = json.loads(raw)
        if not (isinstance(old.get("format"), str) and "contract" not in old and "schema_version" not in old
                and (old.get("profile") or {}).get("platform") == "kaggle") or "submit" in old:
            untouched += 1
            continue
        name = path.parent.name
        submit, source = plan(old, name)
        if submit is None:
            skipped.append((name, source))
            continue
        try:
            new = append_key(raw, submit)
        except ValueError as exc:
            skipped.append((name, str(exc)))
            continue
        parsed = json.loads(new)
        assert list(parsed) == [*old, "submit"] and {k: v for k, v in parsed.items() if k != "submit"} == old, f"{name}: more than the submit key changed"
        assert parsed["submit"] == submit, f"{name}: submit field differs"
        print(f"== {name}  (owner/slug from {source})")
        sys.stdout.writelines(ln[:160] + ("...\n" if len(ln) > 160 else "") for ln in difflib.unified_diff(raw.splitlines(True), new.splitlines(True), "old", "new", n=1))
        print()
        done.append((name, source))
        if args.apply:
            path.write_bytes(new.encode("utf-8"))
    by_source = {s: sum(1 for _, x in done if x == s) for s in {x for _, x in done}}
    print(f"{'APPLIED' if args.apply else 'DRY RUN (nothing written)'}: {len(done)} to change {by_source}, {len(skipped)} skipped, {untouched} not applicable")
    for name, why in skipped:
        print(f"  skipped {name}: {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
