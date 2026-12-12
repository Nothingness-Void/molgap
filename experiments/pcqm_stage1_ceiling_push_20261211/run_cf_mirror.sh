#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY="D:/文档/molgap/.venv/Scripts/python.exe"
A=D:/molgap-artifacts/stage1-ceiling-push-20261211/local
export TGT_RSS_LIMIT_GB=9 TGT_VRAM_LIMIT_GB=7.4 C1_MEMFRAC=0.6
FA=$A/n250k/base/final_ema.pt
FB=$A/foldB/base/final_ema.pt
FINAL=C1_exrbf_frozen/final_ema.pt

fail() {
  printf 'FAILED (exit %s) %s\n' "$1" "$2" >&2
  exit "$1"
}

deadline=$((SECONDS + 6 * 3600))
until [[ -f "$A/c1_control/$FINAL" && -f "$A/c1_control.log" ]] &&
      tail -n 1 "$A/c1_control.log" | grep -q '^GATE3_CLOUD .*}[[:space:]]*$'; do
  remaining=$((deadline - SECONDS))
  (( remaining > 0 )) || fail 1 "Timed out waiting for c1_control after 6 hours"
  sleep "$((remaining < 60 ? remaining : 60))"
done

[[ -f "$FA" ]] || fail 1 "Missing front A: $FA"
[[ -f "$FB" ]] || fail 1 "Missing front B: $FB"
"$PY" -X utf8 - "$FB" <<'PY' || fail "$?" "Front B fold metadata check"
import json
import sys
from pathlib import Path

path = Path(sys.argv[1]).with_name("fold_meta.json")
if not path.exists():
    with path.open("x", encoding="utf-8") as stream:
        json.dump(dict(rows_lo=250000, rows_hi=500000, seed=42, arm="base", source="run_cf.sh"), stream)
meta = json.loads(path.read_text(encoding="utf-8"))
if (meta["rows_lo"], meta["rows_hi"]) != (250000, 500000):
    raise SystemExit(f"Wrong front B interval in {path}: {meta}")
PY

run_arm() {
  local name=c1_$1 front=$2
  local log="$A/$name.log"
  "$PY" -X utf8 c1_cf2.py --front-ckpt "$front" --out "$A/$name" \
    --rows-lo 250000 --rows 250000 --passes 40 --norm-rows-only >> "$log" 2>&1 ||
    fail "$?" "$name, see $log"
  [[ -f "$A/$name/$FINAL" ]] || fail 1 "$name missing final checkpoint, see $log"
  printf '%s complete\n' "$name"
}

run_arm mirror_crossfit "$FA"
run_arm mirror_control "$FB"
