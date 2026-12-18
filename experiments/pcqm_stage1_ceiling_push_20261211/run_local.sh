# Local queue of protocol_addendum_2: one run at a time with the engine watchdog; resumes from per-pass checkpoints.
cd "$(dirname "$0")"
PY="D:/文档/molgap/.venv/Scripts/python.exe"
A=D:/molgap-artifacts/stage1-ceiling-push-20261211/local
export TGT_RSS_LIMIT_GB=9 TGT_VRAM_LIMIT_GB=7.4
for spec in "fine:fine:" "base:n100k:--rows 100000" "base:n250k:--rows 250000"; do
  IFS=: read -r arm name extra <<< "$spec"
  "$PY" -X utf8 train.py --arm "$arm" --out "$A/$name" $extra > "$A/$name.log" 2>&1
  code=$?
  echo "$name exit $code $(date +%H:%M)"
done
