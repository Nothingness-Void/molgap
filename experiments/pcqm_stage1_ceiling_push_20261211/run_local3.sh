cd "$(dirname "$0")"
PY="D:/文档/molgap/.venv/Scripts/python.exe"
A=D:/molgap-artifacts/stage1-ceiling-push-20261211/local
export TGT_RSS_LIMIT_GB=9 TGT_VRAM_LIMIT_GB=7.4
for arm in half half_fine; do
  "$PY" -X utf8 train.py --arm "$arm" --out "$A/$arm" >> "$A/$arm.log" 2>&1
  echo "$arm exit $? $(date +%H:%M)"
done
