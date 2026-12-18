# second local queue: waits for the first queue to end, then trains the smaller fronts
cd "$(dirname "$0")"
PY="D:/文档/molgap/.venv/Scripts/python.exe"
A=D:/molgap-artifacts/stage1-ceiling-push-20261211/local
export TGT_RSS_LIMIT_GB=9 TGT_VRAM_LIMIT_GB=7.4
until grep -q "n250k exit" "C:/Users/17449/AppData/Local/Temp/claude/19cfecd7d0cf9e67/704aa30e-cd00-4b3e-bdfe-a4e1fec0bc9b/tasks/bct79794w.output"; do sleep 60; done
for arm in half third; do
  "$PY" -X utf8 train.py --arm "$arm" --out "$A/$arm" > "$A/$arm.log" 2>&1
  echo "$arm exit $? $(date +%H:%M)"
done
