cd "$(dirname "$0")"
PY="D:/文档/molgap/.venv/Scripts/python.exe"
A=D:/molgap-artifacts/stage1-ceiling-push-20261211/local
export TGT_RSS_LIMIT_GB=9 TGT_VRAM_LIMIT_GB=7.4 C1_MEMFRAC=0.6
FA=$A/n250k/base/final_ema.pt
FB=$A/foldB/base/final_ema.pt
if [ ! -f "$FB" ]; then
  ROWLO=250000 "$PY" -X utf8 train_fold.py --arm base --rows 500000 --out "$A/foldB" >> "$A/foldB.log" 2>&1
  echo "foldB exit $? $(date +%H:%M)"
fi
for spec in "crossfit:$FB" "control:$FA"; do
  name=${spec%%:*}; ck=${spec#*:}
  "$PY" -X utf8 c1_cf.py --front-ckpt "$ck" --out "$A/c1_$name" >> "$A/c1_$name.log" 2>&1
  echo "c1_$name exit $? $(date +%H:%M)"
done
