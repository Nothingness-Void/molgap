# Wait until the GPU has been idle for 4 minutes (the other session's jobs finished), then: smoke -> train aux front (250K, 60 passes) -> score vs control.
cd "$(dirname "$0")"
PY="D:/文档/molgap/.venv/Scripts/python.exe"
A=D:/molgap-artifacts/electronic-aux-20261212
n=0
while [ $n -lt 4 ]; do
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  if [ "$u" -lt 1800 ]; then n=$((n+1)); else n=0; fi
  sleep 60
done
echo "GPU idle $(date)"
export TGT_RSS_LIMIT_GB=9 TGT_VRAM_LIMIT_GB=7.4
rm -rf $A/smoke
"$PY" -X utf8 aux_front.py --rows 10000 --dev-rows 500 --passes 2 --out $A/smoke > $A/smoke.log 2>&1 || { echo "SMOKE FAILED"; tail -5 $A/smoke.log; exit 1; }
echo "smoke ok $(date)"; rm -rf $A/smoke
"$PY" -X utf8 aux_front.py --rows 250000 --out $A/aux250k > $A/aux250k.log 2>&1 || { echo "TRAIN FAILED"; tail -5 $A/aux250k.log; exit 1; }
echo "train done $(date)"
"$PY" -X utf8 score_front.py --ckpt control=D:/molgap-artifacts/stage1-ceiling-push-20261211/local/n250k/base/final_ema.pt --ckpt aux=$A/aux250k/aux/final_ema.pt > $A/score_front.log 2>&1
echo "SCORED $(date)"; tail -12 $A/score_front.log
