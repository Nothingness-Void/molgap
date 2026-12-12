# Train the aux front (250K rows, 60 passes), then score against the control. GPU must have been checked idle by the caller.
cd "$(dirname "$0")"
PY="D:/文档/molgap/.venv/Scripts/python.exe"
A=D:/molgap-artifacts/electronic-aux-20261212
export TGT_RSS_LIMIT_GB=9 TGT_VRAM_LIMIT_GB=7.4
"$PY" -X utf8 aux_front.py --rows 250000 --out $A/aux250k > $A/aux250k.log 2>&1 || { echo "TRAIN FAILED"; tail -5 $A/aux250k.log; exit 1; }
echo "train done $(date)"
"$PY" -X utf8 score_front.py --ckpt control=D:/molgap-artifacts/stage1-ceiling-push-20261211/local/n250k/base/final_ema.pt --ckpt aux=$A/aux250k/aux/final_ema.pt > $A/score_front.log 2>&1
echo "SCORED $(date)"; tail -12 $A/score_front.log
