#!/usr/bin/env bash
cd "$(dirname "$0")"
A=D:/molgap-artifacts/stage1-ceiling-push-20261211/local
Q=D:/molgap-artifacts/gpu_queue
until [[ -f "$A/c1_control/C1_exrbf_frozen/final_ema.pt" ]] && tail -n 1 "$A/c1_control.log" | grep -q '^GATE3_CLOUD .*}[[:space:]]*$'; do sleep 30; done
date +%FT%T > "$Q/control_done.flag"
until [[ -f "$Q/speed_done.flag" ]]; do sleep 30; done
exec bash run_cf_mirror.sh
