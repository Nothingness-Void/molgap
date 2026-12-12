# After run_xtb.py finished rows [0,250000): align every 10K shard to graph order, then pack aux_labels_250000.npz.
cd "$(dirname "$0")"
PY="D:/文档/molgap/.venv/Scripts/python.exe"
A=D:/molgap-artifacts/electronic-aux-20261212/xtb
until [ -f $A/xtb_0240000.npz ]; do sleep 20; done
for s in $(seq 0 10000 240000); do
  k=$((s / 50000)); f=$(printf "%07d" $s)
  "$PY" -X utf8 align.py --xtb $A/xtb_$f.npz --sidecar D:/molgap-artifacts/dft_sidecar_500k_v3_20261121/shard_$(printf "%04d" $k).pt \
    --sidecar-first-row $((k * 50000)) --first-row $s --out $A/aligned_$f.npz
done
"$PY" -X utf8 aux_labels.py 250000
echo ALIGN_DONE
