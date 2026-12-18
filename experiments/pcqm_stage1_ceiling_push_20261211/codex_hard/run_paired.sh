#!/usr/bin/env bash
set -euo pipefail

here=$(dirname -- "$0")
py=${PY:-D:/文档/molgap/.venv/Scripts/python.exe}
root=${ARTIFACTS:-D:/molgap-artifacts/stage1-ceiling-push-20261211}
slug=molgap-s1-ceiling-w2-seed43
front=${FINE42:-"$root/local/fine/fine/final_ema.pt"}
peer=${FINE43:-"$root/retrieved_w2/$slug/$slug/fine/final_ema.pt"}
ref=${SOUP_ERRORS:-"$root/scores/c1fine_soup.npy"}
out=${OUT:-"$root/local/codex_hard/paired_s42"}
final="$out/C1_exrbf_frozen/final_ema.pt"
score="$out/paired_k1.npz"

export TGT_RSS_LIMIT_GB=${TGT_RSS_LIMIT_GB:-9}
export TGT_VRAM_LIMIT_GB=${TGT_VRAM_LIMIT_GB:-7.4}
export C1_MEMFRAC=${C1_MEMFRAC:-0.6}

for path in "$front" "$peer" "$ref"; do
    [[ -s "$path" ]] || { printf 'Missing input %s\n' "$path" >&2; exit 1; }
done
[[ ! -e "$score" ]] || { printf 'Score already exists at %s\n' "$score" >&2; exit 1; }

inputs=()
if [[ -n ${BUNDLE:-} ]]; then
    inputs=(--bundle "$BUNDLE")
fi

"$py" -B -u -X utf8 "$here/c1_paired.py" "${inputs[@]}" \
    --fine-ckpt "$front" --peer-ckpt "$peer" --out "$out" --wall-seconds "${WALL_SECONDS:-0}"
[[ -s "$final" ]] || { printf 'Missing final EMA at %s\n' "$final" >&2; exit 1; }
"$py" -B -u -X utf8 "$here/score_paired.py" "${inputs[@]}" \
    --fine-ckpt "$front" --checkpoint "$final" --soup-errors "$ref" --out "$score"
[[ -s "$score" ]] || { printf 'Missing score at %s\n' "$score" >&2; exit 1; }
