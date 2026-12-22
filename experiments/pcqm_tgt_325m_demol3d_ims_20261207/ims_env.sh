#!/bin/bash
set -euo pipefail
boundary=/lustre/home/users/sm2/chou
root="$boundary/molgap-tgt-325m-demol3d-20261207"
test "$(realpath -e "$boundary")" = "$boundary"
test "$(pwd -P)" = "$root"

owned_input() {
    local resolved
    resolved="$(realpath -e "$1")" || return 1
    if [[ "$resolved" != "$boundary/"* ]]; then
        printf 'Invalid IMS input path: %s\n' "$1" >&2
        return 1
    fi
    printf '%s\n' "$resolved"
}

owned_output() {
    local resolved
    resolved="$(realpath -m "$1")" || return 1
    if [[ "$resolved" != "$1" || "$resolved" != "$root/"* ]]; then
        printf 'Invalid IMS output path: %s\n' "$1" >&2
        return 1
    fi
    printf '%s\n' "$resolved"
}

experiment="$(owned_input "$root/code/experiments/pcqm_tgt_325m_demol3d_ims_20261207")"
source_root="$(owned_input "$root/code/src")"
python="$boundary/molgap/.venv/bin/python"
owned_input "${python%/*}" >/dev/null
rb="$boundary/molgap-pcqm-route-b"
shims="$(owned_input "$rb/code/platforms/ims/pcqm_route_b/shims")"
vendor="$(owned_input "$rb/vendor-cu126-torch271")"
ogb="$(owned_input "$boundary/molgap-k1-gpttrans-full/inputs/ogb-1.3.6.zip")"
parent="$boundary/molgap-tgt-325m-s3-20261207/inputs"
store_pt="$(owned_input "$parent/pcqm_325m_minustail_store.pt")"
manifest_json="$(owned_input "$parent/bundle_manifest.json")"
topology_dir="$boundary/molgap-gptrans-p1-full-20261201/data/ogb-train-full/store/topology/train"
m1_ckpt="$boundary/molgap-tgt-m1-full-hreg-20261205/output/final_ema.pt"
tmp="$(owned_output "$root/tmp")"
cache="$(owned_output "$root/cache")"
cuda_cache="$(owned_output "$root/cache/cuda")"
mkdir -p "$tmp" "$cache" "$cuda_cache"
export TMPDIR="$tmp" XDG_CACHE_HOME="$cache" CUDA_CACHE_PATH="$cuda_cache"
export PYTHONPATH="$shims:$vendor:$ogb:$source_root"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=42
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 MOLGAP_DEMOL3D_IMS=1
