boundary=/lustre/home/users/sm2/chou
root="$boundary/molgap-tgt-325m-s3-20261207"
test "$(realpath -e "$boundary")" = "$boundary"
test "$(pwd -P)" = "$root"
test "$(realpath -e "$root/code")" = "$root/code"
experiment="$root/code/experiments/pcqm_tgt_325m_s2s3_colab_20261207"
python="$boundary/molgap/.venv/bin/python"
rb="$boundary/molgap-pcqm-route-b"
ogb="$boundary/molgap-k1-gpttrans-full/inputs/ogb-1.3.6.zip"
m1_ckpt="$boundary/molgap-tgt-m1-full-hreg-20261205/output/final_ema.pt"
m2_ckpt="$root/inputs/stage2_final_ema.pt"
store_pt="$root/inputs/pcqm_325m_minustail_store.pt"
manifest_json="$root/inputs/bundle_manifest.json"

check_input() {
    local resolved
    resolved="$(realpath -e "$1")" || return 1
    case "$resolved" in
        "$boundary"/*) ;;
        *) printf 'Input escapes IMS directory: %s\n' "$1" >&2; return 1 ;;
    esac
}

for input in "$experiment" "${python%/*}" "$rb/code/platforms/ims/pcqm_route_b/shims" \
             "$rb/vendor-cu126-torch271" "$ogb" "$m1_ckpt" "$m2_ckpt" "$store_pt" "$manifest_json"; do
    check_input "$input"
done
export PYTHONPATH="$rb/code/platforms/ims/pcqm_route_b/shims:$rb/vendor-cu126-torch271:$ogb:$root/code"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=42
export PYTHONDONTWRITEBYTECODE=1
