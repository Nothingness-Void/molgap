boundary=/lustre/home/users/sm2/chou
root="$boundary/molgap-tgt-m1-full-hreg-20261205"
test "$(realpath -e "$boundary")" = "$boundary"
test "$(pwd -P)" = "$root"
test "$(realpath -e "$root/code")" = "$root/code"
experiment="$root/code/experiments/pcqm_tgt_m1_full_hreg_ims_20261205"
python="$boundary/molgap/.venv/bin/python"
rb="$boundary/molgap-pcqm-route-b"
ogb="$boundary/molgap-k1-gpttrans-full/inputs/ogb-1.3.6.zip"
p1="$boundary/molgap-gptrans-p1-full-20261201"

check_input() {
    local resolved
    resolved="$(realpath -e "$1")" || return 1
    case "$resolved" in
        "$boundary"/*) ;;
        *) printf 'Input escapes IMS directory: %s\n' "$1" >&2; return 1 ;;
    esac
}

for input in "$experiment" "${python%/*}" "$rb/code/platforms/ims/pcqm_route_b/shims" \
             "$rb/vendor-cu126-torch271" "$ogb" "$p1/data/ogb-train-full/store/topology/train" "$p1/sidecar"; do
    check_input "$input"
done
export PYTHONPATH="$rb/code/platforms/ims/pcqm_route_b/shims:$rb/vendor-cu126-torch271:$ogb:$root/code/src:$root/code"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=42
export PYTHONDONTWRITEBYTECODE=1
