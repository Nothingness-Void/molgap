boundary=/lustre/home/users/sm2/chou
root="$boundary/molgap-gptrans-p1-full-20261201"
test "$(pwd -P)" = "$root"
experiment="$root/code/experiments/pcqm_gptrans_p1_full_20261201"
python="$boundary/molgap/.venv/bin/python"
rb="$boundary/molgap-pcqm-route-b"
ogb="$boundary/molgap-k1-gpttrans-full/inputs/ogb-1.3.6.zip"
export PYTHONPATH="$rb/code/platforms/ims/pcqm_route_b/shims:$rb/vendor-cu126-torch271:$ogb:$root/code/src:$root/code"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=42
