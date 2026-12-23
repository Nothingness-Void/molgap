"""Shared guards for A0: thread limit, RAM watchdog, paths. Rows [0,500000) only."""
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "4"
from pathlib import Path
import psutil

HERE = Path(__file__).resolve().parent
EVID = HERE / "evidence"
EVID.mkdir(exist_ok=True)
RAW_CSV = "D:/molgap-data/ogb_pcqm4mv2_raw/extracted/pcqm4m-v2/raw/data.csv.gz"
SIDECAR = "D:/molgap-artifacts/dft_sidecar_500k_v3_20261121"
N_ROWS = 500_000          # training rows [0, 500000); dev rows are never read
SHARD_ROWS = 50_000
MIN_FREE_GB = 3.0


def ram_guard(where=""):
    free = psutil.virtual_memory().available / 2**30
    if free < MIN_FREE_GB:
        raise SystemExit(f"RAM watchdog: free {free:.2f} GB < {MIN_FREE_GB} GB at {where}")
    return free
