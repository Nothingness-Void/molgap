"""The local polar-H C1 of pcqm_c1_polar_lambda_500k_20261223 with denoising weight 0 instead of 0.1; same arguments.

  fast_run.py --compile -- c1_lambda0.py --seed 45|46 [--probe] [--wall-seconds N] --out DIR       exit 0 done, 2 paused
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pcqm_c1_polar_lambda_500k_20261223"))

import c1_local  # noqa: E402


def main(argv=None):
    c1_local.kaggle.LAMBDA_DENOISE = 0.0
    return c1_local.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
