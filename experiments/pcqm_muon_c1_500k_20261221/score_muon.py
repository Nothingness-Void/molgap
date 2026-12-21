"""Scores the Muon arm (seed 42) against the matched s42 control with the interpolated-distance scorer, then applies protocol.md.

  score_muon.py      (CPU; reads D:/molgap-artifacts/muon-c1-20261221/s42 and the s42 control, writes result.json)

Same metric, rows, paired bootstrap and band report as score_interp.py. One seed: delta <= -1.0 meV is POSITIVE_BELOW_GATE_ONE_SEED
(never a PASS), anything above is NULL.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pcqm_interp_train_500k_20261221"))
import score_interp as base  # noqa: E402

base.ARM = Path("D:/molgap-artifacts/muon-c1-20261221")
sys.argv[1:] = ["--seeds", "42", "--out", str(HERE / "result.json")]
base.main()
out = json.loads((HERE / "result.json").read_text(encoding="utf-8"))
out["outcome"] = "POSITIVE_BELOW_GATE_ONE_SEED" if out["seeds"]["42"]["delta_meV"] <= base.STOP_DELTA else "NULL"
out["note"] = "one seed only: no PASS is possible; a second seed would be needed" if out["outcome"] != "NULL" else "s42 delta above -1.0 meV"
(HERE / "result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(out["outcome"])
