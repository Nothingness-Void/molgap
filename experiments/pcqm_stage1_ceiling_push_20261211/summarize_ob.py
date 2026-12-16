"""One line per generator arm from results/obabel_repro_*.json."""
import json
from pathlib import Path

for path in sorted((Path(__file__).parent / "results").glob("obabel_repro_*.json")):
    r = json.loads(path.read_text(encoding="utf-8"))
    for name, v in r.items():
        if isinstance(v, dict) and "random_rot" in v:
            a, b = v["t3_sp3sp3"], v["random_rot"]
            print(f"{r.get('openbabel', 'wheel-3.1.0'):6s} {name:12s} t3 {a['ob_hit']:.3f} (m1 {a['m1_hit']:.3f}) | "
                  f"rot {b['ob_hit']:.3f} (m1 {b['m1_hit']:.3f}) diff {b['ob_minus_m1']:+.3f} "
                  f"[{b['ob_minus_m1_ci95'][0]:+.3f},{b['ob_minus_m1_ci95'][1]:+.3f}] best-automorphism {b['ob_best_hit']:.3f} "
                  f"| all-pair MAE {v['all_pair_mae_ob_first_mapping']:.3f} | failed {sum(v['failures'].values())}")
