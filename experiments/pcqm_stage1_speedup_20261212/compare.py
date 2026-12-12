"""After a window: weight / loss comparisons between run pairs. Reports max abs diff, worst per-tensor relative diff, bitwise flag.

  compare.py            reads D:/molgap-artifacts/stage1-speedup-20261212/*/final_ema.pt (front: <job>/run/, C1: <job>/C1_exrbf_frozen/)
"""
import json
from pathlib import Path

import torch

OUT = Path("D:/molgap-artifacts/stage1-speedup-20261212")
PAIRS = [("F_orig", "F_orig_2", "noise floor, nondeterministic front"), ("F_orig", "F_cache", "front cache vs orig"),
         ("F_orig", "F_graph", "front graph vs orig"), ("F_orig_2", "F_graph", "front graph vs 2nd orig"),
         ("Fd_orig_1", "Fd_orig_2", "deterministic repeat (must be bitwise or all bitwise claims are void)"),
         ("Fd_orig_1", "Fd_cache", "deterministic front cache vs orig"), ("Fd_orig_1", "Fd_graph", "deterministic front graph vs orig"),
         ("C_orig", "C_orig_2", "noise floor, nondeterministic C1"), ("C_orig", "C_cache", "C1 cache vs orig"),
         ("Cd_orig", "Cd_orig_2", "deterministic C1 repeat (must be bitwise or all bitwise claims are void)"),
         ("Cd_orig", "Cd_cache", "deterministic C1 cache vs orig"), ("Cd_cache", "Cd_cache_eval3", "deterministic C1 eval-every 3 vs 1")]


def weights(job):
    for sub in ("run", "C1_exrbf_frozen"):
        path = OUT / job / sub / "final_ema.pt"
        if path.exists():
            return torch.load(path, map_location="cpu", weights_only=False)["model"]
    return None


def compare(a, b):
    worst_abs = worst_rel = 0.0
    equal = True
    for key, left in a.items():
        if not left.is_floating_point():
            continue
        diff = (left - b[key]).abs().max().item()
        equal &= diff == 0.0
        worst_abs = max(worst_abs, diff)
        worst_rel = max(worst_rel, diff / max(left.abs().max().item(), 1e-12))
    return dict(bitwise=equal, max_abs=worst_abs, worst_tensor_rel=worst_rel)


results = json.loads((OUT / "results.json").read_text())["runs"] if (OUT / "results.json").exists() else {}
report = {}
for left, right, why in PAIRS:
    wa, wb = weights(left), weights(right)
    entry = dict(why=why)
    if wa is not None and wb is not None:
        entry["weights"] = compare(wa, wb)
    pa, pb = results.get(left, {}).get("probe"), results.get(right, {}).get("probe")
    if pa and pb:
        entry["first8_losses_max_abs"] = max(abs(x - y) for x, y in zip(pa["first_losses"], pb["first_losses"]))
        entry["train_ce_per_pass"] = [pa["train_ce"], pb["train_ce"]]
    report[f"{left} vs {right}"] = entry
(OUT / "compare.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
