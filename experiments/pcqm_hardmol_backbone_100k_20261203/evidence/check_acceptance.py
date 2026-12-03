import json, numpy as np, hashlib, math
from pathlib import Path
R = Path("D:/molgap-artifacts/hard-mol-backbone-20261203/kaggle2-a-output")
def sha(p):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()
tg = np.load(R / "dev_targets.npy"); ix = np.load(R / "dev_source_idx.npy")
print("dev rows", len(tg), "idx", ix.min(), ix.max(), "contiguous", bool(np.array_equal(ix, np.arange(ix.min(), ix.min() + len(ix)))),
      "finite", bool(np.isfinite(tg).all()), "sha_idx", sha(R / "dev_source_idx.npy"), "sha_tg", sha(R / "dev_targets.npy")[:16])
logs = {}
for a in ("primitive", "atom", "primitive_hold", "atom_hold"):
    d = R / a
    L = [json.loads(x) for x in open(d / "train_log.jsonl")]; logs[a] = L
    s = json.load(open(d / "summary.json"))
    fin = all(math.isfinite(v) for x in L for v in (x["train_mae_eV"], x["dev_mae_eV"], x["lr_multiplier"], x["pass_wall_s"]))
    preds = sorted(d.glob("dev_preds_pass*.npy")); pf = True; mae = {}
    for p in preds:
        v = np.load(p); pf &= bool(np.isfinite(v).all()) and v.shape == tg.shape
        mae[int(p.stem[-2:])] = float(np.abs(v.astype(np.float64) - tg).mean())
    mism = max(abs(mae[x["pass_index"]] - x["dev_mae_eV"]) for x in L if x["pass_index"] in mae)
    print(a, "params", s["params"], "passes", s["passes"], "train_rows", s["train_rows"], "log lines", len(L),
          "idx ok", [x["pass_index"] for x in L] == list(range(1, 61)), "finite", fin, "npy", len(preds),
          "npy finite/shape", pf, f"max|npy-log| {mism:.2e}", "summary dev", s["final_dev_mae_eV"],
          "dev40", f"{[x for x in L if x['pass_index'] == 40][0]['dev_mae_eV'] * 1000:.3f}", "dev60", f"{L[-1]['dev_mae_eV'] * 1000:.3f}",
          "summary seconds", round(s["seconds"], 1), "sum pass_wall_s", round(sum(x["pass_wall_s"] for x in L), 1),
          "ckpt sha", sha(d / "checkpoint.pt")[:16])
for h, b in (("primitive_hold", "primitive"), ("atom_hold", "atom")):
    print(h, "passes1-40 identical to base", logs[h][:40] == logs[b][:40], "lr41-60", sorted({x["lr_multiplier"] for x in logs[h][40:]}),
          "lr40 base", logs[b][39]["lr_multiplier"], "base lr41", logs[b][40]["lr_multiplier"],
          "hold npy passes", sorted(int(p.stem[-2:]) for p in (R / h).glob("dev_preds_pass*.npy"))[:2], "...",
          "base snapshot sha", sha(R / b / "snapshot_pass40.pt")[:16])
kl = json.load(open(R / "_kernel_log.json"))
print("kernel log lines", len(kl), "last time s", kl[-1]["time"], "hours", kl[-1]["time"] / 3600)
rt = json.load(open(R / "_kernel_retrieval.json")); bad = []; n = 0; states = {}
for f in rt["files"]:
    states[f.get("state", "none")] = states.get(f.get("state", "none"), 0) + 1
    p = R / f["path"]; n += 1
    if not p.is_file() or sha(p) != f["sha256"]: bad.append(f["path"])
print("retrieval entries", n, "states", states, "local sha mismatches/missing", bad, "version", rt["latest_version"], "status", rt["scheduler_status"])
