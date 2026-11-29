"""Compare shard records 0000-0064 (topology and geometry) across the three manifests that name them.
7d358a67 = local full view (GPT-T IMS levers bound this), 100716d0 = minus-tail view (Colab GPT-T), 3068631c = IMS fixed-root
full view (record copy in the repo, v4 registry). Prints and writes results/shard_identity.json. Manifests only; no shard is read."""
import hashlib, json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PATHS = {"7d358a67": "D:/molgap-data/pcqm_full_train_v1/manifest.json",
         "100716d0": "D:/molgap-data/pcqm_minus_tail_stage/ogb-train-full/manifest.json",
         "3068631c": str(REPO / "platforms/_records/ims/pcqm_fixed_datasets_v1/ogb-train-full.manifest.json")}
out = {}
records = {}
for name, path in PATHS.items():
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    records[name] = {kind: {r["file"]: (r["sha256"], r["rows"], r["bytes"]) for r in m["assets"][kind] if "/train/" in r["file"]}
                     for kind in ("topology", "geometry")}
    out[name] = {"train_rows": m["roles"]["train"]["rows"], "shards": {k: len(v) for k, v in records[name].items()}}
files = sorted(f for f in records["100716d0"]["topology"])
assert len(files) == 65
for kind in ("topology", "geometry"):
    keys = sorted(records["100716d0"][kind])
    out[f"{kind}_0000_0064_identical_in_all_three"] = all(
        records["7d358a67"][kind][f] == records["100716d0"][kind][f] == records["3068631c"][kind][f] for f in keys)
    lines = "\n".join(f"{f} {records['100716d0'][kind][f]}" for f in keys)
    out[f"{kind}_65_record_digest"] = hashlib.sha256(lines.encode()).hexdigest()
out["tail_shards_in_full_not_in_minus_tail"] = sorted(set(records["7d358a67"]["topology"]) - set(records["100716d0"]["topology"]))
(Path(__file__).parent / "results/shard_identity.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
