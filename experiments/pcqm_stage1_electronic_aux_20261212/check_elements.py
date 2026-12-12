"""After alignment: element of the SDF atom matched to each graph atom must equal the graph's atom type."""
import json, sys, numpy as np, torch
sys.path.insert(0, "D:/文档/molgap/experiments/pcqm_tgt_neural_dist_500k_20261204"); sys.path.insert(0, "D:/文档/molgap/src")
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from sdf_head import molblocks
from sidecar import PackedGraphDataset
Z = {"H":1,"C":6,"N":7,"O":8,"F":9,"P":15,"S":16,"Cl":17,"Br":35,"I":53,"B":5,"Si":14,"Se":34,"Na":11,"Ge":32,"As":33,"Al":13,"Te":52}
fixed, sidecar_path, first, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
fx = json.load(open(fixed + "/manifest.json"))["geometry_shards"]
item = [i for i in fx if i["file"].endswith(f"{first // 50000:04d}.pt") or True][first // 50000]
packed = PackedGraphDataset(fixed + "/" + item["file"], mmap=True).topology_only()
x, xp = packed._data.x.numpy(), packed.slices["x"].numpy()
side = torch.load(sidecar_path, map_location="cpu", weights_only=True, mmap=True)
off, pos = side["atom_offsets"].numpy(), side["pos"].numpy()
base = first - int(side["source_idx"].view(-1)[0])
bad = tot = 0
for row, blk in molblocks(first, first + n):
    k = base + row - first; L = blk.split(chr(10)); na = int(L[3][:3])
    rows = [L[4 + i].split() for i in range(na)]
    heavy = [(np.array(r[:3], float), Z[r[3]]) for r in rows if r[3] != "H"]
    xyz = np.array([h[0] for h in heavy]); el = np.array([h[1] for h in heavy])
    ref = pos[off[k]:off[k + 1]]
    perm = np.linalg.norm(ref[:, None] - xyz[None], axis=-1).argmin(1)
    g = x[xp[k]:xp[k + 1], 0]
    tot += 1; bad += int(not np.array_equal(el[perm], g + 1))
print(dict(molecules=tot, element_mismatch=bad, x_example=x[xp[0]:xp[0]+5,0].tolist()))
