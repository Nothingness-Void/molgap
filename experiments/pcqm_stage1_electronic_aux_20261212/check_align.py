"""Check that SDF heavy-atom order = the DFT sidecar (graph) order: pairwise distances must match (sidecar may be recentred); count invalid rows."""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sdf_head import molblocks
side = torch.load(sys.argv[1], map_location="cpu", weights_only=True, mmap=True)
off, pos, valid = side["atom_offsets"].numpy(), side["pos"].numpy(), side["valid"].numpy()
start, n = int(sys.argv[2]), int(sys.argv[3])
bad = mismatch = checked = 0
for row, blk in molblocks(start, start + n):
    k = row - int(side["source_idx"].view(-1)[0])
    lines = blk.split("\n"); na = int(lines[3][:3])
    xyz = np.array([[float(v) for v in lines[4 + i].split()[:3]] for i in range(na) if lines[4 + i].split()[3] != "H"])
    if not valid[k]:
        bad += 1; continue
    ref = pos[off[k]:off[k + 1]]
    checked += 1
    d = lambda a: np.linalg.norm(a[:, None] - a[None], axis=-1)
    if ref.shape != xyz.shape or np.abs(d(ref) - d(xyz)).max() > 1e-3:
        mismatch += 1
print(dict(checked=checked, invalid_rows=bad, coord_mismatch=mismatch))
