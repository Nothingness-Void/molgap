"""CPU check of F_tri before any GPU time: parameter count, equivalence to the control at init, padding invariance.

  python check_tri.py          (reads the fixed 500K shards; trains nothing; no tail or official row)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

import tri_chain

chain = tri_chain.owner(tri_chain.POLAR, "polar_chain")
chain.patch(None)
import engine  # noqa: E402
import tri_model  # noqa: E402
from sidecar import Cohort, pair_index, sidecar_shards  # noqa: E402

args = engine.LOCAL
shards = sidecar_shards(args["sidecar_dir"], args["train_manifest"], args["dev_manifest"], args["dev_dir"])
train = Cohort(args["fixed"], shards, "train", rows=2000)
plain, tri = tri_model._STOCK("m1").eval(), tri_model.TGTNetTri("m1").eval()
n0, n1 = (sum(p.numel() for p in m.parameters()) for m in (plain, tri))
print(f"params control {n0} F_tri {n1} added {n1 - n0} ({100 * (n1 - n0) / n0:.2f}%)")
missing = tri.load_state_dict(plain.state_dict(), strict=False)
assert not missing.unexpected_keys and all(k.startswith("tri.") for k in missing.missing_keys), missing

sizes = train.sizes()
order = np.argsort(sizes, kind="stable")
rows = order[-8:]  # the eight largest molecules of the slice
batch = train.make_batch(rows)
g, i, j = pair_index(batch, only_valid=False)
with torch.no_grad():
    a = plain.logits(plain(batch)[1], g, i, j)
    b = tri.logits(tri(batch)[1], g, i, j)
print("init equivalence max |logit diff|", float((a - b).abs().max()))
assert float((a - b).abs().max()) == 0.0

for module in tri.tri:  # make the update non-trivial
    torch.nn.init.normal_(module.output.weight, std=0.2)
with torch.no_grad():
    full = tri.logits(tri(batch)[1], g, i, j)
    moved = float((full - a).abs().max())
    small = train.make_batch(rows[:1])
    gs, is_, js = pair_index(small, only_valid=False)
    alone = tri.logits(tri(small)[1], gs, is_, js)
    mask = g == 0
    # molecule 0 of the big batch is the smallest of the eight: it sits in a wide, padded batch
    wide = full[mask]
    atoms = torch.zeros(2, 6, dtype=torch.bool)
    atoms[0, 1:4] = True  # molecule 0: three atoms, virtual node and padding excluded; molecule 1: none
    update = tri.tri[0](torch.randn(2, 32, 6, 6), atoms)
    outside = ~(atoms[:, :, None] & atoms[:, None, :])
    assert float(update.permute(0, 2, 3, 1)[outside].abs().max()) == 0.0 and float(update[0].abs().max()) > 0
print(f"non-trivial update moves logits by up to {moved:.3f}")
assert moved > 1e-3
print("padding invariance max |diff| (same molecule alone vs padded batch)", float((alone - wide).abs().max()))
assert float((alone - wide).abs().max()) < 1e-3
for module in tri.tri:  # hook order: only the last block's update is non-zero; the 64-bin head must still see it
    torch.nn.init.zeros_(module.output.weight)
with torch.no_grad():
    assert float((tri.logits(tri(batch)[1], g, i, j) - a).abs().max()) == 0.0
    torch.nn.init.normal_(tri.tri[-1].output.weight, std=0.2)
    moved_last = float((tri.logits(tri(batch)[1], g, i, j) - a).abs().max())
print(f"last-block update moves logits by up to {moved_last:.3f} (head reads the pair after the final update)")
assert moved_last > 1e-3
print("CHECK_OK")
