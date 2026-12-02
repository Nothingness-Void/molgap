import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import ARMS, SSWL
from run import TRAIN_SHARDS, pack_shard, sha256


@torch.inference_mode()
def verify(root, device):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    shard = root / "train/train_shard_0000.pt"
    if sha256(shard) != TRAIN_SHARDS[0][2]:
        raise ValueError("Invariance fixture shard SHA-256 mismatch")
    fixtures = []
    for _, (atom, bond, distance, valid, _, _) in pack_shard(shard, 0, 256):
        fixtures.append(tuple(torch.as_tensor(x[:16], device=device)
                              for x in (atom, bond, distance, valid)))
    torch.manual_seed(42)
    for arm in ARMS:
        model = SSWL(arm).to(device).eval()
        perm_max = pad_max = padded_activation_max = 0.0
        for atom, bond, distance, valid in fixtures:
            inputs = (atom, bond, distance, valid)
            expected = model(*inputs)
            n = valid.shape[1]
            for _ in range(12):
                p = torch.stack([torch.randperm(n, device=device) for _ in valid])
                row = torch.arange(len(valid), device=device)[:, None]
                actual = model(atom[row, p], bond[row[:, :, None], p[:, :, None], p[:, None, :]],
                               distance[row[:, :, None], p[:, :, None], p[:, None, :]], valid[row, p])
                perm_max = max(perm_max, (expected - actual).abs().max().item())
            for extra in (1, 7, 13):
                padded = (F.pad(atom, (0, 0, 0, extra)), F.pad(bond, (0, extra, 0, extra)),
                          F.pad(distance, (0, extra, 0, extra)), F.pad(valid, (0, extra)))
                m = padded[-1]
                inactive = ~(m[:, :, None] & m[:, None, :])
                activations = []
                handles = [layer.register_forward_hook(lambda _, __, h: activations.append(h))
                           for layer in model.layers]
                actual = model(*padded)
                for handle in handles:
                    handle.remove()
                pad_max = max(pad_max, (expected - actual).abs().max().item())
                padded_activation_max = max(padded_activation_max,
                                            *(h[inactive].abs().max().item() for h, _ in activations),
                                            *(nodes[~m].abs().max().item() for _, nodes in activations))
        if not (perm_max < 1e-5 and pad_max < 1e-5 and padded_activation_max == 0):
            raise AssertionError(f"{arm}: {perm_max=}, {pad_max=}, {padded_activation_max=}")
        print(json.dumps({"device": device, "arm": arm, "permutation_max_abs_diff": perm_max,
                          "padding_max_abs_diff": pad_max, "padded_activation_max": padded_activation_max}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("train_root", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    verify(args.train_root, args.device)
