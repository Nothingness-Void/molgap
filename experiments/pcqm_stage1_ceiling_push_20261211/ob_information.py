"""Post hoc (not part of the gate): does a generated structure say anything about the DFT valley that M1 500K does
not already know? Logistic combiner on rotatable SPD3 pairs, 5-fold by molecule, M1 valley probabilities with and
without the generator's valley. Training-side diagnostic only.

  ob_information.py <saved coords npz> [...]
"""
import json
import sys

import numpy as np
import torch

from obabel_repro import DIAG, HERE, OUT, boot, by_distance, dev_positions

CENTERS = np.r_[(np.arange(63) + 0.5) * 8.0 / 63, 8.2]


def fit_predict(x, y, fold):
    pred = np.zeros(len(y), int)
    for k in range(5):
        train, test = fold != k, fold == k
        xt, yt = torch.tensor(x[train], dtype=torch.float64), torch.tensor(y[train], dtype=torch.long)
        w = torch.zeros((x.shape[1], 3), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(xt @ w, yt) + 1e-4 * (w ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        pred[test] = (torch.tensor(x[test], dtype=torch.float64) @ w.detach()).argmax(1).numpy()
    return pred


def main(names):
    dev = dev_positions()
    z = np.load(DIAG / "cache" / "dev.npz")
    pick = (z["spd"] == 3) & np.isin(z["cls"], (3, 4))
    t = {k: z[k][pick] for k in ("row", "i", "j", "cls", "phi", "d30", "d120")}
    probs = z["probs"][pick].astype(np.float64)
    below30 = CENTERS[None] < t["d30"][:, None]
    below120 = CENTERS[None] < t["d120"][:, None]
    cis, gauche = (probs * below30).sum(1), (probs * (below120 & ~below30)).sum(1)
    m1 = np.clip(np.stack([cis, gauche, probs.sum(1) - cis - gauche], 1), 1e-6, None)
    truth = np.where(t["phi"] < 30, 0, np.where(t["phi"] < 120, 1, 2))
    report = {}
    for name in names:
        coords = np.load(OUT / name)
        rows = np.array(sorted(int(k[1:]) for k in coords.files))
        sel = np.isin(t["row"], rows)
        row = t["row"][sel]
        gen = np.zeros(sel.sum(), int)
        at = np.flatnonzero(sel)
        for r in rows:
            m = np.flatnonzero(row == r)
            pos = coords[f"r{r}"].astype(np.float64)
            k = at[m]
            d = np.linalg.norm(pos[t["i"][k]] - pos[t["j"][k]], axis=1)
            gen[m] = by_distance(d, t["d30"][k], t["d120"][k])
        y = truth[sel]
        cls = t["cls"][sel]
        base = np.c_[np.log(m1[sel]), np.ones(len(y)), cls == 3]
        both = np.c_[base, np.eye(3)[gen], np.eye(3)[gen] * (cls == 3)[:, None]]
        fold = np.random.default_rng(0).integers(0, 5, 50_000)[row]
        hit = dict(m1_argmax=m1[sel].argmax(1) == y, m1_fit=fit_predict(base, y, fold) == y,
                   m1_plus_generator=fit_predict(both, y, fold) == y, generator=gen == y)
        _, inv = np.unique(row, return_inverse=True)
        den = np.bincount(inv).astype(float)
        out = dict(pairs=len(y), molecules=len(den))
        for key, value in hit.items():
            out[key] = float(value.mean())
        gain = np.bincount(inv, weights=hit["m1_plus_generator"].astype(float) - hit["m1_fit"])
        out["gain_over_m1"], out["gain_ci95"] = boot(gain, den)
        disagree = gen != m1[sel].argmax(1)
        out["disagree_share"] = float(disagree.mean())
        out["when_disagree_generator_right"] = float(hit["generator"][disagree].mean())
        out["when_disagree_m1_right"] = float(hit["m1_argmax"][disagree].mean())
        out["when_agree_right"] = float(hit["generator"][~disagree].mean())
        report[name] = out
        print(name, json.dumps(out), flush=True)
    path = HERE / "results" / "ob_information.json"
    old = json.loads(path.read_text()) if path.is_file() else {}
    path.write_text(json.dumps(old | report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
