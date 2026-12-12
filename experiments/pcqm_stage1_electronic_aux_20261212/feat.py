"""Molecule-level summaries of the aligned xtb labels (24 numbers)."""
import numpy as np

FEATURES = 24


def per_mol(parts):
    rows = []
    for p in parts:
        ho, bo = np.r_[0, p["n_heavy"].cumsum()], np.r_[0, p["n_bond"].cumsum()]
        for k in range(len(p["ok"])):
            if not p["usable"][k]:
                rows.append(np.full(FEATURES, np.nan)); continue
            a, b = ho[k], ho[k + 1]
            h, l = p["homo_w"][a:b], p["lumo_w"][a:b]
            q, qa = p["q_group"][a:b], p["q_atom"][a:b]
            w = p["bond"][bo[k]:bo[k + 1], 2]
            s = p["scal"][k]
            ent = lambda v: float(-(v * np.log(v + 1e-12)).sum())
            rows.append(np.array([
                *s[:6],                                              # scalar group: orbital energies, gap, dipole
                s[6],
                w.mean() if len(w) else 0, w.max() if len(w) else 0, (w > 1.2).sum(), ((w > 1.2) & (w < 1.8)).sum(),
                (w > 1.8).sum(), (w - np.round(w)).__abs__().sum() if len(w) else 0,   # bond-order group
                ent(h), ent(l), float((h * l).sum()), float(h.max()), float(l.max()),
                float(np.abs(h - l).sum()),                          # frontier-orbital group
                q.std(), np.abs(q).max(), qa.std(), qa.min(), qa.max(),  # charge group
            ]))
    return np.array(rows)


GROUPS = {"scalar": range(0, 7), "bond": range(7, 13), "frontier": range(13, 19), "charge": range(19, 24)}
FEATURES = 24
