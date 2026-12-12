"""Addendum 7: geometric conjugation/shape features of the DFT conformer (dev rows 500000..549999). Writes geom_dev.npz."""
import numpy as np

ART = "D:/molgap-artifacts/electronic-aux-20261212"
NAMES = ["n_rot_conj", "cos2_mean", "cos2_min", "twist_sum", "frac_twisted", "cluster_size", "cluster_plane_rms", "cluster_rg",
         "single_conj_len", "bla", "asph", "rg", "n_heavy", "inertia_ratio2", "inertia_ratio3"]


def torsions_cos2(xyz, adj, i, j):
    out = []
    p_i, p_j = xyz[i], xyz[j]
    b = p_j - p_i
    b /= np.linalg.norm(b) + 1e-9
    for a in adj[i]:
        if a == j:
            continue
        va = xyz[a] - p_i; va -= va.dot(b) * b
        for c in adj[j]:
            if c == i:
                continue
            vc = xyz[c] - p_j; vc -= vc.dot(b) * b
            na, nc = np.linalg.norm(va), np.linalg.norm(vc)
            if na > 1e-6 and nc > 1e-6:
                out.append((va.dot(vc) / (na * nc)) ** 2)
    return out


def one(xyz, bond):
    n = len(xyz)
    bond = [(int(i), int(j), float(w)) for i, j, w in bond]
    f = np.zeros(len(NAMES), np.float32)
    f[12] = n
    adj = [[] for _ in range(n)]
    for i, j, w in bond:
        adj[int(i)].append(int(j)); adj[int(j)].append(int(i))
    ctr = xyz - xyz.mean(0)
    ev = np.linalg.eigvalsh(ctr.T @ ctr / n)
    f[11] = np.sqrt(ev.sum()); f[10] = (ev[2] - 0.5 * (ev[0] + ev[1])) / (ev.sum() + 1e-9)
    f[13], f[14] = ev[1] / (ev[2] + 1e-9), ev[0] / (ev[2] + 1e-9)
    dbl = [(int(i), int(j)) for i, j, w in bond if w >= 1.25]
    conj_atom = np.zeros(n, bool)
    for i, j in dbl:
        conj_atom[i] = conj_atom[j] = True
    rot = [(int(i), int(j), float(w)) for i, j, w in bond if 0.9 <= w < 1.25 and conj_atom[int(i)] and conj_atom[int(j)] and len(adj[int(i)]) > 1 and len(adj[int(j)]) > 1]
    cs = []
    for i, j, w in rot:
        cs += [np.mean(torsions_cos2(xyz, adj, i, j) or [1.0])]
    if cs:
        cs = np.array(cs); f[0], f[1], f[2], f[3], f[4] = len(cs), cs.mean(), cs.min(), (1 - cs).sum(), (cs < 0.5).mean()
    else:
        f[1] = f[2] = 1.0
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i, j in dbl:
        parent[find(i)] = find(j)
    for i, j, w in rot:
        parent[find(i)] = find(j)
    roots = np.array([find(k) for k in range(n)])
    cand = roots[conj_atom] if conj_atom.any() else roots[:0]
    if len(cand):
        r = np.bincount(cand).argmax(); idx = np.where((roots == r) & conj_atom)[0]
        f[5] = len(idx)
        if len(idx) >= 3:
            c = xyz[idx] - xyz[idx].mean(0); sv = np.linalg.svd(c, compute_uv=False)
            f[6] = sv[-1] / np.sqrt(len(idx)); f[7] = np.sqrt((c ** 2).sum() / len(idx))
        ln = [np.linalg.norm(xyz[i] - xyz[j]) for i, j, w in rot if find(i) == r]
        f[8] = np.mean(ln) if ln else 0
        ids = set(idx.tolist())
        bl = [(np.linalg.norm(xyz[i] - xyz[j]), w >= 1.25) for i, j, w in bond if i in ids and j in ids]
        if bl:
            d = [a for a, isd in bl if isd]; s = [a for a, isd in bl if not isd]
            f[9] = (np.mean(s) - np.mean(d)) if d and s else 0
    return f


def main():
    feats = []
    for s in range(5):
        p = dict(np.load(f"{ART}/xtb/aligned_05{s}0000.npz"))
        ho, bo = np.r_[0, p["n_heavy"].cumsum()], np.r_[0, p["n_bond"].cumsum()]
        for m in range(len(p["n_heavy"])):
            feats.append(one(p["xyz"][ho[m]:ho[m + 1]], p["bond"][bo[m]:bo[m + 1]]))
    F = np.array(feats); np.savez(f"{ART}/geom_dev.npz", X=F, names=NAMES); print(F.shape, F.mean(0).round(3))


if __name__ == "__main__":
    main()
