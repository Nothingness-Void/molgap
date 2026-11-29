"""One-off SMILES residual probe. Protocol: experiments/pcqm_smiles_residual_probe_20261127/protocol.md.
Reads only source_idx < 150000. Train 0..99999, eval 100000..149999."""
import argparse, copy, gzip, json, math, re, time, zipfile
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--train-rows", type=int, default=100000)
p.add_argument("--eval-rows", type=int, default=50000)
p.add_argument("--out", required=True)
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
ZIP = r"D:\文档\molgap\data\raw\pcqm4m-v2.zip"
G42 = r"D:\molgap-artifacts\runs\local-pcqm-gptrans-100k-20261119-s42\v1\output-native\pair_update_norm\development_predictions.pt"
G43 = r"D:\molgap-artifacts\retrieved\demol500k-chain-20261121\analysis\preds\j2_gptt_100k_s43_dev100.pt"
TRAIN_END, EVAL_END, MAXLEN = 100000, 150000, 160

with zipfile.ZipFile(ZIP) as z, z.open("pcqm4m-v2/raw/data.csv.gz") as f, gzip.open(f, "rt") as g:
    df = pd.read_csv(g, nrows=EVAL_END, usecols=["idx", "smiles", "homolumogap"])
assert (df.idx.values == np.arange(EVAL_END)).all()
tr = df.iloc[: min(a.train_rows, TRAIN_END)]
ev = df.iloc[TRAIN_END : TRAIN_END + a.eval_rows]

PAT = re.compile(r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|%[0-9]{2}|[0-9])")
def toks(s):
    t = PAT.findall(s)
    assert "".join(t) == s, s
    return t
vocab = {"<pad>": 0, "<cls>": 1}
for s in tr.smiles:
    for t in toks(s):
        vocab.setdefault(t, len(vocab))
UNK = len(vocab); vocab["<unk>"] = UNK
def enc(smis):
    seqs = [[1] + [vocab.get(t, UNK) for t in toks(s)][: MAXLEN - 1] for s in smis]
    X = torch.zeros(len(seqs), max(map(len, seqs)), dtype=torch.long)
    for i, q in enumerate(seqs): X[i, : len(q)] = torch.tensor(q)
    return X
Xtr, Xev = enc(tr.smiles), enc(ev.smiles)
ytr = torch.tensor(tr.homolumogap.values, dtype=torch.float32)
mu, sd = ytr.mean(), ytr.std()
print(f"vocab={len(vocab)} train={len(tr)} eval={len(ev)} maxlen={Xtr.shape[1]},{Xev.shape[1]}", flush=True)

class Net(nn.Module):
    def __init__(s, V, d=256, L=4, h=8):
        super().__init__()
        s.emb, s.pos = nn.Embedding(V, d, padding_idx=0), nn.Embedding(MAXLEN, d)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, h, 4 * d, 0.0, batch_first=True, norm_first=True, activation="gelu"), L)
        s.norm, s.head = nn.LayerNorm(d), nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
    def forward(s, x):
        m = x == 0
        z = s.emb(x) + s.pos(torch.arange(x.shape[1], device=x.device))
        z = s.norm(s.enc(z, src_key_padding_mask=m))
        keep = (~m).unsqueeze(-1).to(z.dtype)
        return s.head((z * keep).sum(1) / keep.sum(1)).squeeze(-1)

dev = "cuda"
net = Net(len(vocab)).to(dev)
ema = copy.deepcopy(net).eval()
print("params", sum(q.numel() for q in net.parameters()), flush=True)
B = 256
steps = a.epochs * math.ceil(len(tr) / B); warm = max(1, steps // 20)
opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(i, steps) / steps)))

@torch.no_grad()
def predict(m, X):
    out = []
    for i in range(0, len(X), 512):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(m(X[i : i + 512].to(dev)).float().cpu())
    return torch.cat(out) * sd + mu

t0, step = time.time(), 0
for ep in range(a.epochs):
    net.train(); perm = torch.randperm(len(tr)); tot = 0
    for i in range(0, len(tr), B):
        idx = perm[i : i + B]
        x, y = Xtr[idx].to(dev), ((ytr[idx] - mu) / sd).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = nn.functional.l1_loss(net(x).float(), y)
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step(); step += 1
        dec = min(0.999, (1 + step) / (10 + step))
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()): pe.lerp_(pn, 1 - dec)
        tot += loss.item() * len(idx)
    if ep % 5 == 4 or ep == a.epochs - 1:  # training-side log only; no eval-row selection
        print(f"ep {ep+1} train_l1(std)={tot/len(tr):.4f} {time.time()-t0:.0f}s", flush=True)

pred = predict(ema, Xev).numpy()  # final EMA only
truth = ev.homolumogap.values
src = ev.idx.values
np.savez(a.out, source_idx=src, pred_eV=pred, truth_eV=truth)

def load(path):
    d = torch.load(path, map_location="cpu", weights_only=False)
    P = d.get("prediction_eV", d.get("pred_eV")); T = d.get("target_eV", d.get("truth_eV"))
    return np.asarray(d["source_idx"]), np.asarray(P, dtype=np.float64), np.asarray(T, dtype=np.float64)
res = {"n_eval": int(len(src)), "epochs": a.epochs, "S_mae_meV": float(np.abs(pred - truth).mean() * 1000)}
if a.eval_rows == 50000:
    s42, p42, t42 = load(G42); s43, p43, t43 = load(G43)
    assert (s42 == src).all() and (s43 == src).all() and np.allclose(t42, truth, atol=1e-4) and np.allclose(t43, truth, atol=1e-4)
    r = lambda u, v: float(np.corrcoef(u - truth, v - truth)[0, 1])
    res.update(G42_mae_meV=float(np.abs(p42 - truth).mean() * 1e3), G43_mae_meV=float(np.abs(p43 - truth).mean() * 1e3),
               r_S_G42=r(pred, p42), r_G42_G43=r(p42, p43), r_S_G43=r(pred, p43))
    res["G0_pass"] = res["S_mae_meV"] <= 1.5 * res["G42_mae_meV"]
    res["G1_pass"] = res["r_S_G42"] <= res["r_G42_G43"] - 0.07
    h = len(src) // 2
    def blend(q, k, w=None):
        return q if w is None else w * q + (1 - w) * k
    # G2: weight fitted on first half, scored on second half
    ws = np.linspace(0, 1, 101)
    best = min(ws, key=lambda w: np.abs(w * p42[:h] + (1 - w) * pred[:h] - truth[:h]).mean())
    res["G2_w_G42"] = float(best)
    res["G2_blend_S_mae_meV_2nd_half"] = float(np.abs(best * p42[h:] + (1 - best) * pred[h:] - truth[h:]).mean() * 1e3)
    res["G2_equal_S_mae_meV_2nd_half"] = float(np.abs(0.5 * p42[h:] + 0.5 * pred[h:] - truth[h:]).mean() * 1e3)
    res["G2_equal_G43_mae_meV_2nd_half"] = float(np.abs(0.5 * p42[h:] + 0.5 * p43[h:] - truth[h:]).mean() * 1e3)
print(json.dumps(res, indent=1), flush=True)
Path(a.out).with_suffix(".json").write_text(json.dumps(res, indent=1))
