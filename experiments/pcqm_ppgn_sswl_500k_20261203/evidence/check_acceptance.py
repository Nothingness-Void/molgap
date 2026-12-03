import json, numpy as np, hashlib, math
from pathlib import Path
R=Path("D:/molgap-artifacts/ppgn-sswl-500k-20261203")
def sha(p):
    h=hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()
tg={}; ix={}
for k in "ab":
    d=R/f"retrieved-{k}"; tg[k]=np.load(d/"dev_targets.npy"); ix[k]=np.load(d/"dev_source_idx.npy")
    print(k,"dev rows",len(tg[k]),"idx",ix[k].min(),ix[k].max(),"finite",bool(np.isfinite(tg[k]).all()), "sha_idx",sha(d/"dev_source_idx.npy")[:16],"sha_tg",sha(d/"dev_targets.npy")[:16])
print("a==b idx",np.array_equal(ix["a"],ix["b"]),"targets",np.array_equal(tg["a"],tg["b"]))
arms={"a":["ppgn_matmul","ppgn_separable","ppgn_matmul_hold"],"b":["sswl_dual","sswl_single","sswl_dual_hold"]}
logs={}
for k,al in arms.items():
    for a in al:
        d=R/f"retrieved-{k}"/a
        L=[json.loads(x) for x in open(d/"train_log.jsonl")]; logs[a]=L
        s=json.load(open(d/"summary.json"))
        pi=[x["pass_index"] for x in L]
        fin=all(math.isfinite(v) for x in L for v in (x["train_mae_eV"],x["dev_mae_eV"],x["lr_multiplier"]))
        preds=sorted(d.glob("dev_preds_pass*.npy")); pf=True; mae={}
        for p in preds:
            v=np.load(p); pf&=bool(np.isfinite(v).all()) and v.shape==tg[k].shape
            mae[int(p.stem[-2:])]=float(np.abs(v-tg[k]).mean())
        mism=max(abs(mae[x["pass_index"]]-x["dev_mae_eV"]) for x in L if x["pass_index"] in mae)
        print(a,"params",s["params"],"passes",s["passes"],"train_rows",s["train_rows"],"log lines",len(L),"idx ok",pi==list(range(1,61)),"finite",fin,"npy",len(preds),"npy finite/shape",pf,"max|npy-log|",f"{mism:.2e}","summary dev",s["final_dev_mae_eV"],"dev40",f"{[x for x in L if x['pass_index']==40][0]['dev_mae_eV']*1000:.3f}","dev60",f"{L[-1]['dev_mae_eV']*1000:.3f}","ckpt sha",sha(d/"checkpoint.pt")[:16])
for h,b in (("ppgn_matmul_hold","ppgn_matmul"),("sswl_dual_hold","sswl_dual")):
    print(h,"passes1-40 identical to base",logs[h][:40]==logs[b][:40],"lr41-60",sorted({x["lr_multiplier"] for x in logs[h][40:]}),"lr40 base",logs[b][39]["lr_multiplier"],"base lr41",logs[b][40]["lr_multiplier"])
    hd=R/("retrieved-a" if h.startswith("ppgn") else "retrieved-b")/h
    print(" hold npy passes",sorted(int(p.stem[-2:]) for p in hd.glob("dev_preds_pass*.npy"))[:3],"...",len(list(hd.glob("dev_preds_pass*.npy"))),"; base snapshot sha",sha(R/("retrieved-a" if h.startswith("ppgn") else "retrieved-b")/b/"snapshot_pass40.pt")[:16])
