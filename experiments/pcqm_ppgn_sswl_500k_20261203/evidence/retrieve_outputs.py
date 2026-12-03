import sys, json, hashlib, requests
from pathlib import Path
cred, ref, dest = sys.argv[1:4]
c = json.load(open(cred)); dest = Path(dest)
s = requests.Session(); s.auth = (c["username"], c["key"]); s.headers["User-Agent"]="kaggle-api/molgap"
o, sl = ref.split("/",1)
r = s.get("https://www.kaggle.com/api/v1/kernels/output", params={"userName":o,"kernelSlug":sl}, timeout=(6,60)); r.raise_for_status()
p = r.json()
(dest/"_log_raw.json").write_text(json.dumps(p.get("log"),ensure_ascii=False))
files = p.get("files") or []
print(len(files), "files")
rec = []
for f in files:
    name = f["fileName"]; t = dest/name
    if t.exists(): raise SystemExit("exists "+name)
    t.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(); n=0
    with s.get(f["url"], stream=True, timeout=(10,300)) as rr:
        rr.raise_for_status()
        with open(t,"wb") as fh:
            for ch in rr.iter_content(1<<20):
                fh.write(ch); h.update(ch); n+=len(ch)
    rec.append({"file":name,"bytes":n,"sha256":h.hexdigest(),"remote_size":f.get("totalBytes")})
(dest/"_retrieval.json").write_text(json.dumps({"kernel":ref,"files":rec},indent=1))
print("done")
