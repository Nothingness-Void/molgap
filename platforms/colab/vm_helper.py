"""Source sent to the Colab VM through run_code by adapter.py (and run in tests). Standard library only; no CU use by itself."""
import hashlib, json, os, shutil, subprocess, sys, time

WRAP = ("import os, subprocess, sys, threading, time\n"
        "d, root, cmd = sys.argv[1:4]\n"
        "def beat():\n"
        "    while True:\n"
        "        open(d + '/alive.tmp', 'w').write(str(time.time())); os.replace(d + '/alive.tmp', d + '/alive'); time.sleep(20)\n"
        "threading.Thread(target=beat, daemon=True).start()\n"
        "t0 = time.time(); rc = subprocess.call(cmd, shell=True, cwd=root)\n"
        "new = lambda: any(os.path.getmtime(os.path.join(b, f)) >= t0 for b, _, fs in os.walk(root) if '.job' not in b and '__pycache__' not in b for f in fs)\n"
        "if rc == 2 and time.time() - t0 < 120 and not new():\n"
        "    print('NOTHING RAN: exit 2 within two minutes and no file written: a wrong argument (argparse), not a pause', flush=True); rc = 1\n"
        "open(d + '/exit_code.tmp', 'w').write(str(rc)); os.replace(d + '/exit_code.tmp', d + '/exit_code')\n")


def sha(path):
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ls(path):
    return {n: os.path.getsize(os.path.join(path, n)) for n in os.listdir(path) if os.path.isfile(os.path.join(path, n))} if os.path.isdir(path) else {}


def rmtree(path):
    shutil.rmtree(path, ignore_errors=True)
    return True


def assemble(parts_dir, dest, digest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest + ".part", "wb") as out:
        for name in sorted(os.listdir(parts_dir)):
            with open(os.path.join(parts_dir, name), "rb") as f:
                shutil.copyfileobj(f, out)
    got = sha(dest + ".part")
    if got == digest:
        os.replace(dest + ".part", dest)
    else:
        os.remove(dest + ".part")
    shutil.rmtree(parts_dir)  # a bad assembly drops its parts so the next try re-sends everything
    return {"ok": got == digest, "sha": got}


def split(path, parts_dir, size):
    shutil.rmtree(parts_dir, ignore_errors=True)
    os.makedirs(parts_dir)
    n = 0
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(size), b""):
            with open(os.path.join(parts_dir, "%05d" % n), "wb") as out:
                out.write(block)
            n += 1
    return n


def manifest(root, rels):
    out, seen = [], set()
    for rel in rels:
        p = os.path.join(root, rel)
        files = [p] if os.path.isfile(p) else [os.path.join(b, n) for b, _, ns in os.walk(p) for n in ns if not n.endswith((".tmp", ".part"))] if os.path.isdir(p) else []
        for f in files:
            r = os.path.relpath(f, root).replace(os.sep, "/")
            if r not in seen:
                seen.add(r)
                out.append({"rel": r, "bytes": os.path.getsize(f), "sha": sha(f)})
    return out


def _read(path, tail=None):
    try:
        with open(path, "rb") as f:
            if tail:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - tail))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return None


def probe(root, dirs=("",)):
    d = os.path.join(root, ".job")
    names = sorted({n for sub in dirs for n in ls(os.path.join(root, sub))})
    rc, beat = _read(d + "/exit_code"), _read(d + "/alive")
    rc = int(rc) if rc and rc.strip().lstrip("-").isdigit() else None
    age = round(time.time() - float(beat), 1) if beat and beat.replace(".", "", 1).isdigit() else None
    gpu = None
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,utilization.gpu", "--format=csv,noheader"], capture_output=True, text=True, encoding="utf-8", timeout=20).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        pass
    return {"names": names, "exit_code": rc, "alive_age": age, "running": rc is None and age is not None and age < 120,
            "launched": os.path.exists(d + "/alive") or os.path.exists(d + "/exit_code"),
            "log_tail": _read(d + "/job.log", 1500) or "", "gpu": gpu, "free_gb": shutil.disk_usage(root if os.path.isdir(root) else os.getcwd()).free // 2 ** 30}


def launch(root, cmd):
    if probe(root)["running"]:
        return {"ok": False, "error": "entry is still running"}
    d = os.path.join(root, ".job")
    os.makedirs(d, exist_ok=True)
    for stale in [os.path.join(d, n) for n in ("exit_code", "alive")] + [os.path.join(root, s, "completion.json") for s in [""] + [n for n in os.listdir(root) if os.path.isdir(os.path.join(root, n))]]:
        if os.path.exists(stale):  # a finished earlier segment must not make this one look complete
            os.remove(stale)
    log = open(d + "/job.log", "ab")
    log.write(("\n=== %s %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), cmd)).encode())
    log.flush()
    p = subprocess.Popen([sys.executable, "-c", WRAP, d, root, cmd], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd=root)
    for _ in range(100):  # the first heartbeat marks the wrapper alive
        if os.path.exists(d + "/alive"):
            break
        time.sleep(0.05)
    return {"ok": True, "pid": p.pid}
