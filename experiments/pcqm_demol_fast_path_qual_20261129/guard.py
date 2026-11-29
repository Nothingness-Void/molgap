"""Run one arm under a handle / working-set guard (DeMol spawn hazard) and write its timing json.
python guard.py --arm S --tag s1 --recipe droppath010 [--max-steps 600] [--logloss N] [--kill-after N] [--resume]
Outputs: results/<tag>/{timing.json,stdout.log,run/}. Work dir (run/) lives on D: so shard hard links work.
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PY = sys.executable
ap = argparse.ArgumentParser()
ap.add_argument("--arm", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--recipe", default="droppath010")
ap.add_argument("--max-steps", type=int, default=0); ap.add_argument("--logloss", type=int, default=0)
ap.add_argument("--kill-after", type=int, default=0); ap.add_argument("--keep-run", action="store_true", help="reuse an existing run dir (resume)")
ap.add_argument("--wall-s", type=float, default=0)
a = ap.parse_args()
res = HERE / "results" / a.tag
run = Path(os.environ.get("QUAL_WORK", "D:/molgap-artifacts/demol_fast_path_qual_20261129")) / a.tag / "run"
if not a.keep_run and run.exists():
    import shutil; shutil.rmtree(run)
res.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, ARM=a.arm, TIMING_OUT=str(res / "timing.json"), LOGLOSS=str(a.logloss), KILL_AFTER_CALLS=str(a.kill_after), PYTHONUNBUFFERED="1")
cmd = [PY, "-u", str(HERE / "launch.py"), "--recipe", str(HERE / "recipes" / f"{a.recipe}.recipe.json"), "--input-root", "D:/molgap-artifacts/ims_weekend_20261120/local_fixed_root",
       "--output", str(run), "--phase", "train", "--no-preflight-receipt", "--source-commit", "local-qual", "--cpus", "4",
       "--training-workers", "0"]
if a.max_steps: cmd += ["--max-steps", str(a.max_steps)]
if a.wall_s: cmd += ["--wall-s", str(a.wall_s)]
t0 = time.time()
peak = {"handles": 0, "ws_gib": 0.0, "tripped": False}
cpu = []; psutil.cpu_percent(None)
with (res / "stdout.log").open("a", encoding="utf-8") as log:
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    ps = psutil.Process(proc.pid)
    while proc.poll() is None:
        try:
            h = sum(q.num_handles() for q in [ps, *ps.children(recursive=True)]); w = sum(q.memory_info().rss for q in [ps, *ps.children(recursive=True)]) / 2**30
            peak["handles"] = max(peak["handles"], h); peak["ws_gib"] = max(peak["ws_gib"], w)
            if h > 20000 or w > 20:
                peak["tripped"] = True; subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True); break
        except psutil.Error:
            pass
        cpu.append(psutil.cpu_percent(None)); time.sleep(1.0)
    proc.wait()
(res / "guard.json").write_text(json.dumps({"exit": proc.returncode, "wall_s": round(time.time() - t0, 1), **peak, "system_cpu_pct_mean": round(sum(cpu) / max(len(cpu), 1), 1), "cmd": cmd}), encoding="utf-8")
print(a.tag, "exit", proc.returncode, "wall", round(time.time() - t0), "peak_handles", peak["handles"], "peak_ws_gib", round(peak["ws_gib"], 2))
