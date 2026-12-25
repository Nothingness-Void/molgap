"""Local job scheduler for the one GPU plus the CPU/RAM budget (CPU only; never imports torch).

  local_sched.py submit --label X [--gpu] [--cpus 4] [--ram-gb 12] [--est-min 20] [--priority 5] [--after ID] -- <command...>
  local_sched.py status [--all] [--json]     # resources, running jobs, and why each queued job waits
  local_sched.py wait ID                     # block until ID ends; exit code 0 only if it finished OK
  local_sched.py wake                        # run in the background: exits when anything needs a look (wake --help)
  local_sched.py log ID | cancel ID | bump ID N | hold ID | release ID | shutdown-when-idle

Jobs live in D:/molgap-artifacts/sched/ (override: MOLGAP_SCHED_DIR). A background daemon (started for you when work
is pending, outside the agent session's process group, exits after 10 idle minutes) starts queued jobs: higher priority first, then the shortest estimated job first (a long job gains
rank as it waits, so it is delayed, never starved), and a short GPU job fills any gap before a reserved job's start time.
Running jobs never die with the daemon or the agent session. A job that dies because host RAM passed the limit of
its own watchdog (its log says "Watchdog: host RAM"; high host RAM alone does not count) is PREEMPTED, not failed: it goes back to the
queue and starts again when free RAM >= its declared (or seen) RAM + 15% of the machine + 2 GB. It restarts with
--resume-cmd (a resume command), else with MOLGAP_RESUME_CKPT=--resume-ckpt if that path exists, else from scratch (said
in its log). A fourth preemption fails it; jobs that wait --after it keep waiting. The daemon is a supervisor that
restarts its loop when the loop dies (daemon.log tells why). The GPU is exclusive: one --gpu job at a time, and only
when no other launcher holds the card (the lock file of gpu_lock.py is held while a GPU job runs, so old
`gpu_lock.py run` waiters still work). A waiting GPU job that could run keeps the card against later ones. Nothing is
ever paused or killed for another job. Per-job limits, enforced by the job's own wrapper: --max-wall-min, --ram-gb
(killed above 1.2x), --gpu-mib (killed above 1.25x growth). --retries N requeues after a reboot or a lost wrapper
only; the command must then be safe to re-run (resume). A script that would do nothing is refused at submit, and a job
that exits 0 without printing a line is FAILED, not DONE. `python` as the first word means this interpreter.
shutdown-when-idle adds a last job that shuts the PC down once nothing else is queued or running; only when the user asks.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import msvcrt
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_lock  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import submit_latency  # noqa: E402
from adapter_core import command_starts_nothing, tail_holdout_token  # noqa: E402

ROOT = Path(os.environ.get("MOLGAP_SCHED_DIR", "D:/molgap-artifacts/sched"))
TICK, IDLE_EXIT_S, GIB = 5, 600, 1024 ** 3
CPU_BUDGET = max(1, (os.cpu_count() or 4) - 4)
RAM_RESERVE_GB, DISK_MIN_GB = 6, 15
AGING, DEFAULT_EST_MIN = 2.0, 60  # one waited minute offsets two estimated minutes
TERMINAL = {"DONE", "FAILED", "CANCELLED"}
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OPENBLAS_NUM_THREADS")
NO_WINDOW, NEW_GROUP = 0x08000000, 0x200
PREEMPT_MAX, PREEMPT_RAM_PCT, PREEMPT_EXTRA_GB = 3, 85, 2
PREEMPT_RE = re.compile(r"Watchdog: host RAM")  # what the experiments' own watchdogs raise (MemoryError)
EXTERNAL_FREE_MIN, SNAPSHOT_MAX_AGE_S = 30, 120  # assumed time until a GPU user outside the scheduler lets go
IDLE_GPU_S, QUEUED_LONG_S, DOWN_S, LOOK_BACK_S = 300, 1800, 20, 3600  # `wake`


def put(path: Path, obj) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    for _ in range(20):
        try:
            return os.replace(tmp, path)
        except PermissionError:  # an indexer or virus scanner holds the target for a moment
            time.sleep(0.05)
    os.replace(tmp, path)


def get(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):  # missing, or caught between create and write: skip this round
        return None


def jp(jid: str, ext: str = "json") -> Path:
    return ROOT / "jobs" / f"{jid}.{ext}"


def load() -> list[dict]:
    return [j for f in sorted((ROOT / "jobs").glob("*.json")) if (j := get(f)) and "state" in j]


def alive(pid: int | None, ct: float | None) -> bool:
    try:
        return bool(pid) and abs(psutil.Process(pid).create_time() - (ct or 0)) < 2
    except psutil.Error:
        return False


def kill_tree(seen: dict[int, float]) -> None:
    for pid, ct in seen.items():
        try:
            pr = psutil.Process(pid)
            if pr.create_time() == ct:
                pr.kill()
        except psutil.Error:
            pass


def tree_bytes(seen: dict[int, float]) -> int:
    """Physical RAM of a job's processes (not private bytes: CUDA reserves GBs it never touches); `seen` (pid -> start time, what kill_tree kills) is brought up to date.

    Windows reuses pids quickly: an entry that ended, or whose pid now belongs to another program, is dropped (start
    times compared exactly). Children are taken one level at a time, so psutil checks each against its own parent's start
    time, not the root's."""
    total, todo = 0, list(seen)
    for pid in todo:  # grows as children are found
        try:
            pr = psutil.Process(pid)
            if pr.create_time() != seen[pid]:  # checked where it is read: a round takes long enough for a pid to change hands
                del seen[pid]
                continue
            for c in pr.children():
                if c.pid not in seen:
                    seen[c.pid] = c.create_time()
                    todo.append(c.pid)
            total += pr.memory_info().rss
        except psutil.NoSuchProcess:
            seen.pop(pid, None)
        except psutil.Error:  # cannot be read just now: keep it, kill_tree checks again
            pass
    return total


# ---- wrapper: one per job; owns the command, the limits, the card lock and the exit file ----

def wrap(jid: str) -> int:
    job = get(jp(jid))
    me = psutil.Process()

    def finish(rc: int, reason: str | None, **more) -> int:
        h = gpu_lock.holder()
        if h and h[0] == os.getpid():
            gpu_lock.LOCK.unlink(missing_ok=True)
        put(jp(jid, "exit"), {"rc": rc, "reason": reason, "ended": time.time(), **more})
        ensure_daemon()  # a queue must not be left with no one to run it
        return rc

    if job["gpu"] and not gpu_lock.acquire(f"sched:{job['label']}"):
        return finish(75, "card lock held by another launcher")
    base_mib = gpu_lock.used_mib() if job["gpu"] and job["gpu_mib"] else None  # None: first good reading becomes the base
    env = {**os.environ, "PYTHONUTF8": "1", **{k: str(job["cpus"]) for k in THREAD_VARS}, **job["env"]}
    cmd, resume, logfile = job["cmd"], job.get("resume") or {}, ROOT / "logs" / f"{jid}.log"
    note = None
    if job.get("preempts"):
        if resume.get("cmd"):
            cmd, note = resume["cmd"], "resume command"
        elif resume.get("ckpt") and Path(resume["ckpt"]).exists():
            env["MOLGAP_RESUME_CKPT"], note = resume["ckpt"], f"checkpoint {resume['ckpt']}"
        else:
            note = "no resume command or checkpoint: starting from scratch"
        note = f"[sched] attempt {job['preempts'] + 1} after a memory preemption: {note}\n"
    log_start = logfile.stat().st_size if logfile.exists() else 0
    with open(logfile, "ab") as log:
        if note:
            log.write(note.encode())
            log.flush()
        try:
            child = subprocess.Popen(cmd, cwd=job["cwd"], env=env, stdout=log, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, creationflags=NEW_GROUP | NO_WINDOW)
        except OSError as e:
            return finish(127, f"cannot start: {e}")
        try:
            seen = {child.pid: psutil.Process(child.pid).create_time()}
        except psutil.Error:  # it ended before we looked
            seen = {child.pid: time.time()}
        put(jp(jid, "run"), {"pid": me.pid, "ct": me.create_time(), "child": child.pid, "child_ct": seen[child.pid]})
        ran, last, reason, peak = 0.0, time.time(), None, 0
        while child.poll() is None:
            time.sleep(2)
            now = time.time()
            ran, last = ran + min(now - last, 4), now  # a sleep or hibernate gap must not count as run time
            used_ram = tree_bytes(seen)
            peak = max(peak, used_ram)
            if jp(jid, "stop").exists():
                reason = "cancelled"
            elif job["max_wall_min"] and ran > job["max_wall_min"] * 60:
                reason = f"wall limit {job['max_wall_min']} min"
            elif job["ram_gb"] and used_ram > job["ram_gb"] * 1.2 * GIB:
                reason = f"RAM {used_ram / GIB:.1f} GB over the {job['ram_gb']} GB limit"
            elif job["gpu"] and job["gpu_mib"]:
                used = gpu_lock.used_mib()
                if base_mib is None:  # the reading before the start failed: never count the desktop's share as growth
                    base_mib = used
                elif used is not None and used - base_mib > job["gpu_mib"] * 1.25:
                    reason = f"VRAM over the {job['gpu_mib']} MiB limit"
            if reason:
                kill_tree(seen)
                break
        rc = child.wait()
    if rc and not reason:  # a program error, unless the job's own watchdog wrote that the host's RAM ran out
        tail = logfile.read_bytes()[log_start:][-20000:].decode("utf-8", "replace")
        if PREEMPT_RE.search(tail):
            return finish(rc, "memory watchdog", preempted=True, peak_gb=peak / GIB)
    if rc == 0 and not reason and logfile.stat().st_size == log_start + len(note.encode() if note else b""):
        rc, reason = 1, "NOTHING RAN? exit 0 but the job printed nothing: check that the script calls its main(); a job that works prints at least one line"
        return finish(rc, reason, peak_gb=peak / GIB)
    return finish(130 if reason == "cancelled" else (124 if reason else rc), reason or (f"exit {rc}" if rc else None),
                  peak_gb=peak / GIB)


# ---- daemon: admits queued jobs, reaps finished ones, applies requests ----

def apply_requests() -> None:
    for f in (ROOT / "jobs").glob("*.proc"):  # a daemon killed mid-request left its work file: do it again (all ops repeat safely)
        req = f.with_suffix(".req")
        with open(req, "a", encoding="utf-8") as out:
            out.write(f.read_text(encoding="utf-8"))
        f.unlink()
    for f in (ROOT / "jobs").glob("*.req"):
        jid, work = f.stem, f.with_suffix(".proc")
        try:
            os.replace(f, work)
        except OSError:
            continue
        job = get(jp(jid))
        for line in work.read_text(encoding="utf-8").splitlines():
            op, _, val = line.partition(" ")
            if not job or job["state"] in TERMINAL:
                break
            if op == "cancel" and job["state"] == "QUEUED":
                job.update(state="CANCELLED", reason="cancelled before start", ended=time.time())
            elif op == "cancel":
                jp(jid, "stop").write_text("stop")
            elif op == "bump":
                job["priority"] = int(val)
            elif op in ("hold", "release"):
                job["held"] = op == "hold"
        if job:
            put(jp(jid), job)
        work.unlink(missing_ok=True)


def reap(running: list[dict]) -> None:
    for j in running:
        ex, run = get(jp(j["id"], "exit")), get(jp(j["id"], "run"))
        if ex:
            rc, why = ex["rc"], ex.get("reason")
            j["ram_seen_gb"] = max(j.get("ram_seen_gb") or 0, ex.get("peak_gb") or 0)
            if ex.get("preempted"):
                n = j["preempts"] = j.get("preempts", 0) + 1
                if n > PREEMPT_MAX:
                    j.update(state="FAILED", rc=rc, reason=f"stopped by the host RAM limit {n} times; giving up", ended=ex["ended"])
                else:
                    j.update(state="QUEUED", reason=f"preempted by the RAM watchdog ({n}/{PREEMPT_MAX}); waiting for free RAM", wrapper_pid=None)
            elif rc == 75:
                j.update(state="QUEUED", reason=f"{why}; waiting", wrapper_pid=None)
            else:
                j.update(state="DONE" if rc == 0 else "CANCELLED" if why == "cancelled" else "FAILED",
                         rc=rc, reason=why, ended=ex["ended"])
        elif not alive(run and run["pid"] or j.get("wrapper_pid"), run and run["ct"] or j.get("wrapper_ct")):
            if run and alive(run["child"], run["child_ct"]):
                j["reason"] = "wrapper lost; command still running, unsupervised"
            elif time.time() - j["started"] < 30 and not run:
                continue  # wrapper is still starting
            elif j["retries"] > 0:
                j.update(state="QUEUED", retries=j["retries"] - 1, reason="interrupted (restart?); requeued", wrapper_pid=None)
            else:
                j.update(state="FAILED", reason="wrapper lost, result unknown", ended=time.time())
        else:
            continue
        put(jp(j["id"]), j)


def stem(label: str) -> str:
    return re.sub(r"([-_.](s|seed|v)?\d+)+$", "", label) or label


def estimator(jobs: list[dict]):
    """est(job) -> (minutes, source): --est-min, else the median of the last 5 DONE runs of the same label stem."""
    hist: dict[str, list[float]] = {}
    for j in sorted((j for j in jobs if j["state"] == "DONE" and j.get("started") and j.get("ended")), key=lambda j: j["ended"]):
        hist.setdefault(stem(j["label"]), []).append((j["ended"] - j["started"]) / 60)

    def est(j: dict) -> tuple[float, str]:
        h = hist.get(stem(j["label"]), [])[-5:]
        if j.get("est_min"):
            return j["est_min"], "given"
        return (sorted(h)[len(h) // 2], f"history of {len(h)}") if h else (DEFAULT_EST_MIN, "unknown")
    return est


def order_key(j: dict, est, now: float):
    return (-j["priority"], est(j)[0] - AGING * (now - j["submitted"]) / 60, j["submitted"])


def admit(jobs: list[dict], running: list[dict], now: float) -> None:
    states = {j["id"]: j["state"] for j in jobs}
    vm, disk = psutil.virtual_memory(), shutil.disk_usage(ROOT).free / GIB
    cpu_free = CPU_BUDGET - sum(j["cpus"] for j in running)
    ram_free = vm.total / GIB - RAM_RESERVE_GB - sum(j["ram_gb"] or 2 for j in running)
    gpu_busy = any(j["gpu"] for j in running)
    card_ok = None
    reserved = reserved_until = None  # a waiting GPU job keeps the card against later GPU jobs, except in a known gap
    est = estimator(jobs)
    queued = sorted((j for j in jobs if j["state"] == "QUEUED"), key=lambda j: order_key(j, est, now))
    for j in queued:
        why = ready = None  # ready: when a waiting job could first start, if known
        bad = [d for d in j["after"] if states.get(d, "MISSING") in (TERMINAL - {"DONE"}) | {"MISSING"}]
        if bad:
            j.update(state="FAILED", reason=f"dependency {bad[0]} is {states.get(bad[0], 'MISSING')}", ended=now)
            put(jp(j["id"]), j)
            states[j["id"]] = "FAILED"
            continue
        waiting = [d for d in j["after"] if states[d] != "DONE"]
        need_ram = max(j["ram_gb"] or 2, j.get("ram_seen_gb") or 0)
        # after a RAM preemption, wait for room that keeps the host under its limit, or the next start repeats the stop
        need_free = need_ram + (vm.total / GIB * (100 - PREEMPT_RAM_PCT) / 100 + PREEMPT_EXTRA_GB if j.get("preempts") else 2)
        if j["held"]:
            why = "held"
        elif j["not_before"] and j["not_before"] > now:
            why, ready = "not before " + time.strftime("%H:%M", time.localtime(j["not_before"])), j["not_before"]
        elif waiting:
            why = f"after {waiting[0]}"
            dep = next(o for o in jobs if o["id"] == waiting[0])
            ready = dep["started"] + est(dep)[0] * 60 if dep["state"] == "RUNNING" else None
        elif j["idle_only"] and (len(running) or any(o is not j and o["state"] == "QUEUED" for o in jobs)):
            why = "waits until nothing else is queued or running"
        elif disk < DISK_MIN_GB:
            why = f"disk low ({disk:.0f} GB free)"
        elif j["cpus"] > cpu_free:
            why = f"needs {j['cpus']} cores, {cpu_free} free"
        elif need_ram > ram_free or need_free > vm.available / GIB:
            why = f"needs {need_free:.0f} GB free RAM, {min(ram_free, vm.available / GIB):.0f} free"
        elif j["gpu"] or j["idle_only"]:
            if reserved and not (reserved_until and now + est(j)[0] * 75 <= reserved_until):  # 75 = 60 s x 1.25 margin
                why = f"behind GPU job {reserved}"
            elif gpu_busy:
                why = "GPU busy with a scheduler job"
            else:
                if card_ok is None:
                    card_ok, card_why = gpu_lock.card_free()
                _free_since[0] = (_free_since[0] or now) if card_ok else None
                if not card_ok:
                    why = f"card busy: {card_why}"
                    if _last_busy[0] != card_why:  # who holds the card, once per change
                        _last_busy[0] = card_why
                        dlog(f"card busy: {card_why}")
                elif not j["idle_only"] and now - _free_since[0] < TICK:  # a job that is starting up must show first
                    why = "card just freed; confirming"
        # a held job, or one whose dependency has not started, must not keep the card: the dependency would queue behind it
        stuck = j["held"] or any(states[d] != "RUNNING" for d in waiting)
        if why and j["gpu"] and not reserved and not stuck:
            reserved, reserved_until = j["id"], ready
        if why is None:
            for ext in ("exit", "run", "stop"):  # leftovers of an earlier attempt would be read as this one's result
                jp(j["id"], ext).unlink(missing_ok=True)
            j.update(state="RUNNING", reason=None, started=now)
            submit_latency.record("local", j["label"], j["submitted"], now, "scheduler")
            wrapper = subprocess.Popen([sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "_wrap", j["id"]],
                                       creationflags=NEW_GROUP | NO_WINDOW, stdin=subprocess.DEVNULL,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            j.update(wrapper_pid=wrapper.pid, wrapper_ct=psutil.Process(wrapper.pid).create_time())
            put(jp(j["id"]), j)
            cpu_free, ram_free, gpu_busy = cpu_free - j["cpus"], ram_free - need_ram, gpu_busy or j["gpu"]
        elif j["reason"] != why:
            j["reason"] = why
            put(jp(j["id"]), j)


_free_since, _last_busy = [None], [None]


def dlog(text: str) -> None:
    with open(ROOT / "daemon.log", "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%F %T')} {text}\n")


def own_pids(run: list[dict]) -> set[int]:
    """Wrapper, command and every descendant of the scheduler's running jobs."""
    own = set()
    for j in run:
        for pid in ((get(jp(j["id"], "run")) or {}).get(k) for k in ("pid", "child")):
            if pid:
                own.add(pid)
                try:
                    own.update(c.pid for c in psutil.Process(pid).children(recursive=True))
                except psutil.Error:
                    pass
    return own


def snapshot_external(run: list[dict]) -> list[dict]:
    """GPU users the scheduler did not start (marker python jobs, nvidia-smi compute apps); written for `status`."""
    own, found = own_pids(run), {}
    for p in gpu_lock.jobs():
        if p["pid"] not in own:
            found[p["pid"]] = {"pid": p["pid"], "age_s": p["age_s"], "what": p["cmd"][-70:]}
    for pid, mib in gpu_lock.compute_apps():
        if pid not in own and pid not in found:
            found[pid] = {"pid": pid, "age_s": None, "what": f"compute app, {mib if mib is not None else '?'} MiB"}
    used = gpu_lock.used_mib()
    if not found and not any(j["gpu"] for j in run) and used is not None and used >= gpu_lock.FREE_MIB:
        found[0] = {"pid": 0, "age_s": None, "what": f"{used} MiB in use, owner unknown"}
    procs = list(found.values())
    if [(p["pid"], p["what"]) for p in procs] != _last_ext[0]:
        _last_ext[0] = [(p["pid"], p["what"]) for p in procs]
        dlog(f"external GPU use: {[p['what'] for p in procs] or 'none'}")
    put(ROOT / "external_gpu.json", {"at": time.time(), "procs": procs})
    return procs


_last_ext = [None]


def tick() -> bool:
    """One scheduling round; True while there is work (keeps the PC awake)."""
    apply_requests()
    jobs = load()
    reap([j for j in jobs if j["state"] == "RUNNING"])
    jobs = load()
    running = [j for j in jobs if j["state"] == "RUNNING"]
    admit(jobs, running, time.time())
    jobs = load()
    if any(j["state"] == "QUEUED" and j["gpu"] for j in jobs):  # status only reads this; it must not scan processes itself
        snapshot_external(running)
    return any(j["state"] == "RUNNING" or (j["state"] == "QUEUED" and not j["held"]) for j in jobs)


def loop() -> int:
    """The scheduling loop. 0 = left because nothing was left to do; anything else = it died and the supervisor restarts it."""
    beat = ROOT / "daemon.beat"
    last = get(beat)
    if last and not last.get("clean"):  # a kill cannot log its own reason; the missing clean flag shows it
        dlog(f"previous loop (pid {last['pid']}) died without a clean exit; last beat {time.strftime('%F %T', time.localtime(last['at']))}")
    idle_since = None
    try:
        while True:
            try:
                busy = tick()
            except Exception as e:  # a bad job file must not stop the queue
                busy = True
                dlog(f"{type(e).__name__}: {e}")
            put(beat, {"pid": os.getpid(), "at": time.time()})
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (1 if busy else 0))  # no sleep while work exists
            idle_since = None if busy else (idle_since or time.time())
            if idle_since and time.time() - idle_since > IDLE_EXIT_S:
                put(beat, {"pid": os.getpid(), "at": time.time(), "clean": True})
                dlog("loop left: idle")
                return 0
            time.sleep(TICK)
    except BaseException as e:
        dlog(f"loop crashed: {type(e).__name__}: {e}")
        return 3


def daemon() -> int:
    """Supervisor: holds the lock for life, runs the loop as a child and starts it again whenever it dies."""
    lockf = open(ROOT / "daemon.lock", "a+b")
    try:
        msvcrt.locking(lockf.fileno(), msvcrt.LK_NBLCK, 1)  # held for life; the OS frees it when we die
    except OSError:
        return 0
    put(ROOT / "daemon.super", {"pid": os.getpid(), "at": time.time()})
    starts: list[float] = []
    while True:
        starts = [t for t in starts if time.time() - t < 600] + [time.time()]
        if len(starts) > 5:
            dlog("loop died 6 times in 10 minutes; supervisor gives up (the next scheduler command starts it again)")
            return 1
        with open(ROOT / "daemon.log", "ab") as log:  # a traceback that escapes the loop lands in the same log
            rc = subprocess.Popen([sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "_loop"], creationflags=NO_WINDOW,
                                  stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT).wait()
        if rc == 0:
            return 0
        dlog(f"loop ended with exit {rc} ({'killed from outside' if rc == 1 else 'crash'}); starting it again")
        time.sleep(2)


def daemon_up() -> bool:
    try:
        with open(ROOT / "daemon.lock", "r+b") as probe:  # no file, no daemon; closing drops a lock we got
            msvcrt.locking(probe.fileno(), msvcrt.LK_NBLCK, 1)
    except FileNotFoundError:
        return False
    except OSError:
        return True  # the daemon holds it
    return False


def ensure_daemon(wait: bool = True) -> None:
    (ROOT / "jobs").mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    if os.environ.get("MOLGAP_SCHED_NO_DAEMON") or daemon_up():
        return
    # WMI survives the caller's job but drops its environment and console flags.
    # Pass the queue paths explicitly and hide the supervisor itself.
    cmd = (f'"{sys.executable}" -X utf8 "{Path(__file__).resolve()}" daemon --root "{ROOT}" --gpu-lock "{gpu_lock.LOCK}"').replace("'", "''")
    ps = subprocess.Popen(["powershell", "-NoProfile", "-Command",
                           f"$startup=New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{{ShowWindow=[uint16]0}}; "
                           "Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments "
                           f"@{{CommandLine='{cmd}'; CurrentDirectory='{ROOT}'; ProcessStartupInformation=$startup}} | Out-Null"], creationflags=NO_WINDOW,
                          stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if wait:  # PowerShell takes seconds to start; `status` does not wait for it
        for _ in range(100):
            if daemon_up() or ps.poll() not in (None, 0):
                break
            time.sleep(0.2)


# ---- commands ----

def parse_when(text: str | None) -> float | None:
    if not text:
        return None
    m = re.fullmatch(r"\+(\d+)([mh])", text)
    if m:
        return time.time() + int(m[1]) * (60 if m[2] == "m" else 3600)
    hh, mm = map(int, text.split(":"))
    t = time.localtime()
    at = time.mktime((t.tm_year, t.tm_mon, t.tm_mday, hh, mm, 0, 0, 0, -1))
    return at if at > time.time() else at + 86400


def new_job(a: argparse.Namespace, cmd: list[str]) -> dict:
    jid = time.strftime("%m%d-%H%M%S-") + re.sub(r"[^\w.-]", "_", a.label)[:24]
    while jp(jid).exists():
        jid += "x"
    cmd = [sys.executable if cmd[0] == "python" else cmd[0], *cmd[1:]]
    resume = {k: v for k, v in (("cmd", shlex.split(a.resume_cmd) if a.resume_cmd else None), ("ckpt", a.resume_ckpt)) if v}
    if resume.get("cmd") and resume["cmd"][0] == "python":
        resume["cmd"][0] = sys.executable
    return {"id": jid, "label": a.label, "cmd": cmd, "cwd": a.cwd, "env": dict(e.split("=", 1) for e in a.env),
            "gpu": a.gpu, "gpu_mib": a.gpu_mib, "cpus": a.cpus, "ram_gb": a.ram_gb, "priority": a.priority,
            "after": a.after, "not_before": parse_when(a.not_before), "max_wall_min": a.max_wall_min,
            "retries": a.retries, "est_min": a.est_min, "resume": resume or None, "preempts": 0, "idle_only": False, "held": False, "submitted": time.time(),
            "state": "QUEUED", "reason": "waiting for the daemon"}


def cmd_submit(a: argparse.Namespace) -> int:
    scorer = any(Path(t).name == "pcqm_tail_holdout_eval.py" for t in a.command)  # the one sanctioned reader of those rows
    if not scorer and (bad := tail_holdout_token([*a.command, *a.env, *(a.resume_cmd or "").split(), a.resume_ckpt or ""], Path(a.cwd))):
        print(f"refused: {bad!r} reaches the tail holdout (rows 3,250,000..3,378,605, shards 0065-0067): never train, tune or select on it", file=sys.stderr)
        return 2
    if problem := command_starts_nothing(a.command, a.cwd):
        print(f"refused: {problem}", file=sys.stderr)
        return 2
    ensure_daemon()
    job = new_job(a, a.command)
    put(jp(job["id"]), job)
    print(job["id"])
    return 0


def cmd_shutdown(a: argparse.Namespace) -> int:
    ensure_daemon()
    a.label, a.gpu, a.gpu_mib, a.cpus, a.ram_gb, a.priority, a.after = "shutdown-when-idle", False, None, 1, None, 0, []
    a.not_before, a.max_wall_min, a.retries, a.env, a.cwd, a.est_min = None, None, 0, [], str(ROOT), None
    a.resume_cmd = a.resume_ckpt = None
    job = new_job(a, ["shutdown", "/s", "/t", "120"])
    job["idle_only"] = True
    put(jp(job["id"]), job)
    print(job["id"], "- shuts the PC down 2 minutes after the last other job ends; cancel it to stop (shutdown /a also works)")
    return 0


def render(show_all: bool = False) -> list[dict]:
    jobs = load()
    out = [j for j in jobs if j["state"] not in TERMINAL] + sorted(
        (j for j in jobs if j["state"] in TERMINAL), key=lambda j: j.get("ended") or 0)[-(99 if show_all else 4):]
    return out


def progress(jid: str) -> str:
    """The job's newest log line; a trainer's TRAIN_LOG record is shortened to pass, dev error and time per pass."""
    try:
        with open(ROOT / "logs" / f"{jid}.log", "rb") as log:
            log.seek(max(0, log.seek(0, 2) - 20000))
            tail = [t.strip() for t in log.read().decode("utf-8", "replace").splitlines() if t.strip()]
        done = next((t for t in reversed(tail) if "TRAIN_LOG {" in t), None)
        if done is None:
            return tail[-1][:160] if tail else ""
        row = json.loads(done.split("TRAIN_LOG ", 1)[1])
        mae = next((f", {k} {v:.2f}" for k, v in row.items() if "mae" in k.lower() and isinstance(v, float)), "")
        took = f", {row['pass_seconds'] / 60:.1f} min/pass" if "pass_seconds" in row else ""
        return f"pass {row.get('epoch', row.get('completed_passes', '?'))} done{mae}{took}"
    except (OSError, ValueError):
        return ""


def lines(show_all: bool = False) -> list[str]:
    jobs, vm = render(show_all), psutil.virtual_memory()
    run = [j for j in jobs if j["state"] == "RUNNING"]
    h = gpu_lock.holder()
    out = [f"scheduler {'up' if daemon_up() else 'idle (starts when work is pending)'}; cores {sum(j['cpus'] for j in run)}/{CPU_BUDGET}; "
           f"RAM {sum(j['ram_gb'] or 2 for j in run)}/{vm.total / GIB - RAM_RESERVE_GB:.0f} GB declared, {vm.available / GIB:.0f} GB free; "
           f"card {'held by ' + h[1] if h else 'no lock'}"]
    now = time.time()
    est = estimator(load())
    t = max([j["started"] + est(j)[0] * 60 for j in run if j["gpu"]] + [now])  # card free again, if estimates hold
    snap = get(ROOT / "external_gpu.json") or {}  # written by the daemon; looking here never scans processes
    ext = snap.get("procs") if now - snap.get("at", 0) < SNAPSHOT_MAX_AGE_S else None
    if ext:  # a GPU user the scheduler did not start: its end is unknown, so assume a fixed wait instead of "now"
        t = max(t, now + EXTERNAL_FREE_MIN * 60)
        out.append(f"card also used outside the scheduler: {'; '.join(p['what'] for p in ext)}; forecast assumes it frees in {EXTERNAL_FREE_MIN} min")
    eta, queue = {}, sorted((j for j in jobs if j["state"] == "QUEUED" and j["gpu"] and not j["held"]), key=lambda j: order_key(j, est, now))
    while queue:
        j = queue.pop(0)
        start, cur = max(t, j["not_before"] or 0), t
        for k in list(queue):  # short jobs fill the gap before j starts, as admit() does
            if cur + est(k)[0] * 75 <= start:
                eta[k["id"]], cur = cur, cur + est(k)[0] * 60
                queue.remove(k)
        eta[j["id"]], t = start, start + est(j)[0] * 60
    if any(j["state"] == "QUEUED" and "free RAM" in (j["reason"] or "") for j in jobs):
        eta = {}  # nobody knows when other programs give memory back
    for j in jobs:
        m, src = est(j)
        when = f"~{(now - j['started']) / 60:.0f}/{m:.0f} min" if j["state"] == "RUNNING" else (
            f"est {m:.0f} min ({src})" if j["state"] == "QUEUED" else "")
        start = f"  ~start {time.strftime('%H:%M', time.localtime(eta[j['id']]))}" if j["id"] in eta else ""
        out.append(f"  {j['state']:9} {j['id']}  p{j['priority']}{' GPU' if j['gpu'] else ''} {j['cpus']}c  {when}{start}  {j.get('reason') or (progress(j['id']) if j['state'] == 'RUNNING' else '')}")
    return out


def cmd_status(a: argparse.Namespace) -> int:
    if any(j["state"] not in TERMINAL for j in load()):  # a look never starts a daemon with nothing to do, and never waits for one
        ensure_daemon(wait=False)
    if a.json:
        print(json.dumps(render(a.all), ensure_ascii=False))
    else:
        print("\n".join(lines(a.all)))
    return 0


def cmd_wait(a: argparse.Namespace) -> int:
    ensure_daemon()
    deadline, shown = time.time() + a.timeout_min * 60 if a.timeout_min else None, None
    while True:
        ensure_daemon()  # cheap while it runs; a long wait must not outlive its daemon
        j = get(jp(a.id))
        if not j:
            print(f"no job {a.id}", file=sys.stderr)
            return 2
        if j["state"] in TERMINAL:
            print(f"{j['state']} {a.id} {j.get('reason') or ''}")
            return 0 if j["state"] == "DONE" else 1
        if deadline and time.time() > deadline:
            print(f"still {j['state']}: {j.get('reason') or ''}")
            return 124
        if (now := f"{j['state']} {progress(a.id) if j['state'] == 'RUNNING' else j.get('reason') or ''}") != shown:
            print(time.strftime("%H:%M ") + now, flush=True)
            shown = now
        time.sleep(5)


def look(memo: dict, now: float) -> dict[str, str]:
    """What `wake` can report as of now, key -> line. "done:" keys happened once; "now:" keys last while the condition does."""
    import watch  # platforms/watch.py; here only, the daemon and the wrappers do not need it
    jobs, found, since = load(), {}, memo.setdefault("from", now - LOOK_BACK_S)
    for j in jobs:
        if j["state"] in TERMINAL and (j.get("ended") or 0) >= since:
            found[f"done:{j['id']}"] = f"job {j['state']} {j['id']}: {j.get('reason') or 'exit 0'}"
    waiting = [j for j in jobs if j["state"] == "QUEUED" and not j["held"] and not j["idle_only"]]
    for j in waiting:
        waited = now - max(j["submitted"], j.get("not_before") or 0)
        if waited > QUEUED_LONG_S:
            found[f"now:queued:{j['id']}"] = f"job queued {waited / 60:.0f} min {j['id']}: {j.get('reason') or ''}"
    if not waiting or daemon_up():
        memo.pop("down_since", None)
    elif now - memo.setdefault("down_since", now) >= DOWN_S:  # not the moment in which a daemon is starting
        found["now:daemon"] = f"scheduler dead, {len(waiting)} job(s) waiting; `local_sched.py status` restarts it"
    if any(j["gpu"] and (j["state"] == "RUNNING" or j in waiting) for j in jobs) or not gpu_lock.card_free()[0]:
        memo.pop("idle_since", None)
    else:  # the clock is kept between runs; a GPU job that came and went meanwhile starts it again
        ended = max((j.get("ended") or 0 for j in jobs if j["gpu"] and j.get("started")), default=0)
        idle = memo["idle_since"] = max(memo.get("idle_since") or now, ended)
        if now - idle >= IDLE_GPU_S:
            found[f"now:idle:{idle:.0f}"] = f"GPU idle {(now - idle) / 60:.0f} min: nothing running or queued for it"
    for s in watch._states():
        name = f"{s['experiment']}.{s['arm']}"
        if s["done"] and s["updated"] >= since:
            text = s["alerts"][-1]["text"] if s["alerts"] else ""
            found[f"done:watch:{name}:{s['since']:.0f}"] = f"watch {s['state']} {name}: {text}"
        elif s["watcher_dead"]:
            found[f"now:watch:{name}:{s.get('pid')}:{s.get('pid_started')}"] = f"watcher dead {name}, last state {s['state']}"
    return found


def cmd_wake(a: argparse.Namespace) -> int:
    """Only reads scheduler and watcher state (never starts the daemon); writes its own memory of what it has told."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    path = Path(a.state) if a.state else ROOT / "wake.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        memo = get(path) or {}
        told = set(memo.get("told", []))
        found = look(memo, time.time())
        # a finished thing stays told; a condition is forgotten once it is seen to be over, so it can be told again
        memo["told"] = sorted({k for k in told if k.startswith("done:")} | set(found))
        put(path, memo)
        if news := [line for key, line in found.items() if key not in told]:
            print("\n".join(news))
            return 0
        time.sleep(a.interval)


def cmd_log(a: argparse.Namespace) -> int:
    try:
        print("\n".join((ROOT / "logs" / f"{a.id}.log").read_text(encoding="utf-8", errors="replace").splitlines()[-a.n:]))
    except OSError:
        print(f"no log for {a.id}", file=sys.stderr)
        return 2
    return 0


def cmd_request(a: argparse.Namespace) -> int:
    ensure_daemon()
    if not jp(a.id).exists():
        print(f"no job {a.id}", file=sys.stderr)
        return 2
    with open(jp(a.id, "req"), "a", encoding="utf-8") as f:  # after submit only the daemon writes the job file
        f.write(f"{a.verb} {getattr(a, 'n', '')}\n")
    return 0


def main() -> int:
    global ROOT
    if sys.argv[1:2] == ["_wrap"]:  # internal: the per-job wrapper, started by the daemon
        return wrap(sys.argv[2])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="verb", required=True)
    s = sub.add_parser("submit", help="queue a command (after --)")
    s.add_argument("--label", required=True)
    s.add_argument("--gpu", action="store_true", help="needs the whole card")
    s.add_argument("--gpu-mib", type=int, help="declared VRAM; killed above 1.25x growth")
    s.add_argument("--cpus", type=int, default=1, help="cores to reserve; also sets the thread-count variables")
    s.add_argument("--ram-gb", type=float, help="physical RAM it needs (a C1 run: 3.5); killed above 1.2x (default: reserve 2, no kill)")
    s.add_argument("--priority", type=int, default=5, choices=range(10), help="9 first")
    s.add_argument("--after", action="append", default=[], metavar="ID", help="start only after ID is DONE (else this job FAILs)")
    s.add_argument("--not-before", metavar="HH:MM|+90m|+2h")
    s.add_argument("--est-min", type=float, help="expected run time; short jobs start first and fill gaps (default: median of "
                   "earlier DONE runs with the same label, else 60)")
    s.add_argument("--max-wall-min", type=float, help="kill the job after this long")
    s.add_argument("--retries", type=int, default=0, help="requeues after a restart; the command must resume safely")
    s.add_argument("--resume-cmd", help='command to run instead after a memory preemption, e.g. "python train.py --resume" (forward slashes)')
    s.add_argument("--resume-ckpt", help="checkpoint path; after a memory preemption the job restarts with MOLGAP_RESUME_CKPT set to it, if it exists")
    s.add_argument("--cwd", default=os.getcwd())
    s.add_argument("--env", action="append", default=[], metavar="K=V")
    s.add_argument("command", nargs=argparse.REMAINDER)
    s.set_defaults(fn=cmd_submit)
    st = sub.add_parser("status", help="resources, running jobs, queue with reasons",
                        description="~start is a forecast from the estimates; it assumes the card is free now unless a scheduler job holds it.")
    st.add_argument("--all", action="store_true", help="also show every finished job (default: the last 4)")
    st.add_argument("--json", action="store_true", help="machine-readable job list")
    st.set_defaults(fn=cmd_status)
    w = sub.add_parser("wait", help="block until the job ends, printing each new pass (or log line) as it comes")
    w.add_argument("id", help="job id printed by submit")
    w.add_argument("--timeout-min", type=float, help="stop waiting after this long (exit 124); the job keeps running")
    w.set_defaults(fn=cmd_wait)
    wk = sub.add_parser("wake", help="block until anything needs a look (run in the background)",
                        formatter_class=argparse.RawDescriptionHelpFormatter, description="""\
Run in the background. It blocks, then prints what happened and exits 0, as soon as any of:
  a local job ends (DONE, FAILED, CANCELLED)
  the card is free and no GPU job is running or queued (held does not count) for 5 minutes
  a job has been queued for more than 30 minutes
  the scheduler daemon is dead while jobs wait
  a platforms/watch.py run (Colab, Modal) ends, or its watcher dies
Act, then start it again. Each event is told once (remembered in wake.json in the queue directory), so a restart
waits for something new; what happened while it was not running is told at the next start. It restarts nothing.
To keep the card busy, leave a `submit --gpu --priority 0` job queued as backlog: it starts when no higher job
can use the card, and is not paused once started. To wait for one job only, use `wait ID`.""")
    wk.add_argument("--interval", type=float, default=30, help="seconds between looks")
    wk.add_argument("--state", help="memory file (default: wake.json in the queue directory); one per watching session")
    wk.set_defaults(fn=cmd_wake)
    lg = sub.add_parser("log", help="tail the job's output")
    lg.add_argument("id", help="job id printed by submit")
    lg.add_argument("-n", type=int, default=40, help="last N lines (default 40)")
    lg.set_defaults(fn=cmd_log)
    desc = {"cancel": "queued job: removed; running job: its whole process tree is stopped (exit 130)",
            "hold": "keep a queued job from starting until released (a running job is unaffected)",
            "release": "let a held job start again",
            "bump": "set the priority of a queued job (0-9, 9 first); N is the new priority"}
    for name, text in desc.items():
        r = sub.add_parser(name, help=text.split(";")[0].split(":")[0], description=text)
        r.add_argument("id", help="job id printed by submit (see status)")
        if name == "bump":
            r.add_argument("n", type=int, choices=range(10), metavar="N")
        r.set_defaults(fn=cmd_request)
    sub.add_parser("shutdown-when-idle", help="last job: shut the PC down when all others end",
                   description="Queue a lowest-priority job that runs `shutdown /s /t 120` once nothing else is queued or "
                               "running and no other launcher uses the card. Only when the user asked for it.").set_defaults(fn=cmd_shutdown)
    d = sub.add_parser("daemon", help="(started automatically)",
                       description="The scheduling supervisor; every other command starts it if it is not running.")
    d.add_argument("--root"), d.add_argument("--gpu-lock")
    d.set_defaults(fn=lambda _: daemon())
    sub.add_parser("_loop").set_defaults(fn=lambda _: loop())
    a = ap.parse_args()
    if a.verb == "daemon":
        if a.root:  # the paths of the command that started us; children inherit them through the environment
            ROOT = Path(a.root)
            os.environ["MOLGAP_SCHED_DIR"] = a.root
        if a.gpu_lock:
            gpu_lock.LOCK = Path(a.gpu_lock)
            os.environ["MOLGAP_GPU_LOCK"] = a.gpu_lock
        (ROOT / "logs").mkdir(parents=True, exist_ok=True)
        (ROOT / "jobs").mkdir(exist_ok=True)
    if a.verb == "submit":
        a.command = a.command[1:] if a.command[:1] == ["--"] else a.command
        if not a.command:
            ap.error("submit needs a command after --")
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
