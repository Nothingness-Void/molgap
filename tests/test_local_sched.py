"""Local scheduler: memory preemption and resume, daemon supervision, outside GPU users, locks, status speed.

Every test uses a temporary queue directory and fake GPU/process readings; the few real processes are tiny and are
stopped by the test that started them."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import psutil
import pytest

PLATFORM = Path(__file__).resolve().parents[1] / "platforms" / "local"
sys.path.insert(0, str(PLATFORM))
import gpu_lock  # noqa: E402
import local_sched as ls_module  # noqa: E402

CODE_WATCHDOG = "import sys; print('MemoryError: Watchdog: host RAM 91.0% > 85%', file=sys.stderr); sys.exit(1)"


@pytest.fixture
def sched(tmp_path, monkeypatch):
    ls = ls_module
    for key, value in {"MOLGAP_SCHED_DIR": tmp_path, "MOLGAP_GPU_LOCK": tmp_path / "gpu.lock", "MOLGAP_SCHED_NO_DAEMON": "1"}.items():
        monkeypatch.setenv(key, str(value))
    monkeypatch.setattr(ls, "ROOT", tmp_path)
    monkeypatch.setattr(ls, "TICK", 0)
    monkeypatch.setattr(ls.gpu_lock, "LOCK", tmp_path / "gpu.lock")
    monkeypatch.setattr(ls.gpu_lock, "card_free", lambda: (True, "idle"))
    host = {"pct": 40, "available": 64}  # what the scheduler believes about this machine's RAM
    real = ls.psutil.virtual_memory()
    monkeypatch.setattr(ls.psutil, "virtual_memory", lambda: real._replace(
        total=64 * 2**30, available=host["available"] * 2**30, percent=host["pct"]))
    monkeypatch.setattr(ls, "time", types.SimpleNamespace(**{**{k: getattr(time, k) for k in dir(time)}, "sleep": lambda s: time.sleep(min(s, 0.1))}))
    (tmp_path / "jobs").mkdir()
    (tmp_path / "logs").mkdir()

    def submit(label, code, *opts):
        known = set(tmp_path.glob("jobs/*.json"))
        code = "print(1)\n" + code  # a job that prints nothing counts as failed
        monkeypatch.setattr(sys, "argv", ["x", "submit", "--label", label, *opts, "--", "python", "-c", code])
        assert ls.main() == 0
        (new,) = set(tmp_path.glob("jobs/*.json")) - known
        return new.stem

    def run_once(jid):
        """Start the job the way the daemon would (real wrapper code, this process), then let the daemon reap it."""
        job = ls.get(ls.jp(jid))
        for ext in ("exit", "run", "stop"):
            ls.jp(jid, ext).unlink(missing_ok=True)
        job.update(state="RUNNING", started=time.time(), wrapper_pid=os.getpid(), wrapper_ct=psutil.Process().create_time())
        ls.put(ls.jp(jid), job)
        ls.wrap(jid)
        ls.reap([ls.get(ls.jp(jid))])
        return ls.get(ls.jp(jid))

    return types.SimpleNamespace(ls=ls, submit=submit, run_once=run_once, host=host, root=tmp_path,
                                 state=lambda jid: ls.get(ls.jp(jid)), log=lambda jid: (tmp_path / "logs" / f"{jid}.log").read_text(encoding="utf-8"))


def test_memory_watchdog_exit_is_preempted_not_failed(sched):
    """W2: a job stopped by its own host-RAM watchdog (log text) goes back to the queue; a program error fails, also when host RAM was >= 85% but the log has no watchdog text."""
    dog, crash, hot = sched.submit("dog", CODE_WATCHDOG), sched.submit("crash", "raise SystemExit(3)"), sched.submit("hot", "raise SystemExit(1)")
    one = sched.run_once(dog)
    assert one["state"] == "QUEUED" and one["preempts"] == 1 and "preempted" in one["reason"] and "rc" not in one
    two = sched.run_once(crash)
    assert two["state"] == "FAILED" and two["rc"] == 3 and not two.get("preempts")
    sched.host["pct"] = 91  # no watchdog text: high RAM alone is a real error
    three = sched.run_once(hot)
    assert three["state"] == "FAILED" and three["rc"] == 1 and not three.get("preempts")


def test_preempted_job_waits_for_ram_resumes_and_fails_after_three(sched):
    """W3: waits for free RAM; resumes by command, by checkpoint, or from scratch (logged); dependents wait; the 4th preemption fails."""
    ls = sched.ls
    scratch = sched.submit("scratch", "import os; print('FRESH'); " + CODE_WATCHDOG)
    child = sched.submit("child", "pass", f"--after={scratch}")
    for n in (1, 2, 3):
        job = sched.run_once(scratch)
        assert job["state"] == "QUEUED" and job["preempts"] == n
    sched.host["available"] = 5  # 2 GB + 15% of 64 GB + 2 GB are needed after a preemption
    ls.admit(ls.load(), [], time.time())
    assert sched.state(scratch)["state"] == "QUEUED" and "free RAM" in sched.state(scratch)["reason"]
    assert sched.state(child)["state"] == "QUEUED" and sched.state(child)["reason"] == f"after {scratch}"  # not failed with it
    last = sched.run_once(scratch)
    assert last["state"] == "FAILED" and "giving up" in last["reason"]
    ls.admit(ls.load(), [], time.time())
    assert sched.state(child)["state"] == "FAILED" and "dependency" in sched.state(child)["reason"]
    assert sched.log(scratch).count("FRESH") == 4 and sched.log(scratch).count("starting from scratch") == 3

    sched.host["available"] = 64
    ckpt = sched.root / "ck.pt"
    ckpt.write_text("x")
    code = "import os, sys; print('CKPT' if os.environ.get('MOLGAP_RESUME_CKPT') else 'FRESH'); " + CODE_WATCHDOG
    with_ckpt = sched.submit("withckpt", code, f"--resume-ckpt={ckpt}")
    assert sched.run_once(with_ckpt)["state"] == "QUEUED"
    sched.run_once(with_ckpt)
    assert "CKPT" in sched.log(with_ckpt) and "checkpoint" in sched.log(with_ckpt)
    with_cmd = sched.submit("withcmd", CODE_WATCHDOG, '--resume-cmd=python -c "print(\'RESUMED\')"')
    assert sched.run_once(with_cmd)["state"] == "QUEUED"
    assert sched.run_once(with_cmd)["state"] == "DONE" and "RESUMED" in sched.log(with_cmd)


def test_the_daemon_command_line_carries_the_queue_and_lock_paths(sched, monkeypatch):
    """U2: WMI drops the environment; without the paths a test or second queue would start a daemon on the real one."""
    monkeypatch.delenv("MOLGAP_SCHED_NO_DAEMON")
    seen = []
    monkeypatch.setattr(sched.ls.subprocess, "Popen", lambda args, **kw: seen.append(args) or types.SimpleNamespace(poll=lambda: 0))
    t0 = time.time()
    sched.ls.ensure_daemon(wait=False)
    assert time.time() - t0 < 1 and f'--root "{sched.root}"' in seen[0][-1] and f'--gpu-lock "{sched.root / "gpu.lock"}"' in seen[0][-1]


def _stop_daemon(root: Path) -> None:
    for name in ("daemon.beat", "daemon.super"):
        info = ls_module.get(root / name) or {}
        try:
            p = psutil.Process(info["pid"])
            for c in p.children(recursive=True):
                c.kill()
            p.kill()
        except (KeyError, psutil.Error):
            pass


def _wait(check, seconds=40):
    end = time.time() + seconds
    while time.time() < end:
        if value := check():
            return value
        time.sleep(0.2)
    raise AssertionError("timed out")


def test_daemon_supervisor_restarts_a_killed_loop_and_keeps_the_queue(sched):
    """U2: the loop is killed from outside; the supervisor logs it and starts a new loop; job files and a half-applied request survive."""
    waiting = sched.submit("waits", "pass", "--not-before=+300m")
    job_file = sched.ls.jp(waiting)
    (sched.root / "jobs" / f"{waiting}.proc").write_text("hold \n")  # the daemon died after taking this request, before applying it
    before = job_file.read_text(encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "MOLGAP_SCHED_NO_DAEMON"}
    sup = subprocess.Popen([sys.executable, "-X", "utf8", str(PLATFORM / "local_sched.py"), "daemon", "--root", str(sched.root),
                            "--gpu-lock", str(sched.root / "gpu.lock")], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        first = _wait(lambda: (sched.ls.get(sched.root / "daemon.beat") or {}).get("pid"))
        assert _wait(lambda: sched.state(waiting)["held"]) and not list((sched.root / "jobs").glob("*.proc"))
        psutil.Process(first).kill()
        second = _wait(lambda: (b := (sched.ls.get(sched.root / "daemon.beat") or {}).get("pid")) not in (None, first) and b)
        assert psutil.pid_exists(second)
        log = (sched.root / "daemon.log").read_text(encoding="utf-8")
        assert "starting it again" in log and "died without a clean exit" in log
        assert json.loads(job_file.read_text(encoding="utf-8"))["state"] == "QUEUED" and sched.state(waiting)["label"] == "waits"
        assert json.loads(before)["id"] == waiting
    finally:
        _stop_daemon(sched.root)
        sup.kill()


def test_forecast_counts_gpu_processes_outside_the_scheduler(sched, monkeypatch):
    """W4/U7: a job started outside the scheduler holds the card; ~start moves out, the scheduler's own processes do not count."""
    ls, now = sched.ls, time.time()
    running, queued = sched.submit("running", "pass", "--gpu", "--est-min=5"), sched.submit("next", "pass", "--gpu", "--est-min=5")
    ls.put(ls.jp(running), {**sched.state(running), "state": "RUNNING", "started": now - 60})
    ls.put(ls.jp(running, "run"), {"pid": 1, "ct": 0, "child": os.getpid(), "child_ct": 0})  # this process stands in for the job's command
    jobs = [{"pid": os.getpid(), "age_s": 60, "cmd": "python train_own.py"}, {"pid": 777, "age_s": 2400, "cmd": "python elsewhere/train_x.py"}]
    monkeypatch.setattr(ls.gpu_lock, "jobs", lambda: jobs)
    monkeypatch.setattr(ls.gpu_lock, "compute_apps", lambda: [(os.getpid(), 500), (778, None)])  # WDDM: memory column is [N/A]
    monkeypatch.setattr(ls.gpu_lock, "used_mib", lambda: 6000)
    seen = ls.snapshot_external([sched.state(running)])
    assert sorted(p["pid"] for p in seen) == [777, 778]
    assert "external GPU use" in (sched.root / "daemon.log").read_text(encoding="utf-8")
    text = "\n".join(ls.lines())
    assert "outside the scheduler" in text and "elsewhere/train_x.py" in text
    later = {time.strftime("%H:%M", time.localtime(t)) for t in (now + 1800, now + 1860, time.time() + 1800)}
    assert next(line for line in ls.lines() if queued in line).split("~start ")[1][:5] in later
    ls.put(sched.root / "external_gpu.json", {"at": now - 1000, "procs": seen})  # a snapshot from a dead daemon is not believed
    assert "outside the scheduler" not in "\n".join(ls.lines())


def test_compute_apps_reads_na_and_failed_queries(monkeypatch):
    out = types.SimpleNamespace(stdout="1234, [N/A]\n5678, 512\n[N/A], 3\n")
    monkeypatch.setattr(gpu_lock.subprocess, "run", lambda *a, **k: out)
    assert gpu_lock.compute_apps() == [(1234, None), (5678, 512)]
    monkeypatch.setattr(gpu_lock.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError()))
    assert gpu_lock.compute_apps() == [] and gpu_lock.used_mib() is None


def test_empty_or_failed_process_query_counts_as_idle(tmp_path, monkeypatch):
    """W1: an empty process list or an empty/garbled nvidia-smi answer must read as idle, never as busy."""
    monkeypatch.setattr(gpu_lock, "LOCK", tmp_path / "none.lock")
    monkeypatch.setattr(gpu_lock.psutil, "process_iter", lambda attrs=None: iter(()))
    for stdout in ("", "\n", "N/A", "garbage"):
        monkeypatch.setattr(gpu_lock.subprocess, "run", lambda *a, _o=stdout, **k: types.SimpleNamespace(stdout=_o))
        assert gpu_lock.jobs() == [] and gpu_lock.used_mib() is None and gpu_lock.card_free() == (True, "idle")
    monkeypatch.setattr(gpu_lock.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(subprocess.TimeoutExpired("nvidia-smi", 20)))
    assert gpu_lock.card_free() == (True, "idle")


def test_a_failed_first_vram_reading_is_not_a_zero_baseline(sched, monkeypatch):
    """W1: the wrapper took used_mib() or 0 as its baseline; one failed reading made the desktop's 1.4 GB look like job growth."""
    readings = iter([None] + [1400] * 1000)
    monkeypatch.setattr(sched.ls.gpu_lock, "used_mib", lambda: next(readings))
    job = sched.submit("small", "import time; time.sleep(1.0)", "--gpu", "--gpu-mib=100")
    done = sched.run_once(job)
    assert done["state"] == "DONE", done


def test_fresh_empty_lock_is_held_and_old_empty_lock_is_stale(tmp_path, monkeypatch):
    """N2: a lock file that is created but not yet written is being taken, not abandoned."""
    lock = tmp_path / "gpu.lock"
    monkeypatch.setattr(gpu_lock, "LOCK", lock)
    lock.write_text("")
    assert gpu_lock.holder() == (0, "starting") and gpu_lock.acquire("other") is False and lock.read_text() == ""
    old = time.time() - 60
    os.utime(lock, (old, old))
    assert gpu_lock.holder() is None and gpu_lock.acquire("other") is True and lock.read_text().split()[0] == str(os.getpid())


def _job_object_with(process: subprocess.Popen):
    """A Windows job object that kills its members when closed: what the agent's shell does to its children at session end."""
    k = ctypes.windll.kernel32

    class Basic(ctypes.Structure):
        _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("LimitFlags", ctypes.c_uint32), ("c", ctypes.c_size_t),
                    ("d", ctypes.c_size_t), ("e", ctypes.c_uint32), ("f", ctypes.c_size_t), ("g", ctypes.c_uint32), ("h", ctypes.c_uint32)]

    class Extended(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("Io", ctypes.c_uint64 * 6), ("m", ctypes.c_size_t * 4)]

    k.CreateJobObjectW.restype = ctypes.c_void_p
    k.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    k.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    k.TerminateJobObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    job, info = k.CreateJobObjectW(None, None), Extended()
    info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not k.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)) or not k.AssignProcessToJobObject(job, int(process._handle)):
        pytest.skip("cannot put a process in a job object here")
    return lambda: k.TerminateJobObject(job, 1)


def test_daemon_survives_the_session_that_started_it(sched):
    """N6: ensure_daemon runs inside a job object that is then torn down (the agent session ending); the daemon stays up."""
    code = (f"import sys, time; sys.path.insert(0, {str(PLATFORM)!r}); time.sleep(1.5); import local_sched as ls; ls.ensure_daemon(); "
            "print('up', ls.daemon_up(), flush=True); time.sleep(120)")
    env = {k: v for k, v in os.environ.items() if k != "MOLGAP_SCHED_NO_DAEMON"}
    session = subprocess.Popen([sys.executable, "-c", code], env=env, stdout=subprocess.PIPE, text=True)
    try:
        end_session = _job_object_with(session)
        assert session.stdout.readline().strip() == "up True"
        supervisor = ls_module.get(sched.root / "daemon.super")["pid"]
        end_session()
        session.wait(timeout=15)
        time.sleep(1)
        assert psutil.pid_exists(supervisor) and sched.ls.daemon_up()
    finally:
        session.kill()
        _stop_daemon(sched.root)


def test_status_is_fast_and_an_empty_queue_starts_no_daemon(sched, monkeypatch, capsys):
    """N7: a look takes under 2 s, starts nothing when there is no work, and never waits for a daemon start when there is."""
    asked = []
    monkeypatch.setattr(sched.ls, "ensure_daemon", lambda wait=True: asked.append(wait))
    monkeypatch.setattr(sys, "argv", ["x", "status"])
    t0 = time.time()
    assert sched.ls.main() == 0 and time.time() - t0 < 2 and asked == []
    sched.submit("pending", "pass", "--gpu", "--not-before=+300m")
    asked.clear()
    monkeypatch.setattr(sys, "argv", ["x", "status"])
    t0 = time.time()
    assert sched.ls.main() == 0 and time.time() - t0 < 2 and asked == [False]
    assert "pending" in capsys.readouterr().out


def test_submit_refuses_reserved_rows_and_queues_nothing(sched, monkeypatch, capsys):
    (sched.root / "config.json").write_text('{"row_stop": 3746620}', encoding="utf-8")
    for extra in (["--", "python", "train.py", "--train-rows", "3378606"], ["--env", "DATA=shards/shard_0067.pt", "--", "python", "train.py"],
                  ["--cwd", str(sched.root), "--", "python", "train.py", "--config", "config.json"]):
        monkeypatch.setattr(sys, "argv", ["x", "submit", "--label", "bad-rows", *extra])
        assert sched.ls.main() == 2 and "tail holdout" in capsys.readouterr().err
    assert not list(sched.root.glob("jobs/*.json"))
    sched.submit("fine", "pass", "--env", "ROWS=3250000")


def test_wake_tells_each_event_once_and_keeps_the_idle_clock(sched, monkeypatch, capsys):
    ls, root, now = sched.ls, sched.root, time.time()
    monkeypatch.setenv("MOLGAP_ARTIFACT_ROOT", str(root))
    monkeypatch.setattr(ls.gpu_lock, "card_free", lambda: (True, "idle"))
    done = sched.submit("ran", "pass", "--gpu")
    ls.put(ls.jp(done), {**sched.state(done), "state": "DONE", "started": now - 90, "ended": now - 30})

    def wake(at):
        monkeypatch.setattr(ls.time, "time", lambda: at)
        naps = []
        monkeypatch.setattr(ls.time, "sleep", lambda s: naps.append(s) if len(naps) < 2 else (_ for _ in ()).throw(TimeoutError))
        monkeypatch.setattr(sys, "argv", ["x", "wake"])
        try:
            assert ls.main() == 0
        except TimeoutError:
            pass  # still waiting after three looks
        return capsys.readouterr().out

    assert f"job DONE {done}" in wake(now)
    assert wake(now + 1) == ""  # a restart does not report it again
    assert "GPU idle 5 min" in wake(now + 301) and wake(now + 600) == ""
    queued = sched.submit("later", "pass", "--gpu")
    ls.put(ls.jp(queued), {**sched.state(queued), "submitted": now - 2000})
    text = wake(now + 700)
    assert f"queued 45 min {queued}" in text and "scheduler dead" not in text  # dead only after DOWN_S
    assert "scheduler dead" in wake(now + 730) and wake(now + 740) == ""
    ls.put(ls.jp(queued), {**sched.state(queued), "state": "FAILED", "started": now + 750, "ended": now + 800, "reason": "exit 1"})
    (root / "watch").mkdir()
    state = {"experiment": "e", "arm": "a", "done": False, "state": "RUNNING", "since": now, "alerts": [], "pid": 1, "pid_started": 0}
    (root / "watch" / "e.a.json").write_text(json.dumps(state), encoding="utf-8")
    text = wake(now + 900)
    assert f"job FAILED {queued}: exit 1" in text and "watcher dead e.a" in text
    assert "GPU idle 5 min" in wake(now + 1201)  # a new idle spell after the job, timed from the look at +900
    (root / "watch" / "e.a.json").write_text(json.dumps({**state, "done": True, "state": "COMPLETE"}), encoding="utf-8")
    assert "watch COMPLETE e.a" in wake(time.time())


def test_a_reused_pid_is_neither_counted_nor_killed(sched, monkeypatch):
    """A job's short-lived helper ends and another program gets its pid: not the job's memory, and nothing of it is killed."""
    hold = ("import subprocess, sys, time; c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            "x = bytearray(300_000_000); print(c.pid, flush=True); time.sleep(60)")
    stranger = subprocess.Popen([sys.executable, "-c", hold], stdout=subprocess.PIPE, text=True)
    pid_file, gone = sched.root / "helper.pid", sched.root / "helper.gone"
    real = psutil.Process

    def process(pid=None):  # once the helper has ended, its pid leads to the other program
        if gone.exists() and pid == int(pid_file.read_text()):
            return real(stranger.pid)
        return real(pid)

    try:
        theirs = real(int(stranger.stdout.readline()))
        monkeypatch.setattr(sched.ls, "psutil", types.SimpleNamespace(**{**vars(sched.ls.psutil), "Process": process}))
        code = ("import pathlib, subprocess, sys, time; h = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(3)']); "
                f"pathlib.Path({str(pid_file)!r}).write_text(str(h.pid)); h.wait(); pathlib.Path({str(gone)!r}).touch(); time.sleep(3)")
        done = sched.run_once(sched.submit("watcher", code, "--ram-gb=0.15"))
        assert done["state"] == "DONE" and done["ram_seen_gb"] < 0.15, done
        assert theirs.is_running() and stranger.poll() is None
    finally:
        for p in [*real(stranger.pid).children(recursive=True), stranger] if stranger.poll() is None else []:
            p.kill()


def test_local_scheduler_orders_chains_limits_and_cancels_real_jobs(sched):
    """Real wrapper processes, fake card: priority and shortest-first order, gap filling, dependencies, RAM limit, cancel, hold."""
    ls, submit, state = sched.ls, sched.submit, sched.state

    def settle(*ids):
        for _ in range(1000):  # real processes start slowly on a loaded machine
            ls.tick()
            if all(state(i)["state"] in ls.TERMINAL for i in ids):
                return
            time.sleep(0.3)
        raise AssertionError({i: state(i) for i in ids})

    low, high = submit("low", "pass", "--gpu", "--priority=3"), submit("high", "pass", "--gpu", "--priority=9")
    child, bad = submit("child", "pass", f"--after={low}"), submit("bad", "raise SystemExit(3)")
    orphan = submit("orphan", "pass", f"--after={bad}")
    hog = submit("hog", "b = bytearray(400 * 2**20); import time; time.sleep(60)", "--ram-gb=0.1")
    held, sleeper = submit("held", "pass", "--priority=9"), submit("sleeper", "import time; time.sleep(60)")
    ls.cmd_request(argparse.Namespace(id=held, verb="hold"))
    settle(low, high, child, bad, orphan, hog)
    assert state(high)["started"] < state(low)["started"] and state(low)["state"] == state(high)["state"] == "DONE"
    assert state(child)["state"] == "DONE" and state(child)["started"] >= state(low)["ended"]
    assert state(bad)["rc"] == 3 and "dependency" in state(orphan)["reason"] and state(orphan)["state"] == "FAILED"
    assert state(hog)["state"] == "FAILED" and "RAM" in state(hog)["reason"]
    assert state(held)["state"] == "QUEUED" and state(held)["reason"] == "held"
    ls.cmd_request(argparse.Namespace(id=sleeper, verb="cancel"))
    ls.cmd_request(argparse.Namespace(id=held, verb="cancel"))
    settle(sleeper, held)
    assert state(sleeper)["state"] == state(held)["state"] == "CANCELLED"
    # shortest first within a priority; a short GPU job fills the gap before a reserved job, a long one does not
    big, small = submit("big", "pass", "--gpu", "--est-min=500"), submit("small", "pass", "--gpu", "--est-min=5")
    settle(small, big)
    assert state(small)["started"] < state(big)["started"]
    late = submit("late", "pass", "--gpu", "--priority=9", "--not-before=+60m", "--est-min=5")
    quick, slow = submit("quick", "pass", "--gpu", "--est-min=5"), submit("slow", "pass", "--gpu", "--est-min=120")
    settle(quick)
    assert state(slow)["state"] == "QUEUED" and "behind GPU job" in state(slow)["reason"]
    assert ls.estimator(ls.load())(state(low))[1] == "history of 1"
    for jid in (late, slow):
        ls.cmd_request(argparse.Namespace(id=jid, verb="cancel"))
    settle(late, slow)
    # neither a shorter follow-up nor a held job may keep the card from the job ahead of it
    parked = submit("parked", "pass", "--gpu", "--priority=9")
    ls.cmd_request(argparse.Namespace(id=parked, verb="hold"))
    first = submit("first", "pass", "--gpu", "--est-min=280")
    follow_up = submit("follow", "pass", "--gpu", "--est-min=120", f"--after={first}")
    settle(first, follow_up)
    assert state(follow_up)["state"] == "DONE" and state(parked)["state"] == "QUEUED"
    ls.cmd_request(argparse.Namespace(id=parked, verb="cancel"))
    settle(parked)
