"""Watch one remote arm to its end: submit, poll, pull, stop, resume. Replaces every per-experiment watcher. State of all platforms: platforms/local/resources.py.

  watch.py run  --experiment experiments/<q> --repo-root . --arm <arm> --execute   (without --execute: the adapter's dry run)
  watch.py wait [--since EPOCH]   block (no timeout) until a new alert, a finished watch or a dead watcher; print one JSON line, exit 0
  watch.py show                   every watch state, one JSON line

One watcher per arm (locked); order between arms is `local_sched.py submit --after` (run exits 0 only on COMPLETE). Run
it as a CPU job there. It calls only `platforms/<platform>/adapter.py` verbs; the platform is experiment.json
platform.name or profile.platform (or --platform). State: <MOLGAP_ARTIFACT_ROOT or D:/molgap-artifacts>/watch/<experiment>.<arm>.json.
Pulls: watch/pull/<experiment>.<arm>/ (earlier runtimes: .old<n>); resume only from the last clean copy in watch/good/.

Rules: a runtime is stopped only after a clean pull (torn or blocked: alert, keep it until the cap) and counts as
stopped only when `stop` says STOPPED and status says LOST. PAUSED -> resume (give up if the checkpoint did not advance
since the last pause); a runtime at its wall_h is pulled, stopped and resumed the same way. LOST 3 polls in a row -> resume from the last clean copy (4 times at most). FAILED 2 polls, or a
heartbeat older than 120 s 3 polls -> one retry unless FAILED.json says {"retry": false}. No capacity -> next allowed
card, for window_h. An unconfirmed submission (RECONCILE, SUBMIT_UNKNOWN, killed mid-submit) is polled and adopted,
never resubmitted. Refused without a unit cap or a rate for every allowed card. Units add up over runtimes and restarts,
upload included. A finished watch is not run again: move its state file aside to do so (that also resets the units and
Modal's --resume; Colab still resumes from watch/good/).
Alerts: waiting_capacity (30 min), no_progress (45 min), reconcile, pull_failed, stop_failed, failed, complete, gave_up.

platforms/<platform>/platform.json "watch" keys: poll_s, pull_s (null = no mid-run pull), has_stop, arm_flag,
submit_flags, resume ("pulled": --resume-from the clean copy; "flag": --resume), fresh_destination, unit, rates
{card: units per hour}, window_h, wall_h (one runtime), resume_files (default), job_file and cap_key
(experiments/<q>/<job_file>: members.<arm>.<cap_key> unit cap, wall_h, resume_files), waiting_s, stall_s.
The adapter's dry run lists "gpus" (needed with rates) or gives "cap" and "worst" (units of one launch, without rates).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from molgap.platform_registry import platform_name  # noqa: E402

STALE_S, HEARTBEAT_S = 300, 30


def _root() -> Path:
    return Path(os.environ.get("MOLGAP_ARTIFACT_ROOT", "D:/molgap-artifacts")) / "watch"


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _alive(state: dict) -> bool:
    try:
        return abs(psutil.Process(state["pid"]).create_time() - state["pid_started"]) < 2
    except (psutil.Error, KeyError, ValueError):
        return False


def _lock(path: Path):
    """An exclusive lock that the OS drops when the process ends; None when another process holds it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


class Watch:
    def __init__(self, args):
        self.args, self.repo, arm = args, args.repo_root.resolve(), args.arm
        exp = self.repo / args.experiment
        platform = args.platform or platform_name(_read(exp / "experiment.json"))
        self.cfg = _read(self.repo / "platforms" / str(platform) / "platform.json").get("watch")
        if not self.cfg:
            raise SystemExit(f"no \"watch\" block for platform {platform!r} (experiment.json platform.name or profile.platform, or --platform)")
        job = _read(exp / self.cfg["job_file"]) if self.cfg.get("job_file") else {}
        member = (job.get("members") or {}).get(arm) or {}
        self.cap, self.worst, self.gpus, self.rates = member.get(self.cfg.get("cap_key")), 0, None, self.cfg.get("rates") or {}
        self.wall = member.get("wall_h") or job.get("wall_h") or self.cfg.get("wall_h")
        self.resume_files = [r.replace("{arm}", arm) for r in job.get("resume_files") or self.cfg.get("resume_files") or []]
        key = f"{exp.name}.{arm}"
        self.path, self.pulled, self.good = _root() / f"{key}.json", _root() / "pull" / key, _root() / "good" / key
        self.stopped, self.lock = threading.Event(), _lock(_root() / f"{key}.lock")
        if not self.lock:
            raise SystemExit(f"{key} is already watched")
        now = time.time()
        self.s = {"platform": platform, "experiment": exp.name, "arm": arm, "state": "NEW", "since": now, "account": None,
                  "gpu": None, "card": None, "cu_used": 0.0, "done": False, "alerts": [], "raised": [], "n": {}, "live": False,
                  "uncertain": False, "ran": False, "closing": None, "pulled": False, "pull_good": False, "paused_sig": None,
                  "waiting_since": None, "started": now, "seen": now, "last_pull": now, "tail": None, "tail_at": now,
                  **_read(self.path)}

    def save(self):
        self.s["updated"] = time.time()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.s, indent=1), encoding="utf-8")
        for _ in range(20):
            try:
                return os.replace(tmp, self.path)
            except OSError:  # a reader holds the file for a moment on Windows
                time.sleep(0.1)

    def heartbeat(self):
        """The file time shows the watcher lives, also while a submit or a pull takes hours."""
        while not self.stopped.wait(HEARTBEAT_S):
            try:
                os.utime(self.path)
            except OSError:
                pass

    def log(self, text):
        print(f"{time.strftime('%m-%d %H:%M:%S')} {self.s['experiment']}.{self.s['arm']} {text}", flush=True)

    def mark(self, state):
        if state != self.s["state"]:
            self.s.update(state=state, since=time.time())

    def count(self, key) -> int:
        self.s["n"][key] = self.s["n"].get(key, 0) + 1
        return self.s["n"][key]

    def reset(self, *keys):
        for key in keys:
            self.s["n"].pop(key, None)

    def alert(self, kind, text):
        """Once per episode; saved at once so that `wait` never misses it."""
        if kind not in self.s["raised"]:
            self.s["raised"].append(kind)
            self.s["alerts"].append({"t": time.time(), "kind": kind, "text": str(text)[:400]})
            self.log(f"ALERT {kind}: {str(text)[:400]}")
            self.save()

    def clear(self, *kinds):
        self.s["raised"] = [k for k in self.s["raised"] if k not in kinds]

    def finish(self, state, kind, text):
        self.mark(state)
        self.s.update(done=True, live=False, closing=None)
        self.clear(kind)
        self.alert(kind, text)

    def meter(self):
        """Units since the last look (watcher downtime included): a live runtime, or one kept by a failed start."""
        now = time.time()
        if (self.s["live"] or self.s["n"].get("starts")) and self.s["state"] != "LOST":
            self.s["cu_used"] += (now - self.s["seen"]) / 3600 * self.rates.get(self.s["card"], 0)
        self.s["seen"] = now

    def check_cap(self):
        """From the local clock, every cycle and in every state."""
        s, used = self.s, self.s["cu_used"]
        text = f"cap reached: used {used:.2f} of {self.cap} {self.cfg.get('unit')}"
        over = self.cap is not None and self.rates and used >= self.cap
        if not s["live"]:
            if over:
                self.give_up(text)
        elif self.cfg["has_stop"] and not s["pulled"]:
            if over and s["closing"] != "GIVE_UP":
                self.log(text)
                s.update(closing="GIVE_UP", reason=text)
            elif not s["closing"] and not s["uncertain"] and self.wall and time.time() - s["started"] >= self.wall * 3600:
                self.log(f"wall {self.wall} h reached: pull, stop, go on in a new runtime")
                s["closing"] = "WALL"

    def give_up(self, reason):
        """A runtime kept by a failed start still bills: it goes through the same pull and stop as any other."""
        if self.cfg["has_stop"] and self.s["n"].get("starts"):
            self.reset("starts")
            self.s.update(live=True, closing="GIVE_UP", pulled=False, reason=reason)
        else:
            self.finish("GAVE_UP", "gave_up", reason)

    def adapter(self, verb, *flags, timeout=7200) -> dict:
        command = [sys.executable, str(self.repo / "platforms" / self.s["platform"] / "adapter.py"), verb,
                   "--experiment", self.args.experiment, "--repo-root", str(self.repo),
                   *(["--arm", self.s["arm"]] if self.cfg.get("arm_flag") else []), *flags]
        try:
            done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
            return json.loads([line for line in done.stdout.splitlines() if line.strip()][-1])
        except (OSError, ValueError, IndexError, subprocess.SubprocessError) as exc:
            return {"ok": False, "next": f"{verb}: no answer ({type(exc).__name__}: {exc})"}

    def status(self) -> tuple[str, dict]:
        out = self.adapter("status", "--remote")
        state = out.get("state")
        return (state if state in ("RUNNING", "PAUSED", "COMPLETE", "FAILED", "LOST") else "UNKNOWN"), out

    def resume_flags(self) -> list[str]:
        if self.cfg.get("resume") == "flag":
            return ["--resume"] if self.s["ran"] else []
        self.recover_good()
        held = self.resume_files and all((self.good / r).is_file() for r in self.resume_files)
        return ["--resume-from", str(self.good)] if held else []

    def recover_good(self) -> Path:
        """good/ is swapped by renames; a watcher killed in between left the last clean copy in good.old."""
        old = self.good.with_name(self.good.name + ".old")
        if old.is_dir() and not self.good.is_dir():
            old.rename(self.good)
        return old

    def archive(self):
        if self.pulled.is_dir():  # an earlier runtime's files and markers must not judge the next one
            self.pulled.rename(self.pulled.with_name(f"{self.pulled.name}.old{time.time_ns()}"))

    def preflight(self) -> str | None:
        """Why this arm must not be submitted, from the adapter's dry run; None when it may."""
        dry = self.adapter("submit", *self.cfg.get("submit_flags", []), *self.resume_flags())
        if not dry.get("state"):
            raise RuntimeError(dry.get("next"))  # no answer: try again
        if dry["state"] != "DRY_RUN":
            return f"dry run: {dry.get('state')} {dry.get('next') or dry.get('error')}"
        self.gpus, self.worst = dry.get("gpus") or [], dry.get("worst") or 0
        self.cap = self.cap if self.cap is not None else dry.get("cap")
        if self.cap is None:
            return "no unit cap for this arm"
        if self.rates and (not self.gpus or any(card not in self.rates for card in self.gpus)):
            return f"no rate for a card of {self.gpus} in platform.json"
        return None if self.rates or self.worst else "no rate and no worst-case units of one launch"

    def submit(self) -> float:
        if self.gpus is None and (why := self.preflight()):
            self.gpus = None
            if self.s["n"].get("starts"):  # a kept runtime must not be left billing
                self.give_up(f"refused to start: {why}")
                return 0
            self.alert("gave_up", f"refused to start: {why}")
            raise SystemExit(1)
        s, poll, began = self.s, self.cfg["poll_s"], time.time()
        if not self.rates and s["cu_used"] + self.worst > self.cap:
            self.give_up(f"used {s['cu_used']} + this launch {self.worst} exceeds the cap {self.cap}")
            return 0
        card = self.gpus[s["n"].get("card", 0) % len(self.gpus)] if self.gpus else None
        flags = [*self.cfg.get("submit_flags", []), *(["--gpu", card] if card else []), *self.resume_flags()]
        self.archive()
        s.update(live=True, uncertain=True, card=card, gpu=card, started=began, seen=began, pull_good=False, pulled=False)
        self.mark("SUBMITTING")  # on disk before the call: a killed watcher polls, it never resubmits
        self.save()
        out = self.adapter("submit", *flags, "--execute", timeout=9 * 3600)
        state, why, now = out.get("state"), out.get("next") or out.get("error"), time.time()
        self.log(f"submit {card or ''}: {state} {str(why)[:200]}")
        if state in ("NO_CAPACITY", "BLOCKED"):
            s["seen"] = now  # nothing was created
        else:
            self.meter()
        if state not in ("NO_CAPACITY", "BLOCKED", "FAILED"):
            if state == "SUBMITTED":  # the wall starts with the job; staging is already in the units
                s["started"] = now
            if out.get("gpu") in self.rates:  # a kept runtime may hold another card than the one asked for
                s["card"] = out["gpu"]
            s.update(ran=True, uncertain=state != "SUBMITTED", last_pull=now, tail=None, tail_at=now, waiting_since=None,
                     account=out.get("account") or s["account"], cu_used=s["cu_used"] + (0 if self.rates else self.worst))
            self.reset("starts", "gone", "unsure")
            self.clear("waiting_capacity")
            self.mark("SUBMITTED" if state == "SUBMITTED" else "RECONCILE")
            return poll
        s.update(live=False, uncertain=False)
        if state == "NO_CAPACITY":
            self.mark("WAITING")
            s["waiting_since"] = s["waiting_since"] or now
            waited = now - s["waiting_since"]
            if waited >= self.cfg.get("waiting_s", 1800):
                self.alert("waiting_capacity", f"no runtime for {waited / 60:.0f} min: {why}")
            if waited > self.cfg.get("window_h", 14) * 3600:
                self.give_up(f"no capacity within the window: {why}")
            return 0 if self.gpus and self.count("card") % len(self.gpus) else poll
        if state == "FAILED" and self.count("starts") < 4:
            self.mark("START_FAILED")
        else:
            self.give_up(f"submit {state}: {why}")
        return poll

    def pull(self) -> bool:
        """True after a clean pull; only then is the resume copy replaced. A failed pull never replaces a good one."""
        dest = self.pulled
        if self.cfg.get("fresh_destination"):
            dest = dest.with_name(dest.name + ".new")
            shutil.rmtree(dest, ignore_errors=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        out = self.adapter("retrieve", "--destination", str(dest), "--execute", *(["--keep-running"] if self.cfg["has_stop"] else []))
        good = out.get("state") == "RETRIEVED" and not out.get("torn")
        self.log(f"pull: {out.get('state')} job={out.get('job_state')} torn={out.get('torn')} {str(out.get('next'))[:200]}")
        if good:
            if dest != self.pulled:
                self.archive()
                dest.rename(self.pulled)
            if self.resume_files and all((self.pulled / r).is_file() for r in self.resume_files):
                part = self.good.with_name(self.good.name + ".new")
                shutil.rmtree(part, ignore_errors=True)
                for rel in self.resume_files:
                    (part / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(self.pulled / rel, part / rel)
                old = self.recover_good()
                if self.good.is_dir():
                    shutil.rmtree(old, ignore_errors=True)
                    self.good.rename(old)
                part.rename(self.good)
            elif self.s["closing"] == "PAUSED" and self.resume_files:
                good = False  # a pause without its checkpoint: the runtime holds the only copy
            self.s["last_pull"] = time.time()
        self.s["pull_good"] = good
        return good

    def stop(self) -> bool:
        reply = self.adapter("stop", "--execute")
        state, out = self.status()
        if state != "LOST" and not (out.get("active") is False and reply.get("state") == "STOPPED"):
            self.reset("gone")
            return False
        return reply.get("state") == "STOPPED" or self.count("gone") >= 3

    def again(self, kind, limit, why):
        """A new runtime for the same arm, `limit` times per kind."""
        if self.count(kind) > limit:
            return self.finish("GAVE_UP", "gave_up", f"{why} ({kind} {limit + 1} times)")
        self.log(f"new runtime: {why}")
        self.s.update(live=False, closing=None, pulled=False)
        self.reset("pull", "gone", "fails", "dead")
        self.clear("failed", "no_progress", "pull_failed", "stop_failed")

    def close(self) -> float:
        """A runtime at its end: clean pull, then stop, then judge. Each step is retried until it holds."""
        s, why, poll = self.s, self.s["closing"], self.cfg["poll_s"]
        if not s["pulled"]:
            if self.pull():
                s["pulled"] = True
                self.mark("PULLED_TERMINAL")
                self.clear("pull_failed")
                self.reset("gone")
                self.save()  # on disk before stop: a restart must not take a stopped, finished job for a lost one
            elif why != "GIVE_UP" and (self.cfg["has_stop"] or why != "FAILED"):
                if self.cfg["has_stop"] and self.status()[0] == "LOST":
                    if self.count("gone") >= 3:
                        self.again("lost", 4, f"runtime lost before the {why} results were pulled")
                        return 0
                else:
                    self.reset("gone")
                self.alert("pull_failed", f"{why} but the pull is torn or blocked; the runtime is kept until the cap")
                return min(self.count("pull"), 4) * poll
        if self.cfg["has_stop"] and not self.stop():
            self.alert("stop_failed", f"{why}: stop is unconfirmed, the runtime may still bill")
            return poll
        self.clear("stop_failed")
        s.update(live=False, closing=None, pulled=False)
        if why == "COMPLETE" or (why in ("GIVE_UP", "WALL") and self.finished_files()):
            self.finish("COMPLETE", "complete", f"pulled to {self.pulled}")
        elif why == "GIVE_UP" and not self.finished_files():
            kept = "pulled and stopped" if s["pull_good"] else "stopped WITHOUT a clean pull"
            self.finish("GAVE_UP", "gave_up", f"{s.get('reason')}; {kept}")
        elif why in ("PAUSED", "WALL"):
            held = [r for r in self.resume_files if (self.pulled / r).is_file()]
            sig = [hashlib.sha256((self.pulled / r).read_bytes()).hexdigest() for r in held]
            if sig == s["paused_sig"]:
                self.finish("GAVE_UP", "gave_up", "two runtimes ended and the checkpoint did not advance")
            else:
                s["paused_sig"] = sig
                self.again("paused", 20, why.lower())
        elif any(_read(d / "FAILED.json").get("retry") is False for d in (self.pulled, self.pulled / s["arm"])):
            self.finish("FAILED", "gave_up", "FAILED.json says retry false")
        else:
            self.again("failed", 1, "job failed")
        return 0

    def finished_files(self) -> bool:
        """A cleanly pulled exit code 0 with completion.json: the job ended well, whatever became of the runtime."""
        try:
            code = (self.pulled / ".job/exit_code").read_text(encoding="utf-8").strip()
        except OSError:
            return False
        return self.s["pull_good"] and code == "0" and any(
            (d / "completion.json").is_file() for d in (self.pulled, self.pulled / self.s["arm"]))

    def poll(self) -> float:
        (state, out), poll, now = self.status(), self.cfg["poll_s"], time.time()
        s, detail = self.s, out.get("detail") or {}
        beat_dead = state in ("RUNNING", "UNKNOWN") and detail.get("exit_code") is None and (detail.get("alive_age") or 0) > 120
        if not beat_dead:
            self.reset("dead")
        elif self.count("dead") >= 3:
            state = "FAILED"
            s["n"]["fails"] = 1  # already seen three times
        if state != "LOST":
            self.reset("gone")
        s["gpu"] = detail.get("gpu") or s["gpu"]
        self.mark(state)
        self.log(f"{state} gpu={s['gpu']} used={s['cu_used']:.2f} :: {str(detail.get('log_tail') or out.get('next'))[-160:]!r}")
        if s["uncertain"]:
            if state in ("UNKNOWN", "LOST"):
                if self.count("unsure") >= 3:
                    self.alert("reconcile", f"submission unconfirmed and no job seen ({state}): check the platform; not resubmitting")
                return poll
            s.update(uncertain=False, ran=True)
            self.clear("reconcile")
        if state == "LOST":
            if self.count("gone") >= 3:
                if self.finished_files():
                    s["live"] = False
                    self.finish("COMPLETE", "complete", f"pulled to {self.pulled}")
                else:
                    self.again("lost", 4, "runtime lost")
            return poll
        if state != "FAILED":
            self.reset("fails")
        if state in ("COMPLETE", "PAUSED") or (state == "FAILED" and self.count("fails") >= 2):
            if state == "FAILED":
                self.alert("failed", detail.get("log_tail") or out.get("next"))
            s.update(closing=state, pulled=False)
            return 0
        if state == "RUNNING" and detail.get("log_tail") != s["tail"]:
            s.update(tail=detail.get("log_tail"), tail_at=now)
            self.clear("no_progress")
        if now - s["tail_at"] >= self.cfg.get("stall_s", 2700):
            self.alert("no_progress", f"{state}, nothing new for {(now - s['tail_at']) / 60:.0f} min: {out.get('next')}")
        if state == "RUNNING" and self.cfg.get("pull_s") is not None and now - s["last_pull"] >= self.cfg["pull_s"]:
            self.pull()
        return poll

    def cycle(self) -> float:
        self.meter()
        self.check_cap()
        if self.s["done"]:
            return 0
        return self.close() if self.s["closing"] else self.poll() if self.s["live"] else self.submit()


def run(args) -> int:
    watch = Watch(args)
    try:
        return _run(args, watch)
    finally:
        watch.stopped.set()
        watch.lock.close()


def _run(args, watch) -> int:
    if not args.execute:
        dry = watch.adapter("submit", *watch.cfg.get("submit_flags", []), *watch.resume_flags())
        cap = watch.cap if watch.cap is not None else dry.get("cap")
        hours = {c: round(cap / watch.rates[c], 1) for c in dry.get("gpus") or [] if cap and watch.rates.get(c)}
        print(json.dumps({**dry, "cap": cap, "unit": watch.cfg.get("unit"), "hours_within_cap": hours, "next": "commit, then the same command with --execute"
                          if dry.get("state") == "DRY_RUN" else dry.get("next")}))
        return 0
    if watch.s["done"]:
        watch.log(f"finished before as {watch.s['state']}: not run again (move {watch.path} aside to do so)")
        return 0 if watch.s["state"] == "COMPLETE" else 1
    watch.s.update(pid=os.getpid(), pid_started=psutil.Process().create_time())
    watch.clear("gave_up")
    watch.save()
    threading.Thread(target=watch.heartbeat, daemon=True).start()
    while not watch.s["done"]:
        try:
            pause = watch.cycle()
            watch.reset("errors")
        except Exception:  # an unpolled runtime keeps billing: never die on one bad cycle
            watch.log("cycle error: " + traceback.format_exc()[-600:])
            pause = watch.cfg["poll_s"]
            if watch.count("errors") >= 10:
                watch.alert("no_progress", "the watcher cycle keeps failing: " + traceback.format_exc()[-300:])
        watch.save()
        if not watch.s["done"]:
            time.sleep(pause)
    return 0 if watch.s["state"] == "COMPLETE" else 1


def _states() -> list[dict]:
    states = []
    for path in sorted(_root().glob("*.json")):
        if state := _read(path):
            state["updated"] = max(state.get("updated", 0), path.stat().st_mtime)
            state["watcher_dead"] = not state["done"] and (not _alive(state) or time.time() - state["updated"] > STALE_S)
            states.append(state)
    return states


def wait(args) -> int:
    since = time.time() if args.since is None else args.since
    fresh = lambda s: args.since is None or s["updated"] + STALE_S > args.since  # an older death was already reported
    while True:
        now, states, name = time.time(), _states(), lambda s: f"{s['experiment']}.{s['arm']}"
        found = {"alerts": [{"watch": name(s), **a} for s in states for a in s["alerts"] if a["t"] > since],
                 "finished": [{"watch": name(s), "state": s["state"]} for s in states if s["done"] and s["updated"] > since],
                 "watcher_dead": [name(s) for s in states if s["watcher_dead"] and fresh(s)]}
        idle = all(s["done"] or s["watcher_dead"] for s in states)
        if any(found.values()) or idle:
            print(json.dumps({"since": now, "idle": idle, **found}))
            return 0
        time.sleep(args.interval)


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="verb", required=True)
    p = sub.add_parser("run", help="watch one arm to its end (exit 0 only on COMPLETE)")
    p.add_argument("--experiment", required=True, help="experiments/<q>")
    p.add_argument("--repo-root", type=Path, required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--platform", help="default: experiment.json platform.name or profile.platform")
    p.add_argument("--execute", action="store_true", help="really submit and spend; without it only the adapter's dry run")
    w = sub.add_parser("wait", help="block until something needs a look")
    w.add_argument("--since", type=float, help="report alerts after this epoch (default now); pass the printed \"since\" next time")
    w.add_argument("--interval", type=float, default=15, help="seconds between looks")
    sub.add_parser("show", help="full watch states, one JSON line (all platforms: platforms/local/resources.py)")
    args = ap.parse_args(argv)
    if args.verb == "show":
        print(json.dumps([{**s, "alerts": s["alerts"][-5:]} for s in _states()]))
        return 0
    return {"run": run, "wait": wait}[args.verb](args)


if __name__ == "__main__":
    raise SystemExit(main())
