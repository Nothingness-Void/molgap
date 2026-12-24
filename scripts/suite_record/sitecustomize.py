"""Records what each test reaches, in the pytest process and its Python children (see scripts/suite_select.py).

Every record is a (bucket, item) line. A bucket is a test id, a shared fixture, or a repo module while it is being
imported; an item is a function run ``c:file:line``, a module reached ``m:``, a file read ``p:`` or a folder listed ``d:``.
"""
import builtins
import json
import os
import subprocess
import sys
import threading

OUT = os.environ.get("MOLGAP_SUITE_RECORD")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
context = os.environ.get("MOLGAP_SUITE_CTX", "")
seen, written, paths = {}, set(), {}


def relative(path):
    """Repo-relative name, also for a file inside a temporary copy of the repo; None for anything else."""
    path = os.path.abspath(path)  # before the cache: a relative name means another file after a chdir
    if path not in paths:
        name, found = path.replace("\\", "/"), None
        if name.lower().startswith(ROOT.replace("\\", "/").lower() + "/"):
            found = name[len(ROOT) + 1:]
        elif "site-packages" not in name:
            for marker in ("/src/molgap/", "/platforms/"):
                tail = name[name.rfind(marker) + 1:] if marker in name else ""
                if tail and os.path.exists(os.path.join(ROOT, tail)):
                    found = tail
        if found and (found.startswith((".git/", ".venv/", ".pytest_cache/", "scripts/suite_record"))
                      or "__pycache__" in found):
            found = None
        paths[path] = found
    return paths[path]


def note(bucket, item):
    if bucket and (bucket, item) not in written:
        written.add((bucket, item))
        os.write(LOG, (json.dumps([bucket, item]) + "\n").encode())


def importing(frame):
    """The repo module whose import is running this frame, if any."""
    while frame:
        if frame.f_code.co_name == "<module>" and frame.f_globals.get("__name__") != "__main__":
            name = relative(frame.f_code.co_filename)
            if name:
                return name
        frame = frame.f_back


def record(frame, item):
    module = importing(frame)
    note(context, item)
    if module:
        note(module, item)


def switch(bucket):
    global context
    previous, context = context, bucket
    os.environ["MOLGAP_SUITE_CTX"] = bucket
    seen.clear()
    return previous


def _profile(frame, event, arg):
    if event == "call" and id(frame.f_code) not in seen:
        code = seen[id(frame.f_code)] = frame.f_code
        name = None if code.co_filename.startswith("<") else relative(code.co_filename)
        if name:
            record(frame, f"m:{name}" if code.co_name == "<module>" else f"c:{name}:{code.co_firstlineno}")


def _audit(event, args):
    if event not in ("open", "os.listdir", "os.scandir", "sqlite3.connect"):
        return
    frame = sys._getframe().f_back
    if frame is None or frame.f_code.co_filename.startswith("<frozen") or frame.f_code.co_filename.endswith("linecache.py"):
        return  # the interpreter's own opens, imports and tracebacks are not data reads; raising here would fail the open
    target = os.getcwd() if args[0] is None else args[0]
    if not isinstance(target, (str, bytes, os.PathLike)) or (event == "open" and set("wax") & set(str(args[1]))):
        return
    name = relative(os.fsdecode(target))
    if name is not None:
        record(frame, ("d:" if event.startswith("os.") else "p:") + name.rstrip("/"))


def _import(name, globals=None, locals=None, fromlist=(), level=0, _real=builtins.__import__):
    module = _real(name, globals, locals, fromlist, level)
    if globals and relative(globals.get("__file__") or HERE):
        frame = sys._getframe().f_back
        parts = (module.__name__ if fromlist else name).split(".")
        full = [".".join(parts[:i + 1]) for i in range(len(parts))]
        for target in full + [f"{full[-1]}.{part}" for part in fromlist or ()]:
            found = relative(getattr(sys.modules.get(target), "__file__", None) or HERE)
            if found:
                note(importing(frame) or context, f"m:{found}")
    return module


def _popen(self, args, *rest, _real=subprocess.Popen.__init__, **kwargs):
    words = [str(w) for w in args] if isinstance(args, (list, tuple)) else str(args).split()
    program = os.path.basename(words[0]).lower() if words else ""
    if program.startswith("python"):
        flags = iter(words[1:])
        for word in flags:
            if word in ("-c", "-m") or not word.startswith("-"):
                break
            if word in ("-X", "-W"):
                next(flags, None)
            elif not word.startswith("--") and set("ISE") & set(word):
                note(context, "isolated")  # cannot be followed, so the test always runs
    elif program.startswith("git") and {"ls-files", "grep", "archive"} & set(words):
        where = words[words.index("-C") + 1] if "-C" in words[:-1] else str(kwargs.get("cwd") or os.getcwd())
        if relative(os.path.join(where, "x")):  # git reads the checkout where no hook can see
            note(context, "d:+" if "ls-files" in words else "d:*")  # names only, or contents too
    if not rest:  # also with env=None: a test may have replaced PYTHONPATH in os.environ
        env = dict(os.environ if kwargs.get("env") is None else kwargs["env"])
        env.update(MOLGAP_SUITE_RECORD=OUT, MOLGAP_SUITE_CTX=context,
                   PYTHONPATH=os.pathsep.join(filter(None, [HERE, env.get("PYTHONPATH")])))
        kwargs["env"] = env
    _real(self, args, *rest, **kwargs)


if OUT:
    LOG = os.open(os.path.join(OUT, f"{os.getpid()}-{os.urandom(4).hex()}.jsonl"), os.O_WRONLY | os.O_CREAT | os.O_APPEND)
    builtins.__import__ = _import
    subprocess.Popen.__init__ = _popen
    sys.addaudithook(_audit)
    threading.setprofile(_profile)
    sys.setprofile(_profile)
