"""Serialize local RTX 5060 extraction and split-call smoke against the shared lock."""

import argparse
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
LOCK = Path("D:/molgap-artifacts/.rtx5060.lock")
ROOT = HERE.parents[1]


def pid_alive(pid):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(0x00100000, False, pid)
    if not handle:
        return ctypes.get_last_error() != 87  # ERROR_INVALID_PARAMETER for a nonexistent PID.
    try:
        return kernel.WaitForSingleObject(handle, 0) != 0
    finally:
        kernel.CloseHandle(handle)


@contextmanager
def exclusive_gpu():
    waiting = False
    while True:
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                stat = LOCK.stat()
                if time.time() - stat.st_mtime > 30 * 60:
                    raw = LOCK.read_text().strip()
                    saved = json.loads(raw) if raw.startswith("{") else raw.split()[0]
                    pid = int(saved["pid"] if isinstance(saved, dict) else saved)
                    if pid > 0 and not pid_alive(pid) and LOCK.stat() == stat:
                        LOCK.unlink()
                        continue
            except (FileNotFoundError, IndexError, KeyError, ValueError, PermissionError):
                pass
            if not waiting:
                print(f"Waiting for {LOCK}", flush=True)
                waiting = True
            time.sleep(5)
        else:
            break
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(json.dumps({"pid": os.getpid(), "time": time.time()}))
        print(f"Acquired {LOCK}", flush=True)
        yield
    finally:
        LOCK.unlink()
        print(f"Released {LOCK}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("extract", "smoke"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path)
    args = parser.parse_args()
    with exclusive_gpu():
        if args.mode == "extract":
            # The retained teacher imports its frozen source in an isolated child.
            bootstrap = ("import sys,runpy; sys.path.insert(0,sys.argv[1]); "
                         "sys.argv=sys.argv[2:]; runpy.run_path(sys.argv[0],run_name='__main__')")
            subprocess.run([sys.executable, "-I", "-c", bootstrap, str(HERE),
                            str(HERE / "extract_targets.py"), str(args.train), str(args.output / "targets")],
                           check=True)
        else:
            if args.dev is None:
                parser.error("smoke requires --dev")
            args.output.joinpath("smoke-fp32").mkdir(exist_ok=True)
            command = [sys.executable, str(ROOT / "platforms/local/run.py"), "--script",
                       (HERE / "train.py").relative_to(ROOT).as_posix(), "--",
                       "--dev", str(args.dev), "--output", str(args.output / "smoke-fp32")]
            for arms in ("scratch,uniform_3d_ccmd", "q1_gated_3d_ccmd,random_15pct_3d_ccmd"):
                subprocess.run([*command, "--train", str(args.train), "--targets", str(args.output / "targets"),
                                "--smoke", "--resume", "--arms", arms], check=True, cwd=ROOT)
            subprocess.run([*command, "--finalize-only", "--smoke"], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
