"""Experiment path, output locking, and process telemetry."""

from contextlib import contextmanager
import os
from pathlib import Path
import sys

BOUNDARY = Path("/lustre/home/users/sm2/chou")
RUN_ROOT = BOUNDARY / "molgap-tgt-325m-demol3d-20261207"


def ims_path(path, *, output=False):
    path = Path(path)
    if os.environ.get("MOLGAP_DEMOL3D_IMS") == "1":
        root = RUN_ROOT if output else BOUNDARY
        resolved = path.resolve()
        if resolved != path or not resolved.is_relative_to(root) or resolved == root:
            raise ValueError(f"Path escapes the IMS experiment contract: {path}")
        if output:
            temporary = path.with_name(f".{path.name}.tmp")
            if temporary.resolve() != temporary:
                raise ValueError(f"IMS atomic output resolves through a symlink: {temporary}")
    return path


@contextmanager
def lock_output(directory):
    directory = ims_path(directory, output=True)
    directory.mkdir(parents=True, exist_ok=True)
    path = ims_path(directory / ".run.lock", output=True)
    with path.open("a+b") as lock:
        if sys.platform == "win32":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            from fcntl import LOCK_EX, LOCK_NB, flock
            flock(lock, LOCK_EX | LOCK_NB)
        yield


def peak_host_bytes():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class MemoryCounters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "peak_working_set", "working_set", "peak_paged_pool", "paged_pool",
                    "peak_nonpaged_pool", "nonpaged_pool", "pagefile", "peak_pagefile")]

        counters = MemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.K32GetProcessMemoryInfo.argtypes = (
            wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD)
        if not kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError()
        return counters.peak_working_set
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
