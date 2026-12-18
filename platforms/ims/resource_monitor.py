"""Opt-in scheduler snapshot."""
from pathlib import Path
import subprocess
import sys


def collect(alert):
    run = subprocess.run([sys.executable, str(Path(__file__).with_name("check_queue.py"))], capture_output=True, text=True,
                         encoding="utf-8", errors="replace", timeout=90, check=False)
    return [], (run.stdout.strip() or f"no output (exit {run.returncode})").splitlines()[:14]
