"""Argument parser of the local experiment CLI."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .common.io import _safe_local
from .common.wire import canonical_json


_DEFAULT_RECEIPT = Path("D:/molgap-artifacts/retirement/baseline_receipt.json")


class _Parser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **dict(kwargs, allow_abbrev=False))

    def error(self, message):  # an unknown command must not list the hidden plumbing commands
        raise ValueError("unknown command; run '-- --help' for the command list" if message.startswith("argument <command>: invalid choice") else message)

    def print_help(self, file=None):
        print(canonical_json({"help": self.format_help()}), file=file or sys.stdout)


def _local(value: str) -> Path:
    path = Path(value).absolute()
    # Reuse the launch boundary: no network, traversal, link or reparse paths.
    _safe_local(path)
    return path


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="platforms/local/run.py --",
        description="Local MolGap experiment CLI (no submission or scientific authority). "
                    "Run '<command> --help' for flags (see docs/operations/LIFECYCLE_MAP.md).",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="<command>")
    imported = commands.add_parser("import-closure", help="Import one closed experiment's evidence into the checked-out parent branch")
    imported.add_argument("--repo-root", required=True, type=_local)
    imported.add_argument("--experiment", required=True, help="directory name under experiments/")
    imported.add_argument("--source-branch", required=True)
    imported.add_argument("--apply", action="store_true", help="default: list the paths only")
    imported.add_argument("--baseline-receipt", type=_local, default=_DEFAULT_RECEIPT)
    who = commands.add_parser("whoami", help="read-only: environment, disk, GPU, adapters", description="One-line environment, disk, GPU, and adapter summary.")
    who.add_argument("--profile", type=_local, default=Path("D:/molgap-machine-profile.json"))
    sub = commands.add_parser("submit", help="validate and submit; dry-run unless --execute; refuses finished experiments", description="Validate spec and submit via platform adapter (dry-run by default).")
    sub.add_argument("--experiment", required=True)
    sub.add_argument("--allow-idle-gpu", action="store_true")
    sub.add_argument("--cpu-test", action="store_true", help="route test on CPU only; accepted only for a config with top-level cpu_test true, which in turn needs this flag")
    sub.add_argument("--dry-run", action="store_true", help="explicit form of the default: validate only, submit nothing")
    sub.add_argument("--resume", action="store_true", help="continue a paused run on any platform; the adapter reads the pause markers itself")
    st = commands.add_parser("status", help="read-only: arm states (local unless --remote)", description="Query arm statuses via platform adapter and fold job state.")
    st.add_argument("--experiment", required=True)
    st.add_argument("--retrieved-root", type=_local)
    st.add_argument("--remote", action="store_true")
    ret = commands.add_parser("retrieve", help="fetch arm outputs and build evidence pack; dry-run unless --execute", description="Retrieve arm outputs via platform adapter and build evidence_pack.json (dry-run by default).")
    ret.add_argument("--experiment", required=True)
    ret.add_argument("--destination", required=True, type=_local)
    close = commands.add_parser("close", help="close one experiment: --execute registers, --execute --push archives and pushes; dry-run without", description="Close one experiment in two steps (dry-run by default). --execute registers: RML terminal, index and a local commit of the closure files. --execute --push then merges or archives, removes the worktree, runs the closure gate and pushes. Nothing is pushed without --push.")
    close.add_argument("--experiment", required=True)
    close.add_argument("--verdict", required=True, choices=("KEEP", "STOP", "INCONCLUSIVE"))
    close.add_argument("--route", choices=("archive",), help="INCONCLUSIVE closes only with --route archive")
    close.add_argument("--branch", help="experiment branch to merge; its worktree is removed")
    close.add_argument("--push", action="store_true", help="with --execute: after registering, merge/archive and push (needs the user's yes)")
    for flag in ("--retrieved-root", "--trajectory", "--terminal"):
        close.add_argument(flag, type=_local)
    close.add_argument("--baseline-receipt", type=_local, default=_DEFAULT_RECEIPT)
    close.add_argument("--remote", default="origin")
    close.add_argument("--target-branch", default="molgap-desktop", help="branch a KEEP closure merges into (route tests close into a scratch clone's branch)")
    reindex = commands.add_parser("reindex", help="list unindexed experiment folders in experiments/README.md; --rml also rebuilds RML derived files and the vault", description="Add each experiments/<q>/ the index does not name (dry-run unless --execute). --rml rebuilds research_memory/derived and refreshes the vault from the primary checkout.")
    reindex.add_argument("--rml", action="store_true")
    for command, executes in ((who, 0), (sub, 1), (st, 0), (ret, 1), (close, 1), (reindex, 1)):
        command.add_argument("--repo-root", type=_local, default=Path.cwd())
        command.add_argument("--verbose", action="store_true")
        if executes: command.add_argument("--execute", action="store_true")
    return parser
