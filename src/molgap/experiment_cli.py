"""Local experiment CLI: each verb is a thin call into a platform adapter or the closer."""
from __future__ import annotations

from contextlib import redirect_stdout
import sys

from .common.wire import canonical_json
from .experiment_cli_close import _cmd_close, _cmd_import_closure, _cmd_reindex
from .experiment_cli_parser import _parser
from .experiment_cli_platform import _cmd_retrieve, _cmd_status, _cmd_submit, _cmd_whoami

_COMMANDS = {"import-closure": _cmd_import_closure, "submit": _cmd_submit, "status": _cmd_status,
             "retrieve": _cmd_retrieve, "close": _cmd_close, "reindex": _cmd_reindex,
             "whoami": lambda args: _cmd_whoami(args.repo_root, args.profile)}


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
        # Keep any library diagnostics off the machine-readable output channel.
        with redirect_stdout(sys.stderr):
            result, code = _COMMANDS[args.command](args)
        print(canonical_json(result))
        return code
    except Exception as exc:
        print(canonical_json({"status": "ERROR", "error": {"type": type(exc).__name__, "message": str(exc)}}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
