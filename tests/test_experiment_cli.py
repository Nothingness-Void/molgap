"""The command line answers with one JSON line, refuses the unknown, and never guesses a shortened flag."""
import json

import pytest

from molgap import experiment_cli as cli
from molgap.common.wire import canonical_json


@pytest.mark.parametrize("command", [None, *cli._COMMANDS])
def test_help(capsys, command):
    with pytest.raises(SystemExit) as error:
        cli.main(([command] if command else []) + ["--help"])
    assert error.value.code == 0
    output = capsys.readouterr().out
    assert output == canonical_json(json.loads(output)) + "\n"
    assert "usage:" in json.loads(output)["help"]


@pytest.mark.parametrize("args", [["no-such-command"], ["close", "--experiment", "experiments/q", "--exec"]])
def test_unknown_or_shortened_input_is_an_error_line(capsys, args):
    assert cli.main(args) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "ERROR"
