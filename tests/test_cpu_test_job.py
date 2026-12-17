"""platforms/cpu_test_job.py: a paused-and-resumed run ends with the weights an uninterrupted run reaches."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "platforms"))
import cpu_test_job as job  # noqa: E402


def test_pause_then_resume_equals_an_uninterrupted_run(tmp_path):
    fast = ["--steps", "60", "--step-seconds", "0.001"]
    assert job.main(["--out", str(tmp_path / "a"), *fast]) == 0
    assert job.main(["--out", str(tmp_path / "b"), *fast, "--pause-after-seconds", "0.01"]) == 2
    assert (tmp_path / "b/PAUSED.json").is_file() and (tmp_path / "b/last_checkpoint.pt").is_file()
    assert job.main(["--out", str(tmp_path / "b"), *fast, "--pause-after-seconds", "0.01"]) == 0  # a resume ignores the one-time pause
    read = lambda d: json.loads((tmp_path / d / "completion.json").read_text())["weights_sha256"]  # noqa: E731
    assert read("a") == read("b") and not (tmp_path / "b/PAUSED.json").exists()
