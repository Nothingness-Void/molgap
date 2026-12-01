"""Assemble the self-contained script that Kaggle reads as its kernel entry."""
import argparse
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def build(output):
    metadata = (HERE / "kernel-metadata.json").read_bytes()
    entry = json.loads(metadata)["code_file"]
    source = (HERE.parent / "model.py").read_bytes() + b"\n\n" + (HERE.parent / "run.py").read_bytes()
    compile(source, entry, "exec")
    output.mkdir(parents=True, exist_ok=False)
    (output / entry).write_bytes(source)
    (output / "kernel-metadata.json").write_bytes(metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
