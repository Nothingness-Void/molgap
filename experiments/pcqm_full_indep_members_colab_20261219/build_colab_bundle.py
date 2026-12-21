"""Source-only Colab archive: the registered bundle plus tgt_compat.py. Same deterministic gzip as the registered builder."""
import argparse
import gzip
from pathlib import Path
import sys
import tarfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pcqm_tgt_325m_s2s3_colab_20261207"))
import build_colab_code_bundle as registered  # noqa: E402

OWN = ("tgt_compat.py",)


def entries():
    yield from registered.source_files()
    for name in OWN:
        yield HERE / name, (HERE.relative_to(registered.ROOT) / name)


def build(output):
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    try:
        with temporary.open("wb") as stream, gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as packed:
            with tarfile.open(fileobj=packed, mode="w") as archive:
                for source, target in entries():
                    entry = tarfile.TarInfo(target.as_posix())
                    entry.size = source.stat().st_size
                    with source.open("rb") as data:
                        archive.addfile(entry, data)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "colab_code.tar.gz")
    print(build(parser.parse_args().output))
