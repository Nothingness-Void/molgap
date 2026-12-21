"""Build a source-only Colab archive with molgap importable from PYTHONPATH=."""

import argparse
import gzip
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPERIMENT = HERE.relative_to(ROOT)
REFERENCE = EXPERIMENT.parent / "pcqm_tgt_neural_dist_500k_20261204"
EXPERIMENT_FILES = (
    "train_config.json", "packed_store.py", "train_325m_tgt.py", "build_colab_code_bundle.py", "verify_local.py",
)


def source_files():
    package = ROOT / "src" / "molgap"
    if not package.is_dir():
        package = ROOT / "molgap"
    if not (package / "__init__.py").is_file():
        raise FileNotFoundError("Could not locate the molgap source package")
    for path in sorted(package.rglob("*.py")):
        yield path, path.relative_to(package.parent)
    for folder, names in ((REFERENCE, ("models.py", "noise.py", "sidecar.py")), (EXPERIMENT, EXPERIMENT_FILES)):
        for name in names:
            yield ROOT / folder / name, folder / name


def build(output):
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    try:
        with temporary.open("wb") as stream, gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                for source, target in source_files():
                    entry = tarfile.TarInfo(target.as_posix())
                    entry.size = source.stat().st_size
                    with source.open("rb") as data:
                        archive.addfile(entry, data)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "colab_code.tar.gz")
    args = parser.parse_args(argv)
    print(build(args.output))


if __name__ == "__main__":
    main()
