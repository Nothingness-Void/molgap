"""Build a deterministic, source-only IMS archive rooted at code/."""

import argparse
import gzip
import io
from pathlib import Path
import tarfile

from run_support import ims_path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPERIMENT = HERE.relative_to(ROOT)
EXPERIMENT_FILES = (
    "README.md", "build_cells_325m.py", "build_ims_bundle.py", "cells.py", "cells_325m.pbs",
    "demol3d.py", "ims_env.sh", "m1_models.py", "noise.py", "packed_cells.py", "packed_store.py",
    "run_support.py", "sidecar.py", "stage2_demol3d.pbs", "stage3_demol3d.pbs", "train_325m_demol3d.py",
    "train_config.json", "verify_local.py",
)


def source_files():
    package = ROOT / "src/molgap"
    if not (package / "__init__.py").is_file():
        raise FileNotFoundError(package / "__init__.py")
    sources = [path for path in package.rglob("*") if path.suffix in (".py", ".md") and path.is_file()]
    sources.extend(HERE / name for name in EXPERIMENT_FILES)
    for path in sorted(sources, key=lambda p: p.relative_to(ROOT).as_posix()):
        yield path, path.relative_to(ROOT)


def build(output):
    output = ims_path(Path(output).absolute(), output=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = ims_path(output.with_name(f".{output.name}.tmp"), output=True)
    try:
        with temporary.open("wb") as stream, gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as zipped:
            with tarfile.open(fileobj=zipped, mode="w") as archive:
                for source, target in source_files():
                    data = ims_path(source).read_bytes()
                    script = source.suffix in (".sh", ".pbs")
                    if script and b"\r" in data:
                        raise ValueError(f"IMS launch script must use LF: {source}")
                    entry = tarfile.TarInfo(target.as_posix())
                    entry.size = len(data)
                    entry.mode = 0o755 if script else 0o644
                    archive.addfile(entry, io.BytesIO(data))
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "demol3d_ims_code.tar.gz")
    args = parser.parse_args()
    print(build(args.output))


if __name__ == "__main__":
    main()
