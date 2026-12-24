"""Unpack, import-isolation and canonical-JSON guards of the release bootstrap."""
import io
import tarfile

import pytest

from molgap import experiment_preflight as pf


@pytest.mark.parametrize("raw", [b'{"x":1,"x":1}', b'{ "x": 1 }', b'{"x":NaN}', b'{}\n'])
def test_noncanonical_rejected(raw):
    with pytest.raises(ValueError):
        pf._load(raw)


@pytest.mark.parametrize("kind", [tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.CHRTYPE,
                                  tarfile.BLKTYPE, tarfile.FIFOTYPE, tarfile.DIRTYPE, "duplicate", "escape"])
def test_extraction_rejects_unsafe_members(tmp_path, kind):
    package, root = tmp_path / "package", tmp_path / "source"
    package.mkdir()
    root.mkdir()
    with tarfile.open(package / "source.tar.gz", "w:gz") as archive:
        member = tarfile.TarInfo("../escape" if kind == "escape" else "src/file.py")
        if kind in {"duplicate", "escape"}:
            member.size = 1
            archive.addfile(member, io.BytesIO(b"x"))
            if kind == "duplicate":
                archive.addfile(member, io.BytesIO(b"x"))
        else:
            member.type = kind
            archive.addfile(member)
    with pytest.raises(ValueError):
        pf._unpack(package, root)
    assert not (tmp_path / "escape").exists()


def test_host_origin_pollution_rejected(tmp_path):
    # The pytest interpreter already imported the host package. It must not be
    # usable as a family execution interpreter, even with a valid root argument.
    with pytest.raises(ImportError, match="Host import pollution"):
        pf._origins(tmp_path)
    with pytest.raises(ImportError):
        pf._PackageOnly(tmp_path).find_spec("molgap")
