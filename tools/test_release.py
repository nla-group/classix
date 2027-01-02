"""Regression tests for version checks and the local release candidate validator."""
import io
from pathlib import Path
import tarfile
import tempfile
import unittest
import zipfile

from check_release import (CYTHON_MODULES, EXPECTED, NATIVE, PROJECT, ROOT,
                           check, check_tag, source_version)


VERSION = source_version((ROOT / "classix/__init__.py").read_bytes())
PREFIX = f"{PROJECT}-{VERSION}"
METADATA = f"Name: {PROJECT}\nVersion: {VERSION}\n".encode()


def make_sdist(directory, *, omit=None):
    files = ["setup.py", "pyproject.toml", "classix/spmv.cpp", "classix/_merge_ed.pxi",
             "tools/check_wheel.py", "tools/check_release.py",
             "tests/test_cluster_centers.py", "tests/test_euclidean_merge.py",
             "tests/test_sklearn.py"]
    files.extend(f"classix/{name}.pyx" for name in CYTHON_MODULES)
    contents = dict.fromkeys(files, b"")
    contents["classix/__init__.py"] = f"__version__ = '{VERSION}'".encode()
    contents["PKG-INFO"] = METADATA
    if omit is not None:
        del contents[omit]
    with tarfile.open(directory / f"{PREFIX}.tar.gz", "w:gz") as archive:
        for name, data in contents.items():
            entry = tarfile.TarInfo(f"{PREFIX}/{name}")
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))


def make_wheel(directory, py, platform, modules=NATIVE, metadata=METADATA):
    platform = platform.replace("manylinux_", "manylinux_2_28_").replace("macosx_", "macosx_11_0_")
    suffix = ".pyd" if platform.startswith("win") else ".so"
    path = directory / f"{PREFIX}-{py}-{py}-{platform}.whl"
    with zipfile.ZipFile(path, "w") as archive:
        for module in modules:
            archive.writestr(module + suffix, b"fixture")
        archive.writestr(f"{PREFIX}.dist-info/METADATA", metadata)
    return path


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        make_sdist(self.directory)

    def test_tag_and_branch(self):
        check_tag(VERSION, f"refs/tags/v{VERSION}")
        check_tag(VERSION, "refs/heads/master")
        with self.assertRaisesRegex(ValueError, "does not match"):
            check_tag(VERSION, "refs/tags/v0.0.1")

    def test_full_matrix(self):
        self.assertEqual(len(EXPECTED), 33)
        check(self.directory, VERSION, sdist_only=True)
        for py, platform in EXPECTED:
            make_wheel(self.directory, py, platform)
        check(self.directory, VERSION)

    def test_stale_source(self):
        with self.assertRaisesRegex(ValueError, "Unexpected source"):
            check(self.directory, "0.0.1")

    def test_missing_cluster_center_tests(self):
        make_sdist(self.directory, omit="tests/test_cluster_centers.py")
        with self.assertRaisesRegex(ValueError, "tests/test_cluster_centers"):
            check(self.directory, VERSION, sdist_only=True)

    def test_missing_targets(self):
        make_wheel(self.directory, "cp314", "win_amd64")
        with self.assertRaisesRegex(ValueError, "Missing wheels"):
            check(self.directory, VERSION)

    def test_incomplete_binary(self):
        make_wheel(self.directory, "cp312", "win_arm64", modules=NATIVE - {"spmv"})
        with self.assertRaisesRegex(ValueError, "spmv"):
            check(self.directory, VERSION)

    def test_stale_wheel(self):
        path = make_wheel(self.directory, "cp39", "macosx_arm64")
        path.rename(path.with_name(path.name.replace(VERSION, "0.0.1")))
        with self.assertRaisesRegex(ValueError, "Unexpected wheel"):
            check(self.directory, VERSION)

    def test_wrong_metadata(self):
        make_wheel(self.directory, "cp39", "macosx_arm64", metadata=b"Name: other\nVersion: 0\n")
        with self.assertRaisesRegex(ValueError, "metadata"):
            check(self.directory, VERSION)

    def test_unrepaired_linux_wheel(self):
        make_wheel(self.directory, "cp311", "linux_x86_64")
        with self.assertRaisesRegex(ValueError, "platform"):
            check(self.directory, VERSION)

    def test_duplicate_target(self):
        path = make_wheel(self.directory, "cp311", "macosx_x86_64")
        path.with_name(path.name.replace("11_0", "12_0")).write_bytes(path.read_bytes())
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            check(self.directory, VERSION)

    def test_unrelated_file(self):
        (self.directory / "stale.zip").touch()
        with self.assertRaisesRegex(ValueError, "unrelated"):
            check(self.directory, VERSION)
