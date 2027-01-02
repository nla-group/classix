"""Check release inputs and artifacts without importing or publishing CLASSIX."""
import argparse
import ast
from email.parser import BytesParser
import os
from pathlib import Path
import tarfile
import zipfile

from packaging.utils import parse_sdist_filename, parse_wheel_filename
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
PROJECT = "classixclustering"
CYTHON_MODULES = (
    "aggregate_ed_c", "aggregate_ed_cm", "merge_ed_cm", "merge_ed_cm_win",
    "aggregate_md_cm", "merge_md_cm", "aggregate_td_cm", "merge_td_cm",
)
NATIVE = {"classix/" + name for name in CYTHON_MODULES} | {"spmv"}
PLATFORMS = {"manylinux_x86_64", "manylinux_aarch64", "macosx_x86_64",
             "macosx_arm64", "win_amd64", "win_arm64"}
EXPECTED = {
    (f"cp3{minor}", platform)
    for minor in range(9, 15)
    for platform in PLATFORMS
    if platform != "win_arm64" or minor >= 12
}


def source_version(source):
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets
        ):
            return str(Version(ast.literal_eval(node.value)))
    raise ValueError("classix/__init__.py must define a literal __version__")


def check_tag(version, ref):
    if ref.startswith("refs/tags/") and ref != f"refs/tags/v{version}":
        raise ValueError(f"Git tag {ref} does not match CLASSIX v{version}")


def check_metadata(content, version):
    metadata = BytesParser().parsebytes(content, headersonly=True)
    if metadata["Name"] != PROJECT or metadata["Version"] != version:
        raise ValueError(f"Expected {PROJECT} {version} in distribution metadata")


def check_source(path, version):
    name, parsed = parse_sdist_filename(path.name)
    if name != PROJECT or str(parsed) != version:
        raise ValueError(f"Unexpected source archive: {path.name}")
    required = {"setup.py", "pyproject.toml", "classix/__init__.py", "classix/spmv.cpp",
                "classix/_merge_ed.pxi", "tools/check_wheel.py", "tools/check_release.py",
                "tests/test_cluster_centers.py", "tests/test_euclidean_merge.py",
                "tests/test_sklearn.py", "PKG-INFO"}
    required.update(f"classix/{module}.pyx" for module in CYTHON_MODULES)
    prefix = f"{PROJECT}-{version}/"
    with tarfile.open(path) as archive:
        files = {entry.name for entry in archive if entry.isfile()}
        missing = {prefix + name for name in required} - files
        if missing:
            raise ValueError(f"Missing source files: {sorted(missing)}")
        if any(name.endswith((".so", ".pyd", ".pyc", ".c", "aggregate_td_cm.cpp"))
               or "/build/" in name for name in files):
            raise ValueError("Generated files in source archive")
        if source_version(archive.extractfile(prefix + "classix/__init__.py").read()) != version:
            raise ValueError("Packaged __version__ differs from the checkout")
        check_metadata(archive.extractfile(prefix + "PKG-INFO").read(), version)


def platform_key(tag):
    if tag.startswith(("manylinux_", "macosx_")):
        for arch in ("x86_64", "aarch64", "arm64"):
            if tag.endswith("_" + arch):
                return tag.split("_")[0] + "_" + arch
    return tag


def check_wheel(path, version):
    name, parsed, _, tags = parse_wheel_filename(path.name)
    if name != PROJECT or str(parsed) != version:
        raise ValueError(f"Unexpected wheel: {path.name}")
    targets = {(t.interpreter, platform_key(t.platform)) for t in tags}
    if (len(targets) != 1 or not targets <= EXPECTED
            or any(t.abi != t.interpreter for t in tags)):
        raise ValueError(f"Unexpected Python ABI or platform: {path.name}")
    target = targets.pop()
    suffix = ".pyd" if target[1].startswith("win") else ".so"
    with zipfile.ZipFile(path) as wheel:
        entries = [n.split(".", 1)[0] for n in wheel.namelist() if n.endswith(suffix)]
        if not NATIVE <= set(entries):
            raise ValueError(f"{path.name} lacks native modules: {sorted(NATIVE - set(entries))}")
        check_metadata(wheel.read(f"{PROJECT}-{version}.dist-info/METADATA"), version)
    return target


def check(directory, version, sdist_only=False):
    files = list(directory.iterdir())
    sources = [p for p in files if p.name.endswith(".tar.gz")]
    wheels = [p for p in files if p.suffix == ".whl"]
    if len(sources) != 1 or len(files) != 1 + len(wheels):
        raise ValueError("Expected one source archive and no unrelated files")
    check_source(sources[0], version)
    if sdist_only:
        if wheels:
            raise ValueError("Only the source archive should be present")
        print(f"Validated {PROJECT} {version} source archive")
        return
    seen = set()
    for path in wheels:
        target = check_wheel(path, version)
        if target in seen:
            raise ValueError(f"Duplicate wheel target: {target}")
        seen.add(target)
    if seen != EXPECTED:
        raise ValueError(f"Missing wheels: {sorted(EXPECTED - seen)}")
    print(f"Validated {PROJECT} {version}: {len(seen)} native wheels and one sdist")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--version-only", action="store_true")
    mode.add_argument("--sdist-only", action="store_true")
    parser.add_argument("directory", nargs="?", type=Path)
    args = parser.parse_args()
    version = source_version((ROOT / "classix/__init__.py").read_bytes())
    check_tag(version, os.environ.get("GITHUB_REF", ""))
    if args.version_only:
        print(f"{PROJECT} {version}")
    elif not args.directory:
        parser.error("Specify the directory containing the distributions")
    else:
        check(args.directory, version, args.sdist_only)
