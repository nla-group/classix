# Releasing CLASSIX

GitHub Actions builds and tests the distributions. A maintainer publishes the
reviewed files from a local machine. Neither workflow needs a PyPI token.

## Prepare the source

1. Update the literal `__version__` in `classix/__init__.py`. Check that the
   version is available on [PyPI](https://pypi.org/project/classixclustering/#history).
2. Run `python -m unittest discover -s tools -p "test_release.py" -v` with
   `packaging` installed. Review and push the intended changes.
3. In [Release wheels](https://github.com/nla-group/classix/actions/workflows/wheels.yml),
   select **Run workflow** and choose the release branch. Alternatively, push a
   tag named `v<version>` at the reviewed commit. The tag must match the package
   version before any compilation starts. Re-running an older run uses its
   original commit and workflow, which may include an automatic upload step.

## Build and test

The source job builds one source distribution. All wheel builds use that
archive. Ubuntu 24.04 tests the oldest and newest supported Python versions.
Each release wheel must load eight Cython extensions and the C++ module
`spmv`, cluster numerical data and pass the regression tests without skips.
Additional jobs test the same binaries with NumPy 1.24.4 on Python 3.9 and
NumPy 1.26.4 on Python 3.12 on Linux x86_64, macOS arm64 and Windows x64.

| Platform | CPU | Standard CPython | Wheels |
| --- | --- | --- | ---: |
| Linux (glibc 2.28+) | x86_64, aarch64 | 3.9–3.14 | 12 |
| macOS | Intel, Apple Silicon | 3.9–3.14 | 12 |
| Windows | x64 | 3.9–3.14 | 6 |
| Windows | ARM64 | 3.12–3.14 | 3 |

The matrix excludes 32-bit Windows, musl and free-threaded Python.
Some dependencies may require a newer OS. Update the workflow, the
cibuildwheel selectors and `tools/check_release.py` together when changing
the supported targets.

## Validate the download

Confirm the run's commit ID and that all jobs succeeded. Download only
**pypi-release-candidate** from the run's **Artifacts** section. Use the
same commit locally. In PowerShell from the repository root, extract the
archive into a new directory and validate all 34 files.

```powershell
$ErrorActionPreference = 'Stop'
if (Test-Path .\release-candidate) { throw 'Move the old candidate aside first.' }
$zip = Join-Path $env:USERPROFILE 'Downloads\pypi-release-candidate.zip'
Expand-Archive -LiteralPath $zip -DestinationPath .\release-candidate
uv run --no-project --python 3.12 --with packaging python tools/check_release.py release-candidate
if ($LASTEXITCODE -ne 0) { throw 'Release verification failed.' }
uvx --python 3.12 twine check --strict 'release-candidate/*'
if ($LASTEXITCODE -ne 0) { throw 'Invalid distribution metadata.' }
$checked = Get-ChildItem .\release-candidate -File | Get-FileHash -Algorithm SHA256
```

Check the printed version and the count of 33 wheels and one source archive.
Keep the PowerShell session open so the hashes remain available.

## Publish manually

This step uploads files to production PyPI. Use a project-scoped API token
for `classixclustering` and enter it at the Twine prompt. Keep the token out
of the repository, shell history and CI logs.

```powershell
if (@($checked).Count -ne 34) { throw 'Validate the complete candidate first.' }
$files = @($checked.Path)
$current = $files | Get-FileHash -Algorithm SHA256 -ErrorAction Stop
if (Compare-Object $checked $current -Property Path,Hash) { throw 'Files changed.' }
uvx --python 3.12 twine upload --repository-url https://upload.pypi.org/legacy/ --username __token__ @files
```

Check the published file list and SHA256 values on PyPI. If an upload was
interrupted, verify what reached PyPI before retrying with only the missing
files from the original candidate. PyPI disallows reusing a filename.
Finally, install the exact published version with `--only-binary=:all:` in
a fresh environment and run `python tools/check_wheel.py` with pytest installed
from a directory containing only the copied `tools/` and `tests/` folders.
