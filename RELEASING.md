# Releasing CLASSIX

[Release wheels](https://github.com/nla-group/classix/actions/workflows/wheels.yml)
builds and tests the distributions. A manual run stops after validation. A
`v*` tag push in `nla-group/classix` also requests approval to publish the
verified files to [PyPI](https://pypi.org/project/classixclustering/).

## Configure publishing before the first release

1. In [Settings → Environments](https://github.com/nla-group/classix/settings/environments),
   create `pypi`. Enable **Required reviewers** and select the release
   maintainer or team. Leave **Prevent self-review** off if the only reviewer
   also pushes the tag. Disable **Allow administrators to bypass configured
   protection rules**.
2. Under **Deployment branches and tags**, choose **Selected branches and
   tags**. Add a **Tag** rule for `v*` and save the settings.
3. In [PyPI projects](https://pypi.org/manage/projects/), open
   **classixclustering → Manage → Publishing**. Configure a
   [GitHub Trusted Publisher](https://docs.pypi.org/trusted-publishers/adding-a-publisher/)
   with owner `nla-group`, repository `classix`, workflow filename `wheels.yml`
   and environment `pypi`. Specify the environment even though the field is
   optional. Only the publish job requests an OIDC token. No PyPI token is
   needed in GitHub.

## Prepare the source

1. Update the literal `__version__` in `classix/__init__.py`. Confirm that the
   version is unused in the [release history](https://pypi.org/project/classixclustering/#history).
2. Run `python -m unittest discover -s tools -p "test_release.py" -v` with
   `packaging` installed. Review and push the intended changes.
3. For a dry run, select **Run workflow** and choose the release branch.
   **Publish to PyPI** is skipped for all manual runs, even on a tag.
4. To request publication, push a new `v<version>` tag at the reviewed commit
   containing this workflow. The tag must match the package version before
   compilation starts. Re-running an older run uses its original workflow.

## Build and test

The source job builds one source distribution. All wheel builds use that
archive. Ubuntu 24.04 tests the oldest and newest supported Python versions.
Windows and Intel macOS build from the archive on Python 3.12. Pushes to
`master` and pull requests need no Apple Silicon runner. Release builds
still cover both Intel and Apple Silicon. The installed wheel tests include
scikit-learn's `check_estimator(CLASSIX())`, pipeline
integration, parameter cloning and the historical CLASSIX calling conventions.
Each release wheel must load eight Cython extensions and the C++ module
`spmv`, cluster numerical data and pass the regression tests without skips.
On Linux x86_64, macOS arm64 and Windows x64, the workflow tests the same
wheels again in separate virtual environments with NumPy 1.24.4 on Python
3.9 and NumPy 1.26.4 on Python 3.12. Apple Silicon runs both checks on the
build runner before uploading its wheels. Linux and Windows use separate
jobs. All checks must pass before the release candidate can be assembled.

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

## Review and publish

1. Open the tag run in **Actions → Release wheels**. Verify the tag and commit,
   the successful build and test jobs, and the `candidate` log confirming
   33 wheels and one source archive. The **pypi-release-candidate** artifact
   contains those 34 files.
2. When **Publish to PyPI** is waiting, click **Review deployments**, select
   **pypi**, then **Approve and deploy** to upload to production. Choose
   **Reject** to stop publication.
3. The job checks GitHub's review history for approval of `pypi` on this run.
   If it cannot verify approval, it stops before downloading or uploading
   files. Check **Required reviewers** if the approval prompt is missing.
   After approval the job downloads the same artifact and publishes it
   without rebuilding. Continue to [Verify the release](#verify-the-release).

## Manual fallback

Use this procedure for a build-only run when a local upload is necessary.
Ensure no automated upload is pending or in progress for the same version.

### Validate the download

Confirm the run's commit ID and that all build and validation jobs succeeded.
Download only **pypi-release-candidate** from the run's **Artifacts** section.
Use the same commit locally. In PowerShell from the repository root, extract
the archive into a new directory and validate all 34 files.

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

### Publish manually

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

## Verify the release

Check the published file list and SHA256 values on PyPI. If an upload was
interrupted, verify what reached PyPI before retrying with only the missing
files from the original candidate. PyPI disallows reusing a filename.
Finally, install the exact published version with `--only-binary=:all:` in
a fresh environment and run `python tools/check_wheel.py` with pytest installed
from a directory containing only the copied `tools/` and `tests/` folders.
