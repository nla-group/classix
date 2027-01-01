"""Exercise the installed CLASSIX wheel outside the project checkout."""
from importlib import import_module, machinery, metadata
import os
from pathlib import Path
import sys
import warnings

# Opt in before SciPy is imported so sklearn can run its Array API check.
os.environ.setdefault("SCIPY_ARRAY_API", "1")

import numpy as np
import pytest

import classix
from check_release import NATIVE, PROJECT


def check_installation():
    dist = metadata.distribution(PROJECT)
    if (classix.__version__ != dist.version or
            Path(classix.__file__).resolve() != dist.locate_file("classix/__init__.py").resolve()):
        raise RuntimeError("Expected the installed CLASSIX wheel, not a source checkout")
    print(f"CLASSIX {dist.version}, Python {sys.version.split()[0]}, NumPy {np.__version__}")
    print(classix.__file__)
    for name in sorted(NATIVE):
        module = import_module(name.replace("/", "."))
        path = Path(module.__file__).resolve()
        if (not path.name.endswith(tuple(machinery.EXTENSION_SUFFIXES))
                or path != dist.locate_file(Path(name).parent / path.name).resolve()):
            raise RuntimeError(f"Unexpected extension path for {name}: {path}")
    if not classix.cython_is_available():
        raise RuntimeError("The compiled backend is unavailable")


def check_numerics():
    import spmv

    result = np.zeros(2)
    spmv.spsubmatxvec(np.array([2., 1., 3.]), np.array([0, 1, 3], dtype=np.int32),
                      np.array([0, 0, 1], dtype=np.int32), 0, 2, np.array([4., 5.]), result)
    np.testing.assert_array_equal(result, [8., 19.])

    x = np.repeat(np.array([[1., 1., 0., 0.], [0., 0., 1., 1.]]), 2, axis=0)
    # Exercise the alternative aggregation module even when memoryviews are active.
    from classix import aggregate_ed_c, aggregate_ed_cm
    for backend in (aggregate_ed_c, aggregate_ed_cm):
        groups = backend.general_aggregate(x.copy(), "norm-mean", 0.1)
        np.testing.assert_array_equal(np.sort(groups[3]), np.arange(len(x)))

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*(not using Cython|roll back to Python).*")
        for metric in ("euclidean", "manhattan", "tanimoto"):
            model = classix.CLASSIX(metric=metric, radius=0.1, sorting="norm-mean", verbose=0)
            labels = np.asarray(model.fit(x.copy()).labels_)
            merge = "classix.merge_ed_cm_win" if sys.platform == "win32" else "classix.merge_ed_cm"
            if (model._aggregate.__module__ != "classix.aggregate_ed_cm"
                    or model._distance_merge.__module__ != merge
                    or model._density_merge.__module__ != merge):
                raise RuntimeError("Unexpected Euclidean backend")
            # Compare partitions independently of the numerical cluster IDs.
            np.testing.assert_array_equal(labels[:, None] == labels, x[:, 0, None] == x[:, 0])


class NoSkips:
    def pytest_runtest_logreport(self, report):
        if report.skipped:
            pytest.exit(f"Release test skipped: {report.nodeid}", returncode=1)


if __name__ == "__main__":
    check_installation()
    check_numerics()
    sys.exit(pytest.main(
        ["-q", "--import-mode=importlib", "tests/test_euclidean_merge.py",
         "tests/test_sklearn.py"],
        plugins=[NoSkips()],
    ))
