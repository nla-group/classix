"""Exact compatibility checks for Euclidean merging and its downstream state."""

from collections import Counter
from importlib import import_module
import sys

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from classix import CLASSIX


@pytest.fixture(params=["merge_ed", "merge_ed_cm", "merge_ed_cm_win"])
def backend(request):
    name = request.param
    if sys.platform == "win32" and name == "merge_ed_cm":
        pytest.skip("This kernel requires a 64-bit C long")
    try:
        return import_module("classix." + name)
    except ModuleNotFoundError as exc:
        if exc.name == "classix." + name and name != "merge_ed":
            pytest.skip("Optional extension not built")
        raise


def _reference(centers, sizes, labels, min_pts, exclude_tiny):
    """Original full-array relabeling at a merge radius of exactly one."""
    merged = np.arange(len(centers))
    active = sizes >= min_pts if exclude_tiny else np.ones(len(sizes), dtype=bool)
    for i in np.flatnonzero(active):
        near = np.sum((centers[i:] - centers[i]) ** 2, axis=1) <= 1
        selected = i + np.flatnonzero(near & active[i:])
        ids = np.unique(merged[selected])
        for label in ids:
            merged[merged == label] = ids[0]

    frozen = np.unique(merged, return_inverse=True)[1]
    counts = Counter(frozen[labels])
    noise = sum(n < min_pts for n in counts.values())
    result = frozen.copy()
    for i in range(len(centers)):
        if counts[frozen[i]] >= min_pts:
            continue
        dists = np.sum((centers - centers[i]) ** 2, axis=1)
        for j in np.argsort(dists):
            if counts[frozen[j]] >= min_pts:
                result[i] = frozen[j]
                break
    return np.unique(result, return_inverse=True)[1][labels], counts, noise


@pytest.mark.parametrize("exclude_tiny", [False, True])
@pytest.mark.parametrize("min_pts", [1, 3, 1000])
def test_exact_merge(backend, exclude_tiny, min_pts):
    # A late bridge joins two earlier components. Some centers are exactly
    # one unit apart and one tiny group has two equidistant destinations.
    centers = np.array([0, 4, 9, 1, 3, 2, 11, 13, 20, 20.5], dtype=float)[:, None]
    sizes = np.array([3, 4, 3, 3, 3, 1, 1, 3, 1, 1], dtype=np.int64)
    starts = sizes.cumsum() - sizes
    labels = np.repeat(np.arange(len(sizes)), sizes)
    x = centers[labels]
    groups = np.column_stack((starts, sizes))
    norms = np.sum(centers**2, axis=1) / 2
    fn = backend.distance_merge_mtg if exclude_tiny else backend.distance_merge
    actual, counts, noise = fn(
        x, labels.tolist(), groups, 0.5, min_pts, 2.0, np.zeros(len(x)), norms
    )
    expected, expected_counts, expected_noise = _reference(
        centers, sizes, labels, min_pts, exclude_tiny
    )
    dtype = np.int32 if backend.__name__.endswith("_win") else np.int64
    assert actual.dtype == dtype
    np.testing.assert_array_equal(actual, expected)
    assert list(counts.items()) == list(expected_counts.items())
    assert all(isinstance(k, dtype) for k in counts)
    assert all(type(v) is int for v in counts.values())
    assert type(noise) is int
    assert noise == expected_noise


def test_cache_refit_and_inverse_permutation():
    x = np.random.default_rng(21).normal(size=(120, 5))
    model = CLASSIX(sorting="norm-mean", radius=0.4, verbose=0)
    for data in (x, x[::2]):
        model.fit(data)
        np.testing.assert_array_equal(model.inverse_ind, np.argsort(model.ind))
        assert "_base_group_labels_" not in vars(model)
        assert model._base_group_adjacency_ is None
        base = model._base_group_labels_
        np.testing.assert_array_equal(base, model._compute_distance_base_labels()[0])
        for threshold in (4, 1, 2):
            model.minPtsChange(threshold)
            assert model._base_group_labels_ is base
            expected = CLASSIX(
                sorting="norm-mean", radius=0.4, minPts=threshold, verbose=0
            ).fit(data)
            np.testing.assert_array_equal(model.labels_, expected.labels_)


@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
def test_prediction_across_blocks(metric):
    x = np.arange(257, dtype=float)[:, None]
    q = np.linspace(-5, 275, 4999)[:, None]
    model = CLASSIX(metric=metric, sorting=None, radius=0.001, verbose=0).fit(x)
    if metric == "euclidean":
        query = model.preprocessing(q)
        starts = model.splist_[:, 0]
        kind = "euclidean"
    else:
        query = q - q.min(axis=0)
        query /= np.median(query.sum(axis=1))
        starts = model.splist_
        kind = "cityblock"
    assert len(q) * len(starts) > 1024**2
    nearest = cdist(model.sp_data_pts, query, metric=kind).argmin(axis=0)
    expected = model.labels_[model.ind[starts[nearest]]]
    np.testing.assert_array_equal(model.predict(q), expected)


def test_density_path_duplicate_edges():
    x = np.array([[0.0], [2.0], [4.0], [6.0]])
    model = CLASSIX(sorting=None, radius=0.1, group_merging="density", verbose=0).fit(x)
    model.connected_pairs_ = [[0, 1], [1, 0], [1, 2]]
    starts = model.ind[model.splist_[:, 0]]
    path = model.getPath(starts[0], starts[2])
    np.testing.assert_array_equal(path, starts[[0, 0, 1, 2, 2]])
    model.connected_pairs_ = []
    assert model.getPath(starts[0], starts[2]).size == 0
