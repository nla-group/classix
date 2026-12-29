"""Exact compatibility checks for Euclidean merging and its downstream state."""

from collections import Counter
from importlib import import_module

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from classix import CLASSIX


@pytest.fixture(params=["merge_ed", "merge_ed_cm", "merge_ed_cm_win"])
def backend(request):
    name = request.param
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
def test_prediction_across_blocks(metric, monkeypatch):
    x = np.arange(257, dtype=float)[:, None]
    q = np.linspace(-5, 275, 4999)[:, None]
    model = CLASSIX(metric=metric, sorting=None, radius=0.001, verbose=0).fit(x)
    query = model.preprocessing(q)
    if metric == "euclidean":
        starts = model.splist_[:, 0]
        kind = "euclidean"
    else:
        starts = model.splist_
        kind = "cityblock"
    assert len(q) * len(starts) > 1024**2
    nearest = cdist(model.sp_data_pts, query, metric=kind).argmin(axis=0)
    expected = model.labels_[model.ind[starts[nearest]]]
    blocks = []

    def record_block(a, b, **kwargs):
        blocks.append((len(a), len(b)))
        return cdist(a, b, **kwargs)

    monkeypatch.setattr("classix.clustering.distance.cdist", record_block)
    np.testing.assert_array_equal(model.predict(q), expected)
    assert len(blocks) > 1
    assert sum(rows for rows, _ in blocks) == len(q)
    assert all(rows * columns <= 1024**2 for rows, columns in blocks)


def _raw_manhattan_prediction(model, training, query):
    starts = model.ind[model.splist_]
    distances = np.abs(query[:, None, :] - training[starts]).sum(axis=2)
    return model.labels_[starts[distances.argmin(axis=1)]]


@pytest.mark.parametrize("offset, scale", [([0, 0], 1.0), ([13, -7], 3.5)])
@pytest.mark.parametrize("case", ["separated", "zero_median", "constant"])
def test_manhattan_prediction_uses_fitted_preprocessing(case, offset, scale):
    if case == "separated":
        x = np.array([[0, 0], [0.1, 0], [10, 10], [10.1, 10]])
    elif case == "zero_median":
        x = np.array([[0, 0], [0, 0], [0, 0], [10, 10]])
    else:
        x = np.zeros((4, 2))
    x = x * scale + offset
    q = np.array([[0.05, 0], [10.05, 10]]) * scale + offset
    model = CLASSIX(metric="manhattan", radius=0.1, minPts=0, verbose=0).fit(x)
    shift, factor = model.mu_.copy(), model.dataScale_
    labels = model.labels_.copy()
    assert len(np.unique(labels)) == (1 if case == "constant" else 2)
    if case != "separated":
        assert factor == 1.0
    for query in (q, q[::-1], np.tile(q, (3, 1))):
        expected = _raw_manhattan_prediction(model, x, query)
        np.testing.assert_array_equal(model.predict(query), expected)
        single = np.concatenate([model.predict(row[None, :]) for row in query])
        np.testing.assert_array_equal(single, expected)
    np.testing.assert_array_equal(model.mu_, shift)
    np.testing.assert_array_equal(model.labels_, labels)
    assert model.dataScale_ == factor


@pytest.mark.parametrize("width", [1, 3])
def test_manhattan_prediction_rejects_feature_mismatch(width):
    x = np.array([[0.0, 0.0], [1.0, 1.0]])
    model = CLASSIX(metric="manhattan", radius=0.1, verbose=0).fit(x)
    with pytest.raises(ValueError):
        model.predict(np.zeros((1, width)))


def test_manhattan_prediction_maps_merged_groups():
    x = np.array([[0, 0], [1, 0], [2, 0], [10, 10], [11, 10], [12, 10]])
    model = CLASSIX(
        metric="manhattan", radius=0.1, mergeScale=2.1, verbose=0
    ).fit(x)
    assert len(np.unique(model.groups_)) > len(np.unique(model.labels_)) == 2
    q = np.tile([[1.9, 0], [11.9, 10]], (3, 1))
    expected = _raw_manhattan_prediction(model, x, q)
    np.testing.assert_array_equal(model.predict(q), expected)
    single = np.concatenate([model.predict(row[None, :]) for row in q])
    np.testing.assert_array_equal(single, expected)


def test_density_path_duplicate_edges():
    x = np.array([[0.0], [2.0], [4.0], [6.0]])
    model = CLASSIX(sorting=None, radius=0.1, group_merging="density", verbose=0).fit(x)
    model.connected_pairs_ = [[0, 1], [1, 0], [1, 2]]
    starts = model.ind[model.splist_[:, 0]]
    path = model.getPath(starts[0], starts[2])
    np.testing.assert_array_equal(path, starts[[0, 0, 1, 2, 2]])
    model.connected_pairs_ = []
    assert model.getPath(starts[0], starts[2]).size == 0
