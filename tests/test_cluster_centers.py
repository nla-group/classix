"""Compatibility checks for grouped cluster-center calculation."""

import numpy as np
import pytest

from classix import CLASSIX, calculate_cluster_centers


def _reference(data, labels):
    return np.array([
        np.mean(data[labels == c, :], axis=0)
        for c in np.unique(labels)
    ], dtype=float).reshape(-1, data.shape[1])


@pytest.mark.parametrize("n_clusters", [0, 1, 31, 32, 80])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int16])
def test_centers_match_masked_means(n_clusters, dtype):
    rng = np.random.default_rng(8)
    labels = np.repeat(np.arange(n_clusters), 7)
    rng.shuffle(labels)
    data = rng.integers(-300, 300, size=(len(labels), 12)).astype(dtype)
    if np.issubdtype(dtype, np.floating):
        data /= 7
    # Both labels and data are strided views.
    labels_view = np.repeat(labels, 2)[::2]
    data_view = data[:, ::2]
    np.testing.assert_array_equal(
        calculate_cluster_centers(data_view, labels_view),
        _reference(data_view, labels_view),
    )


def test_centers_for_fitted_groups_and_clusters():
    rng = np.random.default_rng(77)
    data = rng.normal(size=(80, 3))
    model = CLASSIX(radius=0.00001, verbose=0).fit(data)
    assert len(np.unique(model.groups_)) >= 32
    assert len(np.unique(model.labels_)) >= 32
    np.testing.assert_array_equal(
        model.load_group_centers(data),
        _reference(data[model.ind], model.groups_),
    )
    np.testing.assert_array_equal(
        model.load_cluster_centers(data), _reference(data, model.labels_)
    )


def test_many_uneven_clusters_keep_input_summation_order():
    rng = np.random.default_rng(91)
    labels = np.repeat(np.arange(40), np.arange(1, 41))
    rng.shuffle(labels)
    data = rng.choice([-1e20, -1.0, 1.0, 1e20], (len(labels), 3))
    expected = _reference(data, labels)
    np.testing.assert_array_equal(
        calculate_cluster_centers(data, labels), expected
    )


@pytest.mark.parametrize("n_clusters", [5, 45])
@pytest.mark.parametrize("as_list", [True, False])
def test_array_like_labels(as_list, n_clusters):
    import pandas as pd

    labels = np.repeat(np.arange(n_clusters), 3)[::-1]
    data = np.arange(len(labels) * 2).reshape(-1, 2)
    array_like = labels.tolist() if as_list else pd.Series(labels)
    np.testing.assert_array_equal(
        calculate_cluster_centers(data, array_like),
        _reference(data, labels),
    )


@pytest.mark.parametrize("n_rows, n_labels", [
    (1, 0), (0, 1), (30, 31), (32, 31), (31, 32), (33, 32),
])
def test_one_label_per_row(n_rows, n_labels):
    data = np.zeros((n_rows, 2))
    with pytest.raises(ValueError, match="one label per row"):
        calculate_cluster_centers(data, np.arange(n_labels))


@pytest.mark.parametrize("labels", [
    np.array(0), np.empty((0, 1), dtype=int), np.arange(31)[:, None],
    np.arange(32)[:, None], np.arange(32)[None, :],
])
def test_labels_must_be_one_dimensional(labels):
    data = np.zeros((labels.size, 2))
    with pytest.raises(ValueError, match="one-dimensional"):
        calculate_cluster_centers(data, labels)


@pytest.mark.parametrize("method", ["load_group_centers", "load_cluster_centers"])
@pytest.mark.parametrize("n_rows", [31, 33])
def test_center_loaders_reject_wrong_row_count(method, n_rows):
    data = np.arange(32, dtype=float)[:, None]
    model = CLASSIX(sorting=None, radius=0.1, verbose=0).fit(data)
    load = getattr(model, method)
    wrong = np.arange(n_rows, dtype=float)[:, None]
    with pytest.raises(ValueError, match="same number of rows"):
        load(wrong)
    centers = load(data)
    with pytest.raises(ValueError, match="same number of rows"):
        load(wrong)
    assert load(data) is centers
