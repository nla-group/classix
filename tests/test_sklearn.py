"""Public scikit-learn API and compatibility with pre-1.6 CLASSIX calls."""

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.metrics import adjusted_rand_score, make_scorer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.estimator_checks import check_estimator
from sklearn.utils.validation import check_is_fitted

from classix import CLASSIX


X = np.array([[0., 0.], [0., 0.1], [2., 2.], [2.1, 2.]])


@pytest.mark.parametrize("params", [{}, {"group_merging": "density"}, {"metric": "manhattan"}])
def test_sklearn_estimator(params):
    check_estimator(CLASSIX(**params))


@pytest.mark.parametrize("post_alloc", [True, False])
def test_density_relabel_on_minpts_change(post_alloc):
    data = np.array([[0.], [0.], [1.], [3.], [3.], [7.]])
    model = CLASSIX(sorting=None, group_merging="density", radius=0.1,
                    post_alloc=post_alloc, verbose=0).fit(data)
    model.minPtsChange(2)
    fresh = clone(model).fit(data)
    np.testing.assert_array_equal(model.labels_, fresh.labels_)
    np.testing.assert_array_equal(model.predict(data), model.labels_)
    np.testing.assert_array_equal(np.unique(model.labels_), [0, 1] if post_alloc else [-1, 0, 1])


def test_pipeline_clone_and_refit():
    y = np.array([0, 0, 1, 1])
    pipe = make_pipeline(StandardScaler(), CLASSIX(verbose=0))
    pipe.set_params(classix__radius=0.2, classix__mergeTinyGroups=False)
    labels = pipe.fit_predict(X, y)
    np.testing.assert_array_equal(labels[:, None] == labels, y[:, None] == y)
    np.testing.assert_array_equal(pipe.predict(X), labels)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(pipe)).predict(X), labels)
    fresh = clone(pipe)
    assert fresh.get_params()["classix__radius"] == 0.2
    with pytest.raises(NotFittedError):
        check_is_fitted(fresh[-1])
    assert fresh.fit(X, y) is fresh
    np.testing.assert_array_equal(fresh.predict(X), labels)


def test_grid_search():
    data = np.tile(X, (4, 1))
    labels = np.tile([0, 0, 1, 1], 4)
    search = GridSearchCV(
        CLASSIX(verbose=0), {"radius": [0.2, 5.0]}, cv=2,
        scoring=make_scorer(adjusted_rand_score), error_score="raise",
    )
    search.fit(data, labels)
    assert search.best_params_ == {"radius": 0.2}
    assert adjusted_rand_score(labels, search.predict(data)) == 1


@pytest.mark.parametrize("metric", ["euclidean", "Manhattan", "tanimoto"])
@pytest.mark.parametrize("merging", [None, "distance"])
def test_keywords_and_parameters(metric, merging):
    data = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
    data.setflags(write=False)
    model = CLASSIX("pca", metric, 0.1, np.int64(1), merging, 1.5, True, True, 0, False)
    params = model.get_params()
    assert model.fit(data=data) is model
    assert model.get_params() == params == clone(model).get_params()
    assert model.metric_ == metric.lower()
    np.testing.assert_array_equal(model.predict(data=data), model.labels_)
    np.testing.assert_array_equal(model.fit_transform(data=data), model.fit_predict(X=data))
    np.testing.assert_array_equal(model.predict(X=data), model.labels_)
    with pytest.raises(TypeError):
        model.fit(X, data=data)


def test_refit_resets_data_and_backend():
    frame = pd.DataFrame(X, columns=["x", "y"], index=list("abcd"))
    model = CLASSIX(verbose=0)
    with pytest.raises(NotFittedError):
        model.predict(X)
    model.fit(frame)
    assert model.n_features_in_ == 2
    np.testing.assert_array_equal(model.feature_names_in_, frame.columns)
    np.testing.assert_array_equal(model.predict(frame), model.labels_)
    with pytest.raises(ValueError):
        model.predict(frame[["y"]])
    assert model._index_data.equals(frame.index)
    model.load_group_centers(X)
    model.load_cluster_centers(X)
    before = model.label_change
    model.set_params(metric="manhattan", radius=0.1, sorting=None, mergeTinyGroups=False)
    other = np.array([[0., 0., 0.], [0., 0., 0.], [1., 2., 3.]])
    model.fit(other)
    assert model.n_features_in_ == 3
    assert not hasattr(model, "feature_names_in_")
    assert not hasattr(model, "_index_data")
    assert not hasattr(model, "grp_centers") and not hasattr(model, "centers")
    assert model.label_change is not before
    fresh = clone(model).fit(other)
    np.testing.assert_array_equal(model.predict(other), fresh.predict(other))
    with pytest.raises(ValueError):
        model.predict(X)


def test_legacy_single_feature_and_minpts():
    model = CLASSIX(verbose=0)
    x = np.array([0., 0.1, 2., 2.1])
    labels = model.fit_transform(x.tolist())
    np.testing.assert_array_equal(labels, model.fit_predict(x.reshape(-1, 1)))
    np.testing.assert_array_equal(model.predict(x), labels)
    assert model.minPtsChange(2) is model
    assert model.get_params()["minPts"] == 2
    np.testing.assert_array_equal(model.predict(x), clone(model).fit(x).predict(x))


@pytest.mark.parametrize("params", [
    {"metric": "invalid"}, {"minPts": -1}, {"sorting": "invalid"},
    {"group_merging": "invalid"}, {"radius": 0},
])
def test_invalid_parameters_are_checked_at_fit(params):
    model = CLASSIX(verbose=0).set_params(**params)
    with pytest.raises(ValueError):
        model.fit(X)
    with pytest.raises(NotFittedError):
        model.predict(X)
