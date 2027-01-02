"""Cluster synthetic data with CLASSIX and evaluate assignments to new samples.

Run with Python after installing classixclustering 1.6.0 or later.
The example takes a few seconds on a laptop and downloads no data.
"""

# Prepare the data
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score, make_scorer
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from classix import CLASSIX

X, y = make_blobs(
    n_samples=600,
    centers=[(-4, -3), (0, 4), (4, -2)],
    cluster_std=0.8,
    random_state=42,
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Fit the pipeline
pipe = make_pipeline(StandardScaler(), CLASSIX(minPts=5, verbose=0))
pipe.set_params(classix__radius=0.4)
train_labels = pipe.fit_predict(X_train)
test_labels = pipe.predict(X_test)
print("Training and test labels:", train_labels.shape, test_labels.shape)

# Explain a training sample
model = pipe.named_steps["classix"]
X_scaled = pipe[:-1].transform(X_train)
print("Cluster sizes:", model.clusterSizes_)
model.explain(X_scaled, index1=0)

# Tune with reference labels
search = GridSearchCV(
    pipe,
    param_grid={"classix__radius": [0.2, 0.4, 0.8], "classix__minPts": [1, 5]},
    scoring=make_scorer(adjusted_rand_score),
    cv=KFold(n_splits=3, shuffle=True, random_state=42),
    error_score="raise",
)
search.fit(X_train, y_train)
predictions = search.predict(X_test)
print("Best parameters:", search.best_params_)
print("Test ARI:", adjusted_rand_score(y_test, predictions))
