"""Prediction tests for Tanimoto groups."""

import numpy as np

from classix import CLASSIX


def test_tanimoto_predict_across_blocks():
    """Match a full comparison, including ties and a short final block."""
    data = np.eye(64)
    model = CLASSIX(metric="tanimoto", radius=0.5, group_merging="distance", verbose=0)
    model.fit(data)
    # Disjoint features give 64 representatives. Zero and all-ones
    # queries tie across all groups and must select the first one.
    queries = np.vstack([data[:3], np.ones(64), np.zeros(64)])
    expected = model.labels_[[0, 1, 2, 0, 0]]
    repeats = (1024**2 // len(data)) // len(queries) + 2
    np.testing.assert_array_equal(
        model.predict(np.tile(queries, (repeats, 1))), np.tile(expected, repeats)
    )
