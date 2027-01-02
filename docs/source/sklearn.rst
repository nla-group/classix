Using CLASSIX with scikit-learn
===============================

Use :class:`classix.CLASSIX` as the last step of a scikit-learn pipeline.
This example fits a scaler and a clustering model on 450 samples, assigns
150 new samples to the fitted clusters and explains a training assignment.
The final section uses reference labels to select parameters.

:download:`Download the complete example <../../demos/sklearn_pipeline.py>`
or run the following blocks in order. The example generates its data locally
with scikit-learn and takes a few seconds on a typical laptop.

.. code-block:: bash

   python -m pip install "classixclustering>=1.6.0"
   python sklearn_pipeline.py

Prepare a train/test split
--------------------------

Each row of ``X`` is a sample and each column is a numeric feature. The
synthetic blobs have known memberships ``y``. Keep them separate from the
features. The first fit only uses ``X_train``.

.. literalinclude:: ../../demos/sklearn_pipeline.py
   :language: python
   :start-after: # Prepare the data
   :end-before: # Fit the pipeline

Fit once and predict new samples
--------------------------------

``make_pipeline`` names the estimator step ``classix``. Use a double underscore
to set a parameter on that step. Keeping the scaler in the pipeline ensures
that it learns the mean and standard deviation from the training rows alone.

.. literalinclude:: ../../demos/sklearn_pipeline.py
   :language: python
   :start-after: # Fit the pipeline
   :end-before: # Explain a training sample

The two arrays have shapes ``(450,)`` and ``(150,)``.

* :meth:`~classix.CLASSIX.fit_predict` returns the training assignments in
  input order. The fitted estimator stores them in ``labels_``.
* :meth:`~classix.CLASSIX.predict` assigns each new row to the cluster of
  its nearest fitted group starting point. It keeps the existing groups and
  clusters fixed. Use ``labels_`` for the original training partition, since
  the nearest representative can differ from the one chosen during aggregation.

.. note::

   This example uses Euclidean distance. Centering binary or count features
   can introduce negative values. For Tanimoto distance, keep the input
   non-negative and omit the centering step.

Explain an assignment
---------------------

The estimator received scaled training rows. Apply the fitted preprocessing
steps to the same rows in their original order before calling
:meth:`~classix.CLASSIX.explain`. The index refers to the position in
``X_train``, so ``index1=0`` selects its first row.

.. literalinclude:: ../../demos/sklearn_pipeline.py
   :language: python
   :start-after: # Explain a training sample
   :end-before: # Tune with reference labels

The output identifies the aggregation group and final cluster of that row.
To inspect a pair of training samples, also pass ``index2``.

Tune parameters with reference labels
--------------------------------------

When reference labels are available, compare the predicted partition with
them using the `adjusted Rand index (ARI)
<https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html>`_.
An ARI of 1 means the partitions agree even if their cluster IDs differ.

.. literalinclude:: ../../demos/sklearn_pipeline.py
   :language: python
   :start-after: # Tune with reference labels

`GridSearchCV
<https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html>`_
clones and refits the whole pipeline for each fold and parameter combination.
CLASSIX ignores ``y`` during fitting. The scorer uses the validation labels,
so **parameter selection uses supervision**. The search refits the winning
pipeline on all training rows. The final ARI evaluates predictions on the
held-out test rows.

Without reference labels, skip the search above. Inspect cluster sizes and
explanations across plausible radii and check whether the groups remain
stable under resampling. CLASSIX has no default ``score`` method, so any
parameter search needs an explicit scoring rule.

Estimator conventions
---------------------

* Use a dense, two-dimensional feature matrix. Preserve feature order when
  predicting. When fitting CLASSIX directly on a DataFrame with string
  column names, the estimator records ``feature_names_in_``. Here the scaler
  passes an array, so inspect ``model.n_features_in_`` for its width.
* Call :meth:`~classix.CLASSIX.fit` again after
  :meth:`~classix.CLASSIX.set_params`. Validation happens at fit time.
  ``sklearn.base.clone(pipe)`` returns an unfitted pipeline with the same
  parameters.
* The legacy :meth:`~classix.CLASSIX.fit_transform` method returns a vector
  of labels. Use CLASSIX as a clusterer at the end of the pipeline.
  The ``data=`` alias remains available for ``fit``, ``fit_transform`` and
  ``predict``.

See the :doc:`api_reference` for parameters and fitted attributes. The
`compatibility tests <https://github.com/nla-group/classix/blob/master/tests/test_sklearn.py>`_
run scikit-learn's ``check_estimator`` on the default configuration, density
merging and Manhattan distance.
