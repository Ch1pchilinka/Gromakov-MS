"""CPU sklearn gradient boosting with the original RIT regression trees.

The training driver, losses, initialization, leaf updates, OOB tracking, and
early stopping are inherited from scikit-learn 1.9. Only tree construction and
prediction accumulation differ. The latter must not call sklearn's Cython
``predict_stages``: a native ``rit.tree._tree.Tree`` is a different Cython type.

``rit_alpha=None`` disables conservativeness in the original RIT algorithm.
``ccp_alpha > 0`` is unsupported because native RIT pruning would require a
sklearn Tree. No implementation is silently replaced with sklearn CART.

The small ``_fit_stage`` adaptation is derived from scikit-learn's ``_gb.py``.
Copyright (c) 2007-2026 The scikit-learn developers. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.
* Neither the name of the copyright holder nor the names of its contributors
  may be used to endorse or promote products derived from this software without
  specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE
GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT
OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""

from __future__ import annotations

import warnings
from typing import ClassVar

import numpy as np
from rit.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.ensemble._gb import HuberLoss, _update_terminal_regions, set_huber_delta
from sklearn.utils.validation import check_is_fitted, validate_data

__all__ = [
    "ConservativeGradientBoostingClassifier",
    "ConservativeGradientBoostingRegressor",
]


class _RITBoostingMixin:
    """Minimal native-tree hooks; the sklearn boosting driver stays unchanged."""

    def fit(self, X, y, sample_weight=None, monitor=None):
        self._validate_params()
        if self.ccp_alpha > 0:
            raise NotImplementedError(
                "Native RIT pruning is incompatible with sklearn's Cython Tree; "
                "use ccp_alpha=0. The original RIT implementation is unchanged."
            )
        super().fit(X, y, sample_weight=sample_weight, monitor=monitor)
        # sklearn 1.9.1 counts an extra stage when a warm-start fit adds none.
        # Report the number of stages actually present, including that case.
        self.n_estimators_ = self.estimators_.shape[0]
        return self

    def _fit_stage(
        self,
        i,
        X,
        y,
        raw_predictions,
        sample_weight,
        sample_mask,
        random_state,
        X_csc=None,
        X_csr=None,
    ):
        # This is sklearn 1.9's stage algorithm, with only the native tree
        # constructor and rit_alpha added. Its Python leaf updater accepts
        # RIT's public arrays/apply directly, so no update formula is copied.
        original_y = y
        if isinstance(self._loss, HuberLoss):
            set_huber_delta(
                loss=self._loss,
                y_true=y,
                raw_prediction=raw_predictions,
                sample_weight=sample_weight,
            )
        neg_gradient = -self._loss.gradient(
            y_true=y, raw_prediction=raw_predictions, sample_weight=None
        )
        neg_g_view = (
            neg_gradient.reshape((-1, 1)) if neg_gradient.ndim == 1 else neg_gradient
        )
        for k in range(self.n_trees_per_iteration_):
            if self._loss.is_multiclass:
                y = np.array(original_y == k, dtype=np.float64)
            tree = DecisionTreeRegressor(
                criterion="squared_error",
                splitter="best",
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                min_weight_fraction_leaf=self.min_weight_fraction_leaf,
                min_impurity_decrease=self.min_impurity_decrease,
                max_features=self.max_features,
                max_leaf_nodes=self.max_leaf_nodes,
                random_state=random_state,
                ccp_alpha=self.ccp_alpha,
                rit_alpha=self.rit_alpha,
            )
            if self.subsample < 1.0:
                # Retain sklearn's non-inplace weighting and multiclass order.
                sample_weight = sample_weight * sample_mask.astype(np.float64)
            X = X_csc if X_csc is not None else X
            tree.fit(
                X, neg_g_view[:, k], sample_weight=sample_weight, check_input=False
            )
            _update_terminal_regions(
                self._loss,
                tree.tree_,
                X_csr if X_csr is not None else X,
                y,
                neg_g_view[:, k],
                raw_predictions,
                sample_weight,
                sample_mask,
                learning_rate=self.learning_rate,
                k=k,
            )
            self.estimators_[i, k] = tree
        return raw_predictions

    def _add_stage_prediction(self, i, X, raw_predictions):
        for k, tree in enumerate(self.estimators_[i]):
            raw_predictions[:, k] += self.learning_rate * tree.predict(
                X, check_input=False
            )

    def _raw_predict(self, X):
        check_is_fitted(self)
        # Validate/convert once for all native trees, including sparse CSR.
        X = self.estimators_[0, 0]._validate_X_predict(X, check_input=True)
        raw_predictions = self._raw_predict_init(X)
        for i in range(self.estimators_.shape[0]):
            self._add_stage_prediction(i, X, raw_predictions)
        return raw_predictions

    def _staged_raw_predict(self, X, check_input=True):
        if check_input:
            X = validate_data(
                self, X, dtype=np.float32, order="C", accept_sparse="csr", reset=False
            )
        self._check_initialized()
        X = self.estimators_[0, 0]._validate_X_predict(X, check_input=True)
        raw_predictions = self._raw_predict_init(X)
        for i in range(self.estimators_.shape[0]):
            self._add_stage_prediction(i, X, raw_predictions)
            yield raw_predictions.copy()

    def _compute_partial_dependence_recursion(self, grid, target_features):
        # Native RIT expects C ``int`` feature indices; sklearn uses np.intp.
        # Keep sklearn's recursion and its non-constant-init warning otherwise.
        if self.init is not None:
            warnings.warn(
                "Using recursion method with a non-constant init predictor "
                "will lead to incorrect partial dependence values. "
                f"Got init={self.init}. Use method='brute' to include init.",
                UserWarning,
            )
        grid = np.asarray(grid, dtype=np.float32, order="C")
        target_features = np.asarray(target_features, dtype=np.int32, order="C")
        result = np.zeros(
            (self.n_trees_per_iteration_, grid.shape[0]), dtype=np.float64
        )
        for stage in self.estimators_:
            for k, tree in enumerate(stage):
                tree.tree_.compute_partial_dependence(grid, target_features, result[k])
        return result * self.learning_rate


class ConservativeGradientBoostingRegressor(
    _RITBoostingMixin, GradientBoostingRegressor
):
    """Sklearn 1.9 regression boosting using native RIT trees on CPU.

    Supports sklearn's squared_error, absolute_error, huber, and quantile
    losses, with the same leaf updates. All sklearn constructor parameters
    retain their meaning except the documented unsupported ccp_alpha > 0.
    ``criterion`` is deprecated and ignored, as in sklearn 1.9.

    ``rit_alpha`` is passed unchanged to each RIT tree: None disables its
    conservativeness, and real values below 1 are accepted by native RIT.
    Default 0.0 preserves the requested public API; it is not substituted with
    None. Feature importances use sklearn boosting's ordinary impurity-based
    aggregation, not the RIT forest's optional subforest aggregation.
    """

    _parameter_constraints: ClassVar[dict] = {
        **GradientBoostingRegressor._parameter_constraints,
        "rit_alpha": DecisionTreeRegressor._parameter_constraints["rit_alpha"],
    }

    def __init__(
        self,
        *,
        loss="squared_error",
        learning_rate=0.1,
        n_estimators=100,
        subsample=1.0,
        criterion="deprecated",
        min_samples_split=2,
        min_samples_leaf=1,
        min_weight_fraction_leaf=0.0,
        max_depth=3,
        min_impurity_decrease=0.0,
        init=None,
        random_state=None,
        max_features=None,
        alpha=0.9,
        verbose=0,
        max_leaf_nodes=None,
        warm_start=False,
        validation_fraction=0.1,
        n_iter_no_change=None,
        tol=1e-4,
        ccp_alpha=0.0,
        rit_alpha=0.0,
    ):
        super().__init__(
            loss=loss,
            learning_rate=learning_rate,
            n_estimators=n_estimators,
            subsample=subsample,
            criterion=criterion,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_weight_fraction_leaf=min_weight_fraction_leaf,
            max_depth=max_depth,
            min_impurity_decrease=min_impurity_decrease,
            init=init,
            random_state=random_state,
            max_features=max_features,
            alpha=alpha,
            verbose=verbose,
            max_leaf_nodes=max_leaf_nodes,
            warm_start=warm_start,
            validation_fraction=validation_fraction,
            n_iter_no_change=n_iter_no_change,
            tol=tol,
            ccp_alpha=ccp_alpha,
        )
        self.rit_alpha = rit_alpha


class ConservativeGradientBoostingClassifier(
    _RITBoostingMixin, GradientBoostingClassifier
):
    """Sklearn 1.9 classification boosting using native RIT trees on CPU.

    Binary log_loss/exponential and multiclass log_loss retain sklearn's loss,
    Newton leaf updates, initialization, class encoding, and probabilities.
    Multiclass fits one regression tree per class per boosting iteration.
    Parameter semantics and limitations match the regressor above.
    """

    _parameter_constraints: ClassVar[dict] = {
        **GradientBoostingClassifier._parameter_constraints,
        "rit_alpha": DecisionTreeRegressor._parameter_constraints["rit_alpha"],
    }

    def __init__(
        self,
        *,
        loss="log_loss",
        learning_rate=0.1,
        n_estimators=100,
        subsample=1.0,
        criterion="deprecated",
        min_samples_split=2,
        min_samples_leaf=1,
        min_weight_fraction_leaf=0.0,
        max_depth=3,
        min_impurity_decrease=0.0,
        init=None,
        random_state=None,
        max_features=None,
        verbose=0,
        max_leaf_nodes=None,
        warm_start=False,
        validation_fraction=0.1,
        n_iter_no_change=None,
        tol=1e-4,
        ccp_alpha=0.0,
        rit_alpha=0.0,
    ):
        super().__init__(
            loss=loss,
            learning_rate=learning_rate,
            n_estimators=n_estimators,
            subsample=subsample,
            criterion=criterion,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_weight_fraction_leaf=min_weight_fraction_leaf,
            max_depth=max_depth,
            min_impurity_decrease=min_impurity_decrease,
            init=init,
            random_state=random_state,
            max_features=max_features,
            verbose=verbose,
            max_leaf_nodes=max_leaf_nodes,
            warm_start=warm_start,
            validation_fraction=validation_fraction,
            n_iter_no_change=n_iter_no_change,
            tol=tol,
            ccp_alpha=ccp_alpha,
        )
        self.rit_alpha = rit_alpha
