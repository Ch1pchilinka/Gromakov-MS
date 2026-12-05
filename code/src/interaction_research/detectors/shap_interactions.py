"""Genuine TreeSHAP pairs for sklearn trees, native RIT forests and boosting.

The exporter follows SHAP's documented custom tree dictionary interface:
https://shap.readthedocs.io/en/latest/example_notebooks/tabular_examples/tree_based_models/Example%20of%20loading%20a%20custom%20tree%20model%20into%20SHAP.html
Only copies of fitted arrays are exported; original trees are never replaced.
"""

from __future__ import annotations

from itertools import combinations
from numbers import Integral

import numpy as np
from sklearn.base import is_classifier
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.utils.validation import check_array, check_is_fitted

__all__ = ["shap_interactions", "to_tree_shap_dict"]


def _is_rit_forest(model):
    from rit.ensemble import RandomForestClassifier, RandomForestRegressor

    return isinstance(model, (RandomForestRegressor, RandomForestClassifier))


def _is_boosting(model):
    return isinstance(model, (GradientBoostingRegressor, GradientBoostingClassifier))


def _export_tree(estimator, values):
    """Copy a single tree; SHAP may recompute internal values on these copies."""
    from rit.tree._tree import Tree as RITTree
    from sklearn.tree._tree import Tree as SklearnTree

    tree = estimator.tree_
    if not isinstance(tree, (RITTree, SklearnTree)):
        raise TypeError("Expected an original RIT or sklearn Cython Tree")
    if (
        values.ndim != 2
        or values.shape[0] != tree.node_count
        or not np.isfinite(values).all()
    ):
        raise ValueError("TreeSHAP needs finite values for every node and output")
    left = np.asarray(tree.children_left, dtype=np.int32).copy()
    right = np.asarray(tree.children_right, dtype=np.int32).copy()
    cover = np.asarray(tree.weighted_n_node_samples, dtype=np.float64).copy()
    if not np.isfinite(cover).all() or np.any(cover <= 0):
        raise ValueError(
            "tree_path_dependent requires positive finite weighted cover at every node"
        )
    return {
        "children_left": left,
        "children_right": right,
        "children_default": np.where(tree.missing_go_to_left, left, right).astype(
            np.int32
        ),
        "features": np.asarray(tree.feature, dtype=np.int32).copy(),
        "thresholds": np.asarray(tree.threshold, dtype=np.float64).copy(),
        "values": values.copy(),
        "node_sample_weight": cover,
    }


def _boosting_initial_offset(model):
    """Extract a provably constant initialization on the model's raw scale."""
    init = model.init_
    if isinstance(init, str) and init == "zero":
        return np.zeros(model.n_trees_per_iteration_, dtype=np.float64)
    constant_regressor = isinstance(init, DummyRegressor)
    constant_classifier = (
        isinstance(init, DummyClassifier) and init.strategy != "stratified"
    )
    if not (constant_regressor or constant_classifier):
        raise NotImplementedError(
            "TreeSHAP boosting requires init='zero' or a constant sklearn "
            "DummyRegressor/DummyClassifier. A feature-dependent or stochastic "
            "init cannot be represented by one base_offset."
        )
    # Use sklearn's exact link and clipping, including exponential half-log odds
    # and multiclass centered log probabilities, rather than deriving them again.
    probe = np.zeros((1, model.n_features_in_), dtype=np.float32)
    offset = model._raw_predict_init(probe)[0].copy()
    if not np.isfinite(offset).all():
        raise ValueError("TreeSHAP requires a finite boosting initialization")
    return offset


def to_tree_shap_dict(model) -> dict:
    """Export native RIT RF or sklearn/RIT classic gradient boosting to SHAP.

    Forest values are averaged, with classification values normalized to class
    probabilities. Boosting values are summed with ``learning_rate`` applied
    exactly once and the constant raw ``init_`` included as ``base_offset``.
    Each multiclass stage contains one scalar regression tree per class; its
    contribution is placed only in that class's output column.

    Regression explains ``predict``. Boosting classification explains raw
    ``decision_function`` margins, never probabilities: binary log_loss uses
    log odds, exponential uses half log odds, and multiclass uses one margin
    per class. Forest classifiers retain their probability outputs.

    Only deterministic constant sklearn Dummy initialization and ``init='zero'``
    are supported. A feature-dependent custom init raises NotImplementedError.
    Weighted training cover is preserved, including bootstrap/subsample and
    sample weights. Input float32 matches native routing. All arrays are copied;
    SHAP recomputes weighted internal expectations from the updated leaf values.
    """
    from rit.ensemble import RandomForestClassifier as RITForestClassifier
    from rit.tree._tree import Tree as RITTree

    forest = _is_rit_forest(model)
    boosting = _is_boosting(model)
    if not (forest or boosting):
        raise TypeError(
            "Expected an original RIT random forest or sklearn/RIT gradient boosting"
        )
    check_is_fitted(model, ["estimators_", "n_features_in_"])
    if getattr(model, "n_outputs_", 1) != 1:
        raise NotImplementedError("The TreeSHAP adapter supports a single target only")
    trees = []
    if boosting:
        estimators = np.asarray(model.estimators_, dtype=object)
        n_outputs = int(model.n_trees_per_iteration_)
        if (
            estimators.ndim != 2
            or not estimators.size
            or estimators.shape[1] != n_outputs
        ):
            raise ValueError(
                "Expected nonempty boosting estimators_ with one column per raw output"
            )
        base_offset = _boosting_initial_offset(model)
        for stage in estimators:
            for k, estimator in enumerate(stage):
                raw = np.asarray(estimator.tree_.value, dtype=np.float64)
                if raw.shape != (estimator.tree_.node_count, 1, 1):
                    raise NotImplementedError(
                        "Boosting base trees must have scalar regression values"
                    )
                values = np.zeros((len(raw), n_outputs), dtype=np.float64)
                values[:, k] = raw[:, 0, 0] * model.learning_rate
                trees.append(_export_tree(estimator, values))
        tree_output = "raw_value"
        objective = None if is_classifier(model) else "squared_error"
    else:
        if not len(model.estimators_):
            raise ValueError("TreeSHAP requires at least one fitted tree")
        classifier = isinstance(model, RITForestClassifier)
        n_outputs = int(model.n_classes_) if classifier else 1
        scaling = 1.0 / len(model.estimators_)
        for estimator in model.estimators_:
            tree = estimator.tree_
            if not isinstance(tree, RITTree):
                raise TypeError(
                    "The RIT forest adapter requires original rit.tree._tree.Tree instances"
                )
            values = np.asarray(tree.value, dtype=np.float64)
            if values.shape != (tree.node_count, 1, n_outputs):
                raise NotImplementedError(
                    f"Unsupported RIT tree value shape: {values.shape}"
                )
            values = values[:, 0, :].copy()
            if classifier:
                normalizer = values.sum(axis=1, keepdims=True)
                if np.any(values < 0) or np.any(normalizer <= 0):
                    raise NotImplementedError(
                        "Class probabilities require nonnegative values and positive node totals"
                    )
                values /= normalizer
            trees.append(_export_tree(estimator, values * scaling))
        base_offset = 0.0
        tree_output = "probability" if classifier else "raw_value"
        objective = None if classifier else "squared_error"
    return {
        "trees": trees,
        "base_offset": base_offset,
        "objective": objective,
        "tree_output": tree_output,
        "input_dtype": np.float32,
        "internal_dtype": np.float64,
    }


def _select_output(values, output_index, single_ndim, name):
    """Handle SHAP's older output list and newer trailing-output dimension."""
    if isinstance(values, list):
        n_outputs = len(values)
        if output_index is None:
            if n_outputs != 1:
                raise ValueError(
                    f"{name}: choose output_index explicitly for multiple outputs/class probabilities"
                )
            output_index = 0
        if output_index >= n_outputs:
            raise ValueError(f"output_index must be less than {n_outputs}")
        return np.asarray(values[output_index], dtype=np.float64)

    values = np.asarray(values, dtype=np.float64)
    if values.ndim == single_ndim:
        if output_index not in (None, 0):
            raise ValueError("A scalar output only accepts output_index=None or 0")
        return values
    if values.ndim == single_ndim + 1:
        n_outputs = values.shape[-1]
        if output_index is None:
            if n_outputs != 1:
                raise ValueError(
                    f"{name}: choose output_index explicitly for multiple outputs/class probabilities"
                )
            output_index = 0
        if output_index >= n_outputs:
            raise ValueError(f"output_index must be less than {n_outputs}")
        return values[..., output_index]
    raise ValueError(f"Unexpected {name} shape: {values.shape}")


def shap_interactions(
    model, X, output_index: int | None = None
) -> dict[tuple[int, int], float]:
    """Rank pairs ``i < j`` by ``mean(abs(2 * Phi_ij))``, in descending order.

    Uses genuine TreeSHAP interaction values with ``tree_path_dependent`` and
    ``model_output='raw'``. The factor two combines symmetric half-interactions;
    diagonal main effects are excluded. This returns pairs only, even when a
    model contains higher-order effects. Path-dependent training cover does
    not represent arbitrary conditional or causal expectations.

    Supports sklearn trees, RF/ExtraTrees and classic gradient boosting, plus
    original RIT forests and ConservativeGradientBoostingRegressor/Classifier.
    Boosting classifiers explain ``decision_function`` margins, NOT probabilities.
    Binary boosting has a single margin (output_index None or 0); multiclass
    requires an explicit zero-based class column. Forest/tree classifiers use
    probability columns in classes_ order and require an explicit class column.
    Regression explains predict. Boosting init must be constant; see exporter.

    Every call verifies symmetry, row sums against regular SHAP, and the total
    plus expected value against the original prediction on the explained scale.
    Dictionary adapters also verify their complete predictions against the
    original model. Float64 comparison tolerances are rtol=atol=1e-10. Original
    model arrays stay unchanged. Only finite, nonempty dense X is supported.
    """
    import shap

    if output_index is not None and (
        isinstance(output_index, (bool, np.bool_))
        or not isinstance(output_index, Integral)
        or output_index < 0
    ):
        raise ValueError("output_index must be a nonnegative integer or None")
    adapted = _is_rit_forest(model) or _is_boosting(model)
    if not adapted and not isinstance(
        model,
        (
            RandomForestRegressor,
            RandomForestClassifier,
            ExtraTreesRegressor,
            ExtraTreesClassifier,
            DecisionTreeRegressor,
            DecisionTreeClassifier,
        ),
    ):
        raise TypeError(
            "Supported models are original RIT forests, sklearn tree ensembles "
            "and sklearn/RIT classic gradient boosting"
        )
    check_is_fitted(model)
    if getattr(model, "n_outputs_", 1) != 1:
        raise NotImplementedError(
            "TreeSHAP pair extraction supports single-target models only"
        )
    X = check_array(X, dtype=np.float32 if adapted else np.float64)
    if hasattr(model, "n_features_in_") and X.shape[1] != model.n_features_in_:
        raise ValueError(
            f"X has {X.shape[1]} features, but the model expects {model.n_features_in_}"
        )
    explainer = shap.TreeExplainer(
        to_tree_shap_dict(model) if adapted else model,
        feature_perturbation="tree_path_dependent",
        model_output="raw",
    )
    values = _select_output(
        explainer.shap_interaction_values(X), output_index, 3, "interactions"
    )
    if values.shape != (len(X), X.shape[1], X.shape[1]):
        raise ValueError(f"Unexpected TreeSHAP interaction dimensions: {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("TreeSHAP returned nonfinite interaction values")
    regular = _select_output(explainer.shap_values(X), output_index, 2, "SHAP values")
    expected = _select_output(
        explainer.expected_value, output_index, 0, "expected value"
    )
    if _is_boosting(model) and is_classifier(model):
        native = model.decision_function(X)
    elif is_classifier(model):
        native = model.predict_proba(X)
    else:
        native = model.predict(X)
    predictions = _select_output(native, output_index, 1, "prediction")
    checks = {
        "interaction symmetry": (values, values.swapaxes(1, 2)),
        "interaction row sums": (values.sum(axis=2), regular),
        "interaction prediction sum": (values.sum(axis=(1, 2)) + expected, predictions),
    }
    if adapted:
        checks["adapter prediction"] = (explainer.model.predict(X), native)
    for name, (actual, wanted) in checks.items():
        np.testing.assert_allclose(actual, wanted, rtol=1e-10, atol=1e-10, err_msg=name)
    scores = {
        (i, j): float(np.mean(np.abs(2.0 * values[:, i, j])))
        for i, j in combinations(range(X.shape[1]), 2)
    }
    return dict(sorted(scores.items(), key=lambda item: item[1], reverse=True))
