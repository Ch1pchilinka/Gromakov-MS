"""Exact any-order SII for the training-cover, path-dependent tree game.

Ported from the old project's ``treeshap_higher_order.py``. The original leaf
factorization and exact polynomial quadrature are retained; NumPy evaluates
objects and candidate sets in batches, without requiring Numba.

For a leaf and distinct path feature j, let b_j be the product of its missing
split-routing probabilities and a_j indicate that x satisfies every split on
j. The leaf game is ``leaf_value * product_j[b_j+(a_j-b_j)*1(j in S)]``.
Integrating its S-derivative over a common participation probability t gives
the Shapley Interaction Index (SII). Gauss-Legendre quadrature is exact for
this polynomial apart from floating-point rounding. Repeated features are
combined before differentiation.

For pairs, SII equals twice the off-diagonal ``shap_interaction_values``
entry. Dividing higher orders by order! is an optional reporting convention,
not an additive SHAP tensor or an exact-order interaction detector.
"""

from __future__ import annotations

from itertools import combinations
from math import comb, factorial
from numbers import Integral

import numpy as np
from numpy.polynomial.legendre import leggauss
from rit.ensemble import RandomForestRegressor as RITForestRegressor
from rit.tree import DecisionTreeRegressor as RITTreeRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils.validation import check_array, check_is_fitted

__all__ = [
    "compute_higher_order_interactions",
    "exhaustive_path_dependent_interactions",
]


def _tree_components(model):
    """Return scalar trees with their actual prediction multipliers."""
    check_is_fitted(model)
    if isinstance(model, (DecisionTreeRegressor, RITTreeRegressor)):
        estimators, multiplier = [model], 1.0
    elif isinstance(model, GradientBoostingRegressor):
        if not (
            isinstance(model.init_, str)
            and model.init_ == "zero"
            or isinstance(model.init_, DummyRegressor)
        ):
            raise NotImplementedError(
                "SII for boosting requires init='zero' or a constant DummyRegressor; "
                "a feature-dependent initializer needs its own interaction values."
            )
        array = np.asarray(model.estimators_, dtype=object)
        if array.ndim != 2 or array.shape[1] != 1:
            raise ValueError("Expected boosting estimators_ with shape (n_stages, 1)")
        estimators, multiplier = list(array[:, 0]), float(model.learning_rate)
    elif isinstance(
        model, (RandomForestRegressor, ExtraTreesRegressor, RITForestRegressor)
    ):
        estimators = list(model.estimators_)
        multiplier = 1.0 / len(estimators) if estimators else 0.0
    else:
        raise TypeError(
            "SII supports scalar regression trees, sklearn/RIT random forests, "
            "ExtraTrees and sklearn/RIT gradient boosting regressors."
        )
    if not estimators:
        raise ValueError("The fitted ensemble contains no trees")
    if getattr(model, "n_outputs_", 1) != 1:
        raise NotImplementedError("Only scalar regression outputs are supported")
    return [(tree.tree_, multiplier) for tree in estimators], int(model.n_features_in_)


def _arrays(tree, n_features):
    left = np.asarray(tree.children_left, dtype=np.int64)
    right = np.asarray(tree.children_right, dtype=np.int64)
    feature = np.asarray(tree.feature, dtype=np.int64)
    threshold = np.asarray(tree.threshold, dtype=np.float64)
    cover = np.asarray(
        getattr(tree, "weighted_n_node_samples", tree.n_node_samples), dtype=np.float64
    )
    values = np.asarray(tree.value, dtype=np.float64).reshape(len(left), -1)
    if values.shape[1] != 1:
        raise NotImplementedError("Only scalar regression values are supported")
    if (
        not np.isfinite(values).all()
        or cover.shape != left.shape
        or not np.isfinite(cover).all()
        or np.any(cover <= 0)
    ):
        raise ValueError(
            "Finite values and positive finite training cover are required"
        )
    internal = left != right
    if (
        np.any(feature[internal] < 0)
        or np.any(feature[internal] >= n_features)
        or not np.isfinite(threshold[internal]).all()
        or np.any(left[internal] < 0)
        or np.any(right[internal] < 0)
        or np.any(left[internal] >= len(left))
        or np.any(right[internal] >= len(left))
    ):
        raise ValueError("Invalid split feature, threshold or child index")
    if not np.allclose(
        cover[left[internal]] + cover[right[internal]],
        cover[internal],
        rtol=1e-10,
        atol=0,
    ):
        raise ValueError("Child training covers must sum to parent cover")
    return left, right, feature, threshold, cover, values[:, 0]


def _leaf_records(components, n_features):
    records = []
    for tree, multiplier in components:
        left, right, features, thresholds, cover, values = _arrays(tree, n_features)
        stack = [(0, {})]
        while stack:
            node, path = stack.pop()
            if left[node] == right[node]:
                used = tuple(sorted(path))
                records.append(
                    (
                        used,
                        np.array([path[j][0] for j in used]),
                        np.array([path[j][1] for j in used]),
                        np.array([path[j][2] for j in used]),
                        float(values[node] * multiplier),
                    )
                )
                continue
            j = int(features[node])
            probability, lower, upper = path.get(j, (1.0, -np.inf, np.inf))
            for child, lo, hi in (
                (int(right[node]), max(lower, thresholds[node]), upper),
                (int(left[node]), lower, min(upper, thresholds[node])),
            ):
                following = path.copy()
                b = probability * float(cover[child] / cover[node])
                if not np.isfinite(b) or b <= 0:
                    raise ValueError(
                        "A path probability underflowed; rescale extreme weights"
                    )
                following[j] = (b, lo, hi)
                stack.append((child, following))
    return records


def _validate(model, X, order, convention):
    components, n_features = _tree_components(model)
    X = check_array(X, dtype=np.float32)
    if X.shape[1] != n_features:
        raise ValueError("X feature count differs from the fitted model")
    if (
        isinstance(order, bool)
        or not isinstance(order, Integral)
        or not 1 <= order <= n_features
    ):
        raise ValueError("order must be an integer from 1 to n_features")
    if convention not in {"sii", "shap_tensor"}:
        raise ValueError("convention must be 'sii' or 'shap_tensor'")
    return components, X, n_features, int(order)


def _result(values, candidates, order, convention, metadata):
    divisor = factorial(order) if convention == "shap_tensor" else 1
    values /= divisor
    if not np.isfinite(values).all():
        raise ArithmeticError("Higher-order interactions produced nonfinite values")
    scores = {
        candidate: float(np.mean(np.abs(values[:, i])))
        for i, candidate in enumerate(candidates)
    }
    return {
        "values": values,
        "features": candidates,
        "scores": dict(sorted(scores.items(), key=lambda item: (-item[1], item[0]))),
        "metadata": {
            "index": "SII",
            "order": order,
            "convention": convention,
            "divisor": divisor,
            "unknown_features": "tree_path_dependent using weighted training cover",
            "model_output": "raw",
            "aggregation": "mean(abs(local ensemble interaction))",
            "pair_relation": "SII(i,j) = 2*Phi_ij",
            **metadata,
        },
    }


def compute_higher_order_interactions(model, X, *, order=3, convention="sii"):
    """Return exact local SII, candidate columns and mean-absolute scores.

    The returned dictionary contains ``values`` of shape
    ``(n_objects, binom(n_features, order))``, its ``features`` column labels,
    descending ``scores`` and ``metadata``. All candidates of the given order
    are retained, including zeros. Ensemble contributions are summed *before*
    taking absolute values. Forest averaging and boosting learning_rate enter
    each leaf value exactly once; a constant initializer cancels.

    ``convention='shap_tensor'`` divides by order!: at order 2 this equals
    SHAP's off-diagonal matrix entries. For higher orders it is just a stated
    reporting scale. These SII scores may respond to subsets of a larger true
    interaction and must not be interpreted as exact-order truth labels.
    """
    components, X, n_features, order = _validate(model, X, order, convention)
    candidates = tuple(combinations(range(n_features), order))
    lookup = {candidate: i for i, candidate in enumerate(candidates)}
    records = _leaf_records(components, n_features)
    values = np.zeros((len(X), len(candidates)), dtype=np.float64)
    tables = {}
    contributing = 0
    for used, probability, lower, upper, coefficient in records:
        m = len(used)
        if m < order or coefficient == 0:
            continue
        contributing += 1
        if m not in tables:
            local = np.array(list(combinations(range(m), order)), dtype=np.int64)
            other = np.array(
                [[j for j in range(m) if j not in selected] for selected in local],
                dtype=np.int64,
            ).reshape(len(local), m - order)
            nodes, weights = leggauss((m - order + 2) // 2)
            tables[m] = local, other, (nodes + 1) / 2, weights / 2
        local, other, nodes, weights = tables[m]
        columns = [lookup[tuple(used[j] for j in selected)] for selected in local]
        observed = (X[:, used] > lower) & (X[:, used] <= upper)
        difference = observed.astype(np.float64) - probability
        differentiated = np.prod(difference[:, local], axis=2)
        integral = np.zeros_like(differentiated)
        for point, weight in zip(nodes, weights):
            factors = probability + difference * point
            # Direct products avoid division by tiny probabilities and keep
            # working when a full undifferentiated leaf product underflows.
            integral += weight * np.prod(factors[:, other], axis=2)
        values[:, columns] += coefficient * differentiated * integral
    return _result(
        values,
        candidates,
        order,
        convention,
        {
            "algorithm": "exact polynomial Gauss-Legendre leaf integration (NumPy)",
            "n_features": n_features,
            "n_objects": len(X),
            "n_trees": len(components),
            "n_leaves": len(records),
            "contributing_leaves": contributing,
            "max_distinct_path_features": max(
                (len(row[0]) for row in records), default=0
            ),
            "quadrature_nodes_by_path_features": {
                m: len(table[2]) for m, table in tables.items()
            },
        },
    )


def exhaustive_path_dependent_interactions(
    model, X, *, order=3, convention="sii", max_features=12
):
    """Independent exponential-cost reference for small trees and few objects.

    Evaluate every coalition using tree recursion, then apply the SII finite
    difference formula. This uses neither leaf factorization nor quadrature.
    """
    components, X, n_features, order = _validate(model, X, order, convention)
    if (
        isinstance(max_features, bool)
        or not isinstance(max_features, Integral)
        or max_features < 1
    ):
        raise ValueError("max_features must be a positive integer")
    if n_features > max_features:
        raise ValueError("The exhaustive reference exceeds max_features")
    game = np.zeros((len(X), 1 << n_features))
    for tree, multiplier in components:
        arrays = _arrays(tree, n_features)
        for coalition in range(1 << n_features):
            game[:, coalition] += multiplier * _coalition_prediction(
                X, coalition, arrays
            )
    candidates = tuple(combinations(range(n_features), order))
    values = np.zeros((len(X), len(candidates)))
    for column, candidate in enumerate(candidates):
        selected = sum(1 << j for j in candidate)
        others = [j for j in range(n_features) if j not in candidate]
        for size in range(len(others) + 1):
            weight = 1.0 / ((n_features - order + 1) * comb(n_features - order, size))
            for outside in combinations(others, size):
                base = sum(1 << j for j in outside)
                subset = selected
                while True:
                    sign = -1 if (order - subset.bit_count()) % 2 else 1
                    values[:, column] += weight * sign * game[:, base | subset]
                    if not subset:
                        break
                    subset = (subset - 1) & selected
    return _result(
        values,
        candidates,
        order,
        convention,
        {
            "algorithm": "independent exhaustive coalition finite differences",
            "n_features": n_features,
            "n_objects": len(X),
            "n_trees": len(components),
        },
    )


def _coalition_prediction(X, coalition, arrays, node=0):
    """Independent node recursion for a fixed coalition and copied tree arrays."""
    left, right, features, thresholds, cover, leaves = arrays
    if left[node] == right[node]:
        return np.full(len(X), leaves[node])
    lv = _coalition_prediction(X, coalition, arrays, left[node])
    rv = _coalition_prediction(X, coalition, arrays, right[node])
    if coalition & (1 << features[node]):
        return np.where(X[:, features[node]] <= thresholds[node], lv, rv)
    return (cover[left[node]] * lv + cover[right[node]] * rv) / cover[node]
