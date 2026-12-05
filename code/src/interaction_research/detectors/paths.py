"""Structural interaction scores from fitted RIT and sklearn tree arrays.

Feature identifiers are zero based. Repeated splits count once in a feature
set. These describe training paths and stored impurity, not significance or
functional interaction. No model is fitted or changed here.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from numbers import Integral
from typing import Any

import numpy as np

__all__ = ["get_trees", "leaf_paths", "path_interactions", "tree_diagnostics"]


def _arrays(
    estimator: Any, impurity_kind: str = "mean"
) -> tuple[Any, np.ndarray, np.ndarray]:
    if impurity_kind not in {"mean", "sum"}:
        raise ValueError("impurity_kind must be 'mean' or 'sum'.")
    tree = getattr(estimator, "tree_", estimator)
    if int(getattr(estimator, "n_outputs_", getattr(tree, "n_outputs", 1))) != 1:
        raise ValueError("Multioutput trees are not supported.")
    names = ("children_left", "children_right", "feature", "impurity", "n_node_samples")
    for name in names:
        if not hasattr(tree, name):
            raise TypeError(f"Expected a fitted tree exposing {name}.")
    size = len(tree.feature)
    if not size or any(
        np.asarray(getattr(tree, name)).shape != (size,) for name in names
    ):
        raise ValueError("Tree arrays must be nonempty and have equal lengths.")
    cover = np.asarray(
        getattr(tree, "weighted_n_node_samples", tree.n_node_samples), dtype=float
    )
    impurity = np.asarray(tree.impurity, dtype=float)
    if (
        cover.shape != (size,)
        or not np.all(np.isfinite(cover))
        or np.any(cover < 0)
        or cover[0] <= 0
    ):
        raise ValueError("Cover must be finite and nonnegative, with a positive root.")
    if not np.all(np.isfinite(impurity)):
        raise ValueError("Impurity must be finite.")
    if impurity_kind == "sum":
        impurity = np.divide(
            impurity, cover, out=np.zeros_like(impurity), where=cover > 0
        )
    return tree, cover, impurity


def get_trees(model: Any) -> list[Any]:
    """Return fitted trees, preserving empty-score trees in ensemble averages.

    Accept one tree, a forest's one-dimensional ``estimators_``, or a
    single-output boosting ensemble's ``(n_stages, 1)`` array. Class-specific
    multiclass stage arrays and multioutput trees require another aggregation
    convention and are rejected.
    """
    if int(getattr(model, "n_outputs_", 1)) != 1:
        raise ValueError("Multioutput ensembles are not supported.")
    if hasattr(model, "tree_") or hasattr(model, "children_left"):
        trees = [model]
    elif hasattr(model, "estimators_"):
        estimators = np.asarray(model.estimators_, dtype=object)
        if estimators.ndim == 2 and estimators.shape[1] == 1:
            estimators = estimators[:, 0]
        if estimators.ndim != 1 or not estimators.size:
            raise ValueError("Expected nonempty 1D or (n_stages, 1) estimators_.")
        trees = list(estimators)
    else:
        raise TypeError("Expected a fitted tree or ensemble exposing estimators_.")
    for estimator in trees:
        _arrays(estimator)
    return trees


def _records(
    estimator: Any, impurity_kind: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tree, cover, impurity = _arrays(estimator, impurity_kind)
    nodes, leaves = [], []
    stack = [(0, ())]
    while stack:
        node, path = stack.pop()
        left, right = int(tree.children_left[node]), int(tree.children_right[node])
        ancestors = tuple(sorted(set(path)))
        if left == right:
            mass = float(cover[node] / cover[0])
            leaves.append(
                {
                    "leaf_id": node,
                    "path": path,
                    "features": ancestors,
                    "mass": mass,
                    "impurity_contribution": mass * float(impurity[0] - impurity[node]),
                }
            )
        else:
            feature = int(tree.feature[node])
            if feature < 0 or not (0 <= left < len(cover) and 0 <= right < len(cover)):
                raise ValueError(
                    "Internal nodes need a nonnegative feature and valid children."
                )
            next_path = (*path, feature)
            gain = (
                cover[node] * impurity[node]
                - cover[left] * impurity[left]
                - cover[right] * impurity[right]
            ) / cover[0]
            nodes.append(
                {
                    "feature": feature,
                    "ancestors": ancestors,
                    "features": tuple(sorted(set(next_path))),
                    "gain": float(gain),
                }
            )
            stack.extend([(right, next_path), (left, next_path)])
    return nodes, leaves


def leaf_paths(tree: Any, *, impurity_kind: str = "mean") -> list[dict[str, Any]]:
    """Return left-first leaf records with split paths and canonical feature sets.

    Each record contains ``leaf_id``, ``path`` (including repeated features),
    ``features``, ``mass = W_leaf / W_root``, and the signed contribution
    ``mass * (I_root - I_leaf)``. Weighted cover is used when available.
    RIT and sklearn store mean impurity; ``impurity_kind='sum'`` explicitly
    adapts an external tree storing total error by dividing by cover once.
    """
    return _records(tree, impurity_kind)[1]


def _subsets(features: tuple[int, ...], min_order: int, max_order: int | None):
    upper = len(features) if max_order is None else min(len(features), max_order)
    for order in range(min_order, upper + 1):
        yield from combinations(features, order)


def path_interactions(
    model: Any,
    method: str = "mass",
    support: str = "exact",
    max_order: int | None = None,
    *,
    min_order: int = 2,
    impurity_kind: str = "mean",
) -> dict[tuple[int, ...], float]:
    """Rank structural scores by descending value, breaking ties by feature tuple.

    ``mass`` and ``impurity`` preserve the old path detector: mean over *all*
    trees of exact leaf mass or signed root-to-leaf impurity contribution.
    ``support='subsets'`` also credits contained feature sets. Canonical names
    from notebooks 14/29 are:

    * ``exact_mass``, ``subset_mass``;
    * ``exact_frequency``, ``subset_frequency``: fraction of leaf paths per
      tree, averaged over trees (``frequency``, ``path_frequency`` and
      ``path_count`` are aliases using ``support``);
    * ``feature_gain``: actual split gain assigned to the split feature;
    * ``gain_split_exact`` (Gain C): split gain assigned only to the exact
      set of distinct ancestors plus the current feature;
    * ``gain_completion`` (Gain D): split gain assigned to sets first
      completed by this split; repeated occurrences cannot complete them;
    * ``gain_leaf_exact``, ``gain_leaf_subset`` (Gain E): signed leaf
      contributions for exact or contained sets.

    Gain methods sum over trees. Adding ``_tree_normalized`` divides each
    tree's scores by its total actual split gain and averages over all trees;
    a tree with nonpositive total gain contributes zero. Raw ``impurity`` is
    the ensemble *mean*, unlike raw ``gain_leaf_exact``. No learning-rate
    weight or RIT split-selection penalty is introduced.

    Actual gain is ``(W_node*I_node - W_left*I_left - W_right*I_right)/W_root``.
    With squared-error trees its units are target variance; classifier trees
    retain their stored criterion units. Mean impurity and weighted cover must
    describe the same measure. ``impurity_kind='sum'`` is an explicit adapter.

    Results are sparse: unsupported candidates are absent, rather than filled
    with zero. ``max_order=None`` retains every observed order; an integer
    filters output. Use ``min_order=1`` for feature gains, or ``min_order=0``
    to include stump paths. Conservation identities require all orders.
    """
    if support not in {"exact", "subsets"}:
        raise ValueError("support must be 'exact' or 'subsets'.")
    if (
        not isinstance(min_order, Integral)
        or isinstance(min_order, bool)
        or min_order < 0
        or (
            max_order is not None
            and (
                not isinstance(max_order, Integral)
                or isinstance(max_order, bool)
                or max_order < min_order
            )
        )
    ):
        raise ValueError(
            "Orders must be integers with 0 <= min_order <= max_order (or None)."
        )
    suffix = "_tree_normalized"
    normalized = method.endswith(suffix)
    name = method.removesuffix(suffix)
    aliases = {
        "mass": "subset_mass" if support == "subsets" else "exact_mass",
        "impurity": "impurity_subset" if support == "subsets" else "impurity_exact",
        "frequency": "subset_frequency" if support == "subsets" else "exact_frequency",
        "path_frequency": "subset_frequency"
        if support == "subsets"
        else "exact_frequency",
        "path_count": "subset_frequency" if support == "subsets" else "exact_frequency",
        "gain_c": "gain_split_exact",
        "gain_leaf": "gain_leaf_subset" if support == "subsets" else "gain_leaf_exact",
    }
    name = aliases.get(name, name)
    path_methods = {
        "exact_mass",
        "subset_mass",
        "exact_frequency",
        "subset_frequency",
        "impurity_exact",
        "impurity_subset",
    }
    gain_methods = {
        "feature_gain",
        "gain_split_exact",
        "gain_completion",
        "gain_leaf_exact",
        "gain_leaf_subset",
    }
    if name not in path_methods | gain_methods or (
        normalized and name not in gain_methods
    ):
        raise ValueError(f"Unknown path statistic: {method!r}.")
    if support == "subsets" and name not in {
        "subset_mass",
        "subset_frequency",
        "impurity_subset",
        "gain_leaf_subset",
    }:
        raise ValueError(
            "Subset support requires a mass, frequency, impurity or leaf-gain statistic."
        )

    trees = get_trees(model)
    totals: dict[tuple[int, ...], float] = defaultdict(float)
    for estimator in trees:
        nodes, leaves = _records(estimator, impurity_kind)
        scores: dict[tuple[int, ...], float] = defaultdict(float)
        total_gain = sum(node["gain"] for node in nodes)
        if name in path_methods or name.startswith("gain_leaf_"):
            for leaf in leaves:
                key = leaf["features"]
                if name.endswith("mass"):
                    contribution = leaf["mass"]
                elif name.endswith("frequency"):
                    contribution = 1.0 / len(leaves)
                else:
                    contribution = leaf["impurity_contribution"]
                candidates = (
                    _subsets(key, min_order, max_order)
                    if name
                    in {
                        "subset_mass",
                        "subset_frequency",
                        "impurity_subset",
                        "gain_leaf_subset",
                    }
                    else [key]
                )
                for candidate in candidates:
                    scores[candidate] += contribution
        else:
            for node in nodes:
                if name == "feature_gain":
                    scores[(node["feature"],)] += node["gain"]
                elif name == "gain_split_exact":
                    scores[node["features"]] += node["gain"]
                elif node["feature"] not in node["ancestors"]:
                    for candidate in _subsets(node["features"], min_order, max_order):
                        if node["feature"] in candidate:
                            scores[candidate] += node["gain"]
        for key, value in scores.items():
            if min_order <= len(key) and (max_order is None or len(key) <= max_order):
                totals[key] += (
                    value / total_gain
                    if normalized and total_gain > 0
                    else (0.0 if normalized else value)
                )
    denominator = len(trees) if name in path_methods or normalized else 1
    return dict(
        sorted(
            ((key, float(value / denominator)) for key, value in totals.items()),
            key=lambda item: (-item[1], item[0]),
        )
    )


def tree_diagnostics(
    model: Any, *, impurity_kind: str = "mean", target=None
) -> dict[str, int | float]:
    """Summarize observed structure and independently check mass/gain identities.

    Univariate trees use exactly one distinct split feature; stumps use none.
    ``max_path_order`` counts distinct features, while depth counts splits.
    Identity errors include every leaf and split, regardless of score filters.
    With ``target=(0, 1, ...)``, also report the fraction of trees having a path
    containing that feature set and its ensemble-mean exact/subset masses.
    """
    records = [_records(tree, impurity_kind) for tree in get_trees(model)]
    feature_counts = [len({node["feature"] for node in nodes}) for nodes, _ in records]
    depths = [max(len(leaf["path"]) for leaf in leaves) for _, leaves in records]
    gains = [sum(node["gain"] for node in nodes) for nodes, _ in records]
    result = {
        "n_trees": len(records),
        "one_feature_tree_fraction": float(np.mean(np.asarray(feature_counts) == 1)),
        "stump_fraction": float(np.mean(np.asarray(feature_counts) == 0)),
        "max_path_order": max(
            len(leaf["features"]) for _, leaves in records for leaf in leaves
        ),
        "mean_actual_depth": float(np.mean(depths)),
        "max_actual_depth": max(depths),
        "mean_n_leaves": float(np.mean([len(leaves) for _, leaves in records])),
        "zero_gain_tree_count": sum(gain <= 0 for gain in gains),
        "max_mass_identity_error": max(
            abs(sum(leaf["mass"] for leaf in leaves) - 1) for _, leaves in records
        ),
        "max_gain_identity_error": max(
            abs(gain - sum(leaf["impurity_contribution"] for leaf in leaves))
            for gain, (_, leaves) in zip(gains, records)
        ),
    }
    if target is not None:
        candidate = tuple(target)
        if not candidate or any(
            isinstance(j, bool) or not isinstance(j, Integral) or j < 0
            for j in candidate
        ):
            raise ValueError(
                "target must be a nonempty collection of nonnegative feature indices"
            )
        candidate = tuple(sorted(set(candidate)))
        if hasattr(model, "n_features_in_") and candidate[-1] >= model.n_features_in_:
            raise ValueError("target contains an index outside the model feature count")
        selected = set(candidate)
        exact = [
            sum(leaf["mass"] for leaf in leaves if leaf["features"] == candidate)
            for _, leaves in records
        ]
        subset = [
            sum(leaf["mass"] for leaf in leaves if selected.issubset(leaf["features"]))
            for _, leaves in records
        ]
        result.update(
            target_tree_fraction=float(
                np.mean(
                    [
                        any(selected.issubset(leaf["features"]) for leaf in leaves)
                        for _, leaves in records
                    ]
                )
            ),
            target_exact_mass=float(np.mean(exact)),
            target_subset_mass=float(np.mean(subset)),
        )
    return result
