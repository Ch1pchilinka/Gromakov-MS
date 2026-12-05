"""Neural Interaction Detection from scalar-output ReLU MLP weights.

Adapted from Michael Tsang's Apache-2.0 NID implementation, commit
ae974e16816da3e34e62a259376fef00d97f93e4 of
https://github.com/mtsang/neural-interaction-detection.
See NID_LICENSE beside this module. Method: Tsang, Cheng and Liu,
"Detecting Statistical Interactions from Neural Network Weights", ICLR 2018.

Modified: function-only API, sklearn weight extraction, explicit validation,
zero-based dictionary output, maximum-order filtering and optional pruning.
The original minimum-weight scoring and greedy candidate pruning are retained.
"""

from itertools import combinations
from numbers import Integral

import numpy as np


def _extract_weights(mlp):
    """Validate and return real ``out × in`` weight matrices."""
    if isinstance(mlp, (list, tuple)):
        matrices = mlp
    elif hasattr(mlp, "weight_matrices_"):
        matrices = mlp.weight_matrices_
    elif hasattr(mlp, "coefs_"):
        if getattr(mlp, "activation", None) != "relu":
            raise ValueError("NID requires a ReLU MLP")
        if getattr(mlp, "out_activation_", "identity") != "identity":
            raise ValueError("NID requires a scalar regression output")
        # sklearn stores in × out; the original NID code stores out × in.
        matrices = [np.asarray(matrix).T for matrix in mlp.coefs_]
    else:
        raise TypeError(
            "Pass a fitted ReLU MLPRegressor, an object with weight_matrices_, "
            "or a list/tuple of out × in weight matrices"
        )

    weights = []
    for matrix in matrices:
        if np.iscomplexobj(matrix):
            raise ValueError("Weight matrices must be real")
        matrix = np.asarray(matrix, dtype=np.float64)
        if matrix.ndim != 2 or 0 in matrix.shape or not np.isfinite(matrix).all():
            raise ValueError("Weight matrices must be finite, nonempty 2D arrays")
        weights.append(matrix)
    if len(weights) < 2:
        raise ValueError("NID requires at least one hidden layer and an output layer")
    for lower, upper in zip(weights[:-1], weights[1:]):
        if lower.shape[0] != upper.shape[1]:
            raise ValueError("Incompatible weight shapes; expected out × in orientation")
    if weights[-1].shape[0] != 1:
        raise ValueError("NID requires exactly one output")
    return weights


def _prune_interactions(ranking):
    """Original greedy pruning, including its limit of 100 retained candidates."""
    retained = []
    frontier = []
    for interaction, strength in ranking:
        if len(retained) >= 100:
            break
        current = set(interaction)
        if any(current < superset for superset in frontier):
            continue
        frontier = [superset for superset in frontier if not current > superset]
        frontier.append(current)
        retained.append((interaction, strength))
    return retained


def nid_interactions(mlp, max_order=3, pairwise=False, prune=True):
    """Return canonical zero-based feature tuples and descending NID scores.

    ``mlp`` can be a fitted scalar-output sklearn ``MLPRegressor`` with ReLU
    hidden units, a list/tuple of weight matrices, or an object exposing such a
    sequence as ``weight_matrices_``. Explicit matrices use ``out × in`` order:
    first ``(hidden_units, n_features)``, last ``(1, last_hidden_units)``.
    They must describe a ReLU network; biases do not enter NID scores.

    Pairwise mode scores every pair using all first-layer units and requires
    ``max_order=2``. Otherwise, each unit contributes its strongest-input
    prefixes of every order, weighted by downstream absolute path sums. Stable
    ties follow feature order and candidate insertion order, as in author code.

    With ``prune=True``, higher-order candidates use the original greedy
    pruning and its 100-candidate limit. A strict subset of an earlier retained
    superset is skipped; a later superset does not remove earlier output.
    ``max_order`` filters the result after generation and pruning, so a larger
    candidate can suppress an allowed subset. ``prune=False`` keeps all
    generated candidates up to ``max_order``, without the 100-candidate limit.
    """
    if isinstance(max_order, bool) or not isinstance(max_order, Integral) or max_order < 2:
        raise ValueError("max_order must be an integer >= 2")
    if not isinstance(pairwise, bool) or not isinstance(prune, bool):
        raise ValueError("pairwise and prune must be boolean")
    if pairwise and max_order != 2:
        raise ValueError("pairwise=True requires max_order=2")

    weights = _extract_weights(mlp)
    inputs = np.abs(weights[0])
    downstream = np.abs(weights[-1])
    with np.errstate(over="raise", invalid="raise"):
        try:
            for matrix in reversed(weights[1:-1]):
                downstream = downstream @ np.abs(matrix)
            downstream = downstream.reshape(-1)
            scores = {}
            if pairwise:
                for i, j in combinations(range(inputs.shape[1]), 2):
                    scores[(i, j)] = float(
                        np.sum(np.minimum(inputs[:, i], inputs[:, j]) * downstream)
                    )
            else:
                for unit, row in enumerate(inputs):
                    order = np.argsort(-row, kind="stable")
                    for size in range(2, inputs.shape[1] + 1):
                        candidate = tuple(sorted(int(feature) for feature in order[:size]))
                        contribution = float(row[order[size - 1]] * downstream[unit])
                        scores[candidate] = scores.get(candidate, 0.0) + contribution
        except FloatingPointError as error:
            raise ValueError("NID strengths overflowed; rescale the weight matrices") from error
    if not all(np.isfinite(score) for score in scores.values()):
        raise ValueError("NID strengths overflowed; rescale the weight matrices")
    ranking = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if not pairwise and prune:
        ranking = _prune_interactions(ranking)
    return {interaction: score for interaction, score in ranking if len(interaction) <= max_order}
