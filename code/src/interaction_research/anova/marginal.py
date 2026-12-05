"""Product-marginal functional ANOVA, with an explicit reference measure.

Adapted from the previous project's functional_anova.py. Product integration
breaks dependence between feature groups. Scores on explicit evaluation rows
need not be Sobol shares: covariance and residual terms are retained.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd

Predict = Callable[[np.ndarray], np.ndarray]
Effect = tuple[int, ...]


def _matrix(X, *, name="X", n_features=None):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not X.shape[0] or not X.shape[1]:
        raise ValueError(f"{name} must be a nonempty two-dimensional matrix")
    if n_features is not None and X.shape[1] != n_features:
        raise ValueError(f"{name} must have {n_features} columns")
    if not np.isfinite(X).all():
        raise ValueError(f"{name} must contain only finite values")
    return X


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _predict(predict, X, batch_size):
    """Accept scalar-regression predictions shaped (n,) or (n, 1)."""
    result = []
    for start in range(0, len(X), batch_size):
        batch = X[start : start + batch_size]
        values = np.asarray(predict(batch), dtype=float)
        if values.ndim == 2 and values.shape[1] == 1:
            values = values[:, 0]
        if values.shape != (len(batch),) or not np.isfinite(values).all():
            raise ValueError(
                "predict must return finite scalar predictions shaped (n,) or (n, 1)"
            )
        result.append(values)
    return np.concatenate(result)


def _keys(p, max_order):
    if isinstance(max_order, bool) or max_order not in (1, 2):
        raise ValueError("max_order must be 1 or 2; higher orders are not implemented")
    return tuple(
        key
        for order in range(1, min(max_order, p) + 1)
        for key in combinations(range(p), order)
    )


def _independent_rows(background, n, rng, groups):
    result = np.empty((n, background.shape[1]))
    for group in groups:
        rows = rng.integers(0, len(background), size=n)
        result[:, group] = background[rows[:, None], np.asarray(group)]
    return result


def _product_rows(nodes, groups, max_product_size):
    count = len(nodes) ** len(groups)
    if count > max_product_size:
        raise ValueError(
            f"Exact product has {count} rows, above max_product_size={max_product_size}; "
            "reduce n_background or use exact=False"
        )
    result = np.zeros((count, nodes.shape[1]))
    if groups:
        indices = np.indices((len(nodes),) * len(groups)).reshape(len(groups), -1).T
        for i, group in enumerate(groups):
            result[:, group] = nodes[indices[:, i, None], np.asarray(group)]
    return result


def _partition(feature_groups, p):
    groups = tuple(tuple(group) for group in feature_groups)
    flattened = [j for group in groups for j in group]
    if (
        not groups
        or any(not group for group in groups)
        or any(not isinstance(j, (int, np.integer)) for j in flattened)
        or sorted(flattened) != list(range(p))
    ):
        raise ValueError("feature_groups must partition all columns exactly once")
    return groups


def duplicate_feature_groups(X):
    """Partition *exactly equal* columns, in first-appearance order.

    No correlation threshold is used: approximate proxies are not duplicates.
    Equality on a finite sample does not establish population equality.
    """
    X = _matrix(X)
    groups = []
    for j in range(X.shape[1]):
        for group in groups:
            if np.array_equal(X[:, j], X[:, group[0]]):
                group.append(j)
                break
        else:
            groups.append([j])
    return tuple(tuple(group) for group in groups)


def _label(key, groups):
    def group_label(i):
        return "{" + ",".join(f"x{j + 1}" for j in groups[i]) + "}"

    return " × ".join(group_label(i) for i in key)


@dataclass
class AnovaResult:
    """Evaluated main/pair decomposition and its empirical variance budget.

    Component keys index ``feature_groups``, not necessarily original columns.
    For example, groups ``((0, 2), (1,))`` give the main duplicate-group effect
    key ``(0,)`` and the between-group pair key ``(0, 1)``. ``variance_fraction``
    means Var(effect)/Var(prediction); it is not a conserved attribution under
    dependence. ``covariance_fraction`` means Cov(effect, prediction)/Var(prediction).
    """

    method: str
    intercept: float
    feature_groups: tuple[tuple[int, ...], ...]
    evaluation: np.ndarray
    predictions: np.ndarray
    components: dict[Effect, np.ndarray]
    scores: pd.DataFrame
    covariance: pd.DataFrame
    diagnostics: dict
    _component_function: Callable = field(repr=False)

    @property
    def main_effects(self):
        """Singleton components; keys index feature_groups."""
        return {key: value for key, value in self.components.items() if len(key) == 1}

    @property
    def pair_effects(self):
        return {key: value for key, value in self.components.items() if len(key) == 2}

    @property
    def variances(self):
        return dict(zip(self.scores.component, self.scores.variance))

    @property
    def energies(self):
        """Empirical second moments E[f_S²], distinct from Var(f_S)."""
        return dict(zip(self.scores.component, self.scores.second_moment))

    @property
    def fitted(self):
        return self.intercept + sum(
            self.components.values(), np.zeros(len(self.evaluation))
        )

    @property
    def residual(self):
        return self.predictions - self.fitted

    def components_at(self, X):
        """Evaluate these same fitted/reference effects on another matrix."""
        return self._component_function(_matrix(X, n_features=self.evaluation.shape[1]))


def _result(
    method,
    intercept,
    groups,
    evaluation,
    predictions,
    components,
    diagnostics,
    component_function,
):
    keys = tuple(components)
    values = np.column_stack(list(components.values()))
    centered = values - values.mean(axis=0)
    covariance = centered.T @ centered / len(evaluation)
    pred_centered = predictions - predictions.mean()
    prediction_variance = float(np.mean(pred_centered**2))
    component_cov = centered.T @ pred_centered / len(evaluation)
    labels = [_label(key, groups) for key in keys]
    scores = pd.DataFrame(
        [
            {
                "component": key,
                "label": label,
                "order": len(key),
                "variance": float(covariance[i, i]),
                "std": float(np.sqrt(max(0.0, covariance[i, i]))),
                "mean": float(values[:, i].mean()),
                "second_moment": float(np.mean(values[:, i] ** 2)),
                "variance_fraction": float(covariance[i, i] / prediction_variance)
                if prediction_variance > 0
                else 0.0,
                "covariance_fraction": float(component_cov[i] / prediction_variance)
                if prediction_variance > 0
                else 0.0,
            }
            for i, (key, label) in enumerate(zip(keys, labels))
        ]
    )
    fitted = intercept + values.sum(axis=1)
    residual = predictions - fitted
    fitted_centered = fitted - fitted.mean()
    residual_centered = residual - residual.mean()
    variances = float(np.trace(covariance))
    cross_covariance = float(covariance.sum() - variances)
    residual_variance = float(np.mean(residual_centered**2))
    fit_residual_cross = float(2 * np.mean(fitted_centered * residual_centered))
    budget = variances + cross_covariance + residual_variance + fit_residual_cross
    diagnostics = dict(
        diagnostics,
        prediction_variance=prediction_variance,
        component_variance_sum=variances,
        component_cross_covariance=cross_covariance,
        fitted_variance=float(np.mean(fitted_centered**2)),
        residual_variance=residual_variance,
        fitted_residual_cross_covariance=fit_residual_cross,
        variance_budget_total=budget,
        variance_budget_error=float(budget - prediction_variance),
        reconstruction_rmse=float(np.sqrt(np.mean(residual**2))),
        residual_mean=float(residual.mean()),
        max_abs_component_mean=float(np.max(np.abs(values.mean(axis=0)))),
        n_evaluation=len(evaluation),
        max_order=max(map(len, keys)),
    )
    return AnovaResult(
        method,
        float(intercept),
        groups,
        evaluation.copy(),
        predictions,
        components,
        scores,
        pd.DataFrame(covariance, index=labels, columns=labels),
        diagnostics,
        component_function,
    )


def product_marginal_anova(
    predict: Predict,
    background=None,
    evaluation=None,
    *,
    X=None,
    max_order=2,
    n_background=128,
    n_evaluation=1024,
    seed=0,
    batch_size=4096,
    exact=False,
    max_product_size=100_000,
    feature_groups=None,
    projector=None,
):
    """Hoeffding main/pair effects for an empirical product reference.

    ``background`` supplies each group's empirical marginal. Groups default to
    individual columns. Arbitrary ``feature_groups`` partition original columns;
    rows are sampled jointly within each group and independently across groups.
    This preserves a variable and its correlated proxies within one block.
    Independent group draws approximate the required integrals using
    ``n_background`` common Monte Carlo draws; sharing draws makes additive
    predictors have exactly zero estimated pair effects (up to roundoff).
    ``evaluation=None`` draws ``n_evaluation`` independent product rows for
    variance estimation. Explicit evaluation rows can instead inspect effects
    under a joint law; their variance fractions then have no Sobol interpretation.

    With ``exact=True``, select up to ``n_background`` background rows without
    replacement and integrate over their entire Cartesian product. With no
    explicit evaluation rows, also score on that exact product. Duplicated
    observed columns remain separate unless grouped: separate product factors
    break their equality, requiring off-support model predictions.

    Prediction calls and temporary crossed matrices are bounded by batch_size;
    exact product integration is additionally bounded by max_product_size.
    Only orders through max_order are returned; the residual keeps everything
    higher, plus Monte Carlo integration error.
    """
    if X is not None:
        if evaluation is not None:
            raise ValueError("Pass either X or evaluation, not both")
        evaluation = X
    if background is None:
        if evaluation is None:
            raise ValueError("Provide background or X")
        background = evaluation
    background = _matrix(background, name="background")
    p = background.shape[1]
    groups = (
        tuple((j,) for j in range(p))
        if feature_groups is None
        else _partition(feature_groups, p)
    )
    keys = _keys(len(groups), max_order)
    if projector is not None:
        if feature_groups is not None:
            raise ValueError(
                "Explicit projectors use individual columns, not feature_groups"
            )
        rows = background if evaluation is None else _matrix(evaluation, n_features=p)
        return _projection_result(
            predict,
            rows,
            projector,
            method="product_marginal",
            max_order=max_order,
            batch_size=batch_size,
            diagnostics={
                "reference": "product_of_marginals",
                "integration": "supplied_projector",
                "score_measure": "explicit_evaluation_rows",
            },
        )
    n_background = _positive_int(n_background, "n_background")
    n_evaluation = _positive_int(n_evaluation, "n_evaluation")
    batch_size = _positive_int(batch_size, "batch_size")
    max_product_size = _positive_int(max_product_size, "max_product_size")
    rng = np.random.default_rng(seed)
    if exact:
        n_nodes = min(n_background, len(background))
        nodes = background[rng.choice(len(background), n_nodes, replace=False)]
        integration = _product_rows(nodes, groups, max_product_size)
    else:
        integration = _independent_rows(background, n_background, rng, groups)
    intercept = float(_predict(predict, integration, batch_size).mean())

    def marginal(key, X):
        other_groups = tuple(groups[j] for j in range(len(groups)) if j not in key)
        complement = tuple(j for group in other_groups for j in group)
        if not complement:
            return _predict(predict, X, batch_size)
        draws = (
            _product_rows(nodes, other_groups, max_product_size)[:, complement]
            if exact
            else integration[:, complement]
        )
        result = np.zeros(len(X))
        # Iterate over both axes when even one integration grid exceeds a batch.
        row_chunk = max(1, batch_size // min(len(draws), batch_size))
        draw_chunk = max(1, batch_size // row_chunk)
        for start in range(0, len(X), row_chunk):
            rows = X[start : start + row_chunk]
            total = np.zeros(len(rows))
            for offset in range(0, len(draws), draw_chunk):
                sampled = draws[offset : offset + draw_chunk]
                crossed = np.repeat(rows, len(sampled), axis=0)
                crossed[:, complement] = np.tile(sampled, (len(rows), 1))
                total += (
                    _predict(predict, crossed, batch_size)
                    .reshape(len(rows), -1)
                    .sum(axis=1)
                )
            result[start : start + len(rows)] = total / len(draws)
        return result

    def effects(X):
        components = {}
        for key in keys:
            value = marginal(key, X) - intercept
            for order in range(1, len(key)):
                for subset in combinations(key, order):
                    value = value - components[subset]
            components[key] = value
        return components

    default_evaluation = evaluation is None
    if default_evaluation:
        evaluation = (
            integration.copy()
            if exact
            else _independent_rows(background, n_evaluation, rng, groups)
        )
    else:
        evaluation = _matrix(evaluation, name="evaluation", n_features=p)
    components = effects(evaluation)
    return _result(
        "product_marginal",
        intercept,
        groups,
        evaluation,
        _predict(predict, evaluation, batch_size),
        components,
        {
            "reference": "product_of_empirical_group_marginals",
            "integration": "exact_finite_product" if exact else "monte_carlo_product",
            "score_measure": "product_reference"
            if default_evaluation
            else "explicit_evaluation_rows",
            "n_background": len(integration),
            "n_marginal_nodes": len(nodes) if exact else len(background),
            "off_support_predictions_possible": True,
            "truncated": max_order < len(groups),
            "seed": seed,
        },
        effects,
    )


def _projection_result(
    predict, X, projector, *, method, max_order, batch_size, diagnostics
):
    """Common Moebius subtraction; the caller owns the projection's measure."""
    X = _matrix(X)
    batch_size = _positive_int(batch_size, "batch_size")
    keys = _keys(X.shape[1], max_order)
    project = projector.project if hasattr(projector, "project") else projector
    if not callable(project):
        raise TypeError("projector must be callable or expose project(X, known)")
    empty = np.asarray(project(X, ()), dtype=float)
    if empty.shape != (len(X),) or not np.isfinite(empty).all():
        raise ValueError("projector must return one finite projection per row")
    if not np.allclose(empty, empty[0], rtol=1e-12, atol=1e-12):
        raise ValueError("The empty projection must be a constant expectation")
    intercept = float(empty[0])

    def components(rows):
        output = {}
        for key in keys:
            value = np.asarray(project(rows, key), dtype=float).copy()
            if value.shape != (len(rows),) or not np.isfinite(value).all():
                raise ValueError("projector must return one finite projection per row")
            value -= intercept
            for order in range(1, len(key)):
                for subset in combinations(key, order):
                    value -= output[subset]
            output[key] = value
        return output

    groups = tuple((j,) for j in range(X.shape[1]))
    return _result(
        method,
        intercept,
        groups,
        X,
        _predict(predict, X, batch_size),
        components(X),
        diagnostics,
        components,
    )
