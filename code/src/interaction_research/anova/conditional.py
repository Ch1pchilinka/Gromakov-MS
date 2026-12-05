"""Dependent-input projections: conditional Moebius and finite-basis hierarchy.

Conditional-expectation Moebius effects are generally nonorthogonal. The
empirical polynomial hierarchy is a finite-basis approximation, not an exact
all-orders population HOFD. Neither forces variance additivity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .marginal import (
    Effect,
    Predict,
    _keys,
    _matrix,
    _partition,
    _positive_int,
    _predict,
    _projection_result,
    _result,
    duplicate_feature_groups,
)


class EmpiricalConditionalSampler:
    """Approximate joint conditionals by standardized train-only KNN.

    Unknown coordinates are copied together from one neighbor, so their joint
    relationship is preserved. This is not a population conditional oracle.
    """

    def __init__(self, background, k=35):
        self.background = _matrix(background, name="background").copy()
        self.n_features = self.background.shape[1]
        self.k = min(_positive_int(k, "k"), len(self.background))
        self.mean = self.background.mean(axis=0)
        self.scale = self.background.std(axis=0)
        self.scale[self.scale == 0] = 1
        self.standardized = (self.background - self.mean) / self.scale

    def draw(self, evaluation, known, n_draws, rng):
        from sklearn.neighbors import NearestNeighbors

        from .analytical import _known

        X = _matrix(evaluation, n_features=self.n_features)
        known = _known(known, self.n_features)
        missing = [j for j in range(self.n_features) if j not in known]
        output = np.broadcast_to(X, (n_draws, *X.shape)).copy()
        if not missing:
            return output
        if known:
            finder = NearestNeighbors(n_neighbors=self.k).fit(
                self.standardized[:, known]
            )
            query = (X[:, known] - self.mean[list(known)]) / self.scale[list(known)]
            neighbors = finder.kneighbors(query, return_distance=False)
            positions = rng.integers(self.k, size=(n_draws, len(X)))
            indices = neighbors[np.arange(len(X))[None, :], positions]
        else:
            indices = rng.integers(len(self.background), size=(n_draws, len(X)))
        output[:, :, missing] = self.background[
            indices[:, :, None], np.asarray(missing)
        ]
        return output


def conditional_mobius_anova(
    predict,
    X=None,
    *,
    background=None,
    evaluation=None,
    mean=None,
    covariance=None,
    max_order=2,
    n_draws=128,
    seed=0,
    batch_size=4096,
    k=35,
    sampler=None,
    projector=None,
):
    """Main/pair Moebius effects of E[f(X)|X_S] under a joint reference.

    Supply population Gaussian ``mean,covariance`` for Gaussian conditional MC,
    or train ``background`` for an explicitly approximate KNN conditional.
    A custom ``sampler.draw(rows, known, n_draws, rng)`` can encode another
    joint distribution. ``projector(rows,known)`` bypasses MC, e.g. for exact
    GaussianPolynomialOracle projections. Numerical integration is batched.

    These effects are generally nonorthogonal under dependence; they are NOT
    HOFD. Returned scores are evaluated on X/evaluation under its empirical
    measure and include the full covariance/residual budget.
    """
    from .analytical import GaussianProjectionSampler

    if X is not None and evaluation is not None:
        raise ValueError("Pass either X or evaluation, not both")
    rows = X if X is not None else evaluation
    if rows is None:
        if background is None:
            raise ValueError("Provide X/evaluation or background")
        rows = background
    rows = _matrix(rows)
    batch_size = _positive_int(batch_size, "batch_size")
    n_draws = _positive_int(n_draws, "n_draws")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    supplied = sum(value is not None for value in (projector, sampler, covariance))
    if supplied > 1:
        raise ValueError("Choose one of projector, sampler or covariance")
    if mean is not None and covariance is None:
        raise ValueError("mean requires covariance")
    if projector is not None:
        integration = "supplied_conditional_projector"
    else:
        if sampler is None:
            if covariance is not None:
                sampler = GaussianProjectionSampler(covariance, "conditional", mean)
                integration = "gaussian_conditional_monte_carlo"
            elif background is not None:
                sampler = EmpiricalConditionalSampler(background, k=k)
                integration = "approximate_knn_conditional_monte_carlo"
            else:
                raise ValueError(
                    "Supply Gaussian covariance, joint background, sampler or projector"
                )
        else:
            integration = "supplied_conditional_sampler"
        if getattr(sampler, "n_features", rows.shape[1]) != rows.shape[1]:
            raise ValueError("Sampler and evaluation feature counts differ")
        if getattr(sampler, "scheme", "conditional") != "conditional":
            raise ValueError("A marginal sampler cannot define conditional projections")
        draw = sampler.draw if hasattr(sampler, "draw") else sampler
        if not callable(draw):
            raise TypeError("sampler must be callable or expose draw")

        def projector(values, known):
            if len(known) == values.shape[1]:
                # The full coalition needs no integration, but an exact
                # singular Gaussian conditional is defined only on its support.
                if isinstance(sampler, GaussianProjectionSampler):
                    sampler.draw(values, known, 1, np.random.default_rng(seed))
                return _predict(predict, values, batch_size)
            rng = np.random.default_rng(
                np.random.SeedSequence([seed, len(known), *known])
            )
            # v_empty is one constant integral, not independently noisy per-row values.
            evaluation_rows = values[:1] if not known else values
            result = np.zeros(len(evaluation_rows))
            row_chunk = max(1, batch_size // min(n_draws, batch_size))
            for start in range(0, len(evaluation_rows), row_chunk):
                batch = evaluation_rows[start : start + row_chunk]
                draw_chunk = max(1, batch_size // len(batch))
                for offset in range(0, n_draws, draw_chunk):
                    count = min(draw_chunk, n_draws - offset)
                    sampled = np.asarray(draw(batch, known, count, rng), dtype=float)
                    if (
                        sampled.shape != (count, *batch.shape)
                        or not np.isfinite(sampled).all()
                    ):
                        raise ValueError(
                            "sampler must return finite (draws, rows, features) values"
                        )
                    predictions = _predict(
                        predict, sampled.reshape(-1, batch.shape[1]), batch_size
                    )
                    result[start : start + len(batch)] += predictions.reshape(
                        count, len(batch)
                    ).sum(axis=0)
            result /= n_draws
            return np.full(len(values), result[0]) if not known else result

    return _projection_result(
        predict,
        rows,
        projector,
        method="conditional_mobius",
        max_order=max_order,
        batch_size=batch_size,
        diagnostics={
            "reference": "joint_distribution",
            "integration": integration,
            "score_measure": "explicit_evaluation_rows",
            "orthogonal": False,
            "n_draws": n_draws if "monte_carlo" in integration else None,
            "finite_basis": False,
            "seed": seed,
        },
    )


@dataclass
class _MarginalBasis:
    column: int
    location: float
    scale: float
    powers_mean: np.ndarray
    transform: np.ndarray

    def evaluate(self, X):
        z = (X[:, self.column] - self.location) / self.scale
        powers = z[:, None] ** np.arange(1, len(self.powers_mean) + 1)
        return (powers - self.powers_mean) @ self.transform


@dataclass
class _PairBasis:
    key: Effect
    lower_projection: np.ndarray
    transform: np.ndarray

    def evaluate(self, marginal):
        left, right = (marginal[i] for i in self.key)
        raw = (left[:, :, None] * right[:, None, :]).reshape(len(left), -1)
        lower = np.column_stack([np.ones(len(left)), left, right])
        return (raw - lower @ self.lower_projection) @ self.transform


def _basis_transform(values, rcond):
    """Whiten a block and remove dependencies internal to that block."""
    if values.shape[1] == 0:
        return np.empty((0, 0))
    _, singular, vt = np.linalg.svd(values, full_matrices=False)
    if not len(singular) or singular[0] == 0:
        return np.empty((values.shape[1], 0))
    keep = singular > rcond * singular[0]
    return vt[keep].T * (np.sqrt(len(values)) / singular[keep])


def empirical_hierarchical_anova(
    predict: Predict,
    background,
    evaluation=None,
    *,
    degree=3,
    max_order=2,
    collapse_duplicates=True,
    feature_groups=None,
    batch_size=4096,
    rcond=1e-10,
):
    """Fit a main/pair polynomial hierarchy under an empirical *joint* law.

    Univariate spaces contain powers 1..degree, centered on ``background``.
    Each pair tensor space is residualized against the intercept and both of
    its own univariate spaces. All retained blocks are then fitted jointly by
    unregularized least squares to predictor outputs on the background rows.
    Thus pair effects are empirically orthogonal to their nested main spaces;
    nonnested effects can covary. Polynomial degree and background sample size
    determine approximation quality. No conditional-expectation oracle is used.

    Exact duplicate columns are collapsed by default. A group's single main
    effect describes the observed shared variable; attributing it among exact
    copies is not identifiable. Explicit feature_groups must partition all
    columns and may merge only columns exactly equal on the background (and
    evaluation) rows. ``collapse_duplicates=False`` exposes rank deficiencies:
    minimum-norm coefficients are returned with an explicit identifiability
    warning, not interpreted as unique effects.

    Hierarchical orthogonality is imposed on the fitting sample only. Held-out
    scores include their full covariance/residual budget. With d>2 this is a
    truncated finite-basis joint projection, not all-orders population HOFD.
    """
    background = _matrix(background, name="background")
    degree = _positive_int(degree, "degree")
    batch_size = _positive_int(batch_size, "batch_size")
    if not np.isfinite(rcond) or not 0 < rcond < 1:
        raise ValueError("rcond must lie strictly between zero and one")
    p = background.shape[1]
    duplicates = duplicate_feature_groups(background)
    if feature_groups is None:
        groups = duplicates if collapse_duplicates else tuple((j,) for j in range(p))
    else:
        groups = _partition(feature_groups, p)
        for group in groups:
            if any(
                not np.array_equal(background[:, group[0]], background[:, j])
                for j in group
            ):
                raise ValueError(
                    "Only exactly duplicate columns can be merged into feature_groups"
                )
    keys = _keys(len(groups), max_order)
    if evaluation is None:
        evaluation = background.copy()
        measure = "background_joint_empirical"
    else:
        evaluation = _matrix(evaluation, name="evaluation", n_features=p)
        measure = "explicit_evaluation_rows"

    def check_groups(X):
        for group in groups:
            if any(not np.array_equal(X[:, group[0]], X[:, j]) for j in group):
                raise ValueError(
                    "Evaluation rows violate the equality of a collapsed duplicate group"
                )

    check_groups(evaluation)
    marginal_models = []
    marginal_train = []
    for group in groups:
        column = group[0]
        location = float(background[:, column].mean())
        scale = float(background[:, column].std()) or 1.0
        z = (background[:, column] - location) / scale
        powers = z[:, None] ** np.arange(1, degree + 1)
        powers_mean = powers.mean(axis=0)
        transform = _basis_transform(powers - powers_mean, rcond)
        basis = _MarginalBasis(column, location, scale, powers_mean, transform)
        marginal_models.append(basis)
        marginal_train.append(basis.evaluate(background))

    blocks = {(i,): block for i, block in enumerate(marginal_train)}
    pairs = []
    orthogonality = 0.0
    for key in keys:
        if len(key) == 1:
            continue
        left, right = (marginal_train[i] for i in key)
        raw = (left[:, :, None] * right[:, None, :]).reshape(len(background), -1)
        lower = np.column_stack([np.ones(len(background)), left, right])
        projection = np.linalg.lstsq(lower, raw, rcond=rcond)[0]
        remainder = raw - lower @ projection
        # Numerical zero remnants after a complete projection are not basis directions.
        raw_norm = np.linalg.norm(raw, ord=2) if raw.size else 0.0
        if np.linalg.norm(remainder) <= rcond * max(1.0, raw_norm):
            transform = np.empty((raw.shape[1], 0))
        else:
            transform = _basis_transform(remainder, rcond)
        pair = _PairBasis(key, projection, transform)
        block = pair.evaluate(marginal_train)
        if block.shape[1]:
            orthogonality = max(
                orthogonality, float(np.max(np.abs(lower.T @ block / len(background))))
            )
        pairs.append(pair)
        blocks[key] = block

    design = np.column_stack([np.ones(len(background)), *(blocks[key] for key in keys)])
    target = _predict(predict, background, batch_size)
    coefficients, _, rank, singular = np.linalg.lstsq(design, target, rcond=rcond)
    intercept = float(coefficients[0])
    slices = {}
    cursor = 1
    for key in keys:
        width = blocks[key].shape[1]
        slices[key] = slice(cursor, cursor + width)
        cursor += width

    def effects(X):
        check_groups(X)
        marginal = [model.evaluate(X) for model in marginal_models]
        values = {(i,): block for i, block in enumerate(marginal)}
        values.update({pair.key: pair.evaluate(marginal) for pair in pairs})
        return {key: values[key] @ coefficients[slices[key]] for key in keys}

    identifiable = int(rank) == design.shape[1]
    warnings = []
    if any(len(group) > 1 for group in duplicates):
        warnings.append(
            "Exact duplicate columns exist; attribution among their copies is not identifiable."
        )
    if not identifiable:
        warnings.append(
            "The global design is rank deficient; minimum-norm coefficients are a computational convention."
        )
    diagnostics = {
        "reference": "observed_joint_empirical",
        "score_measure": measure,
        "degree": degree,
        "n_background": len(background),
        "n_features": p,
        "n_groups": len(groups),
        "n_coefficients": design.shape[1],
        "coefficient_rank": int(rank),
        "coefficient_identifiable": identifiable,
        "design_condition_number": float(singular[0] / singular[-1])
        if identifiable and len(singular) and singular[-1] > 0
        else float("inf"),
        "duplicate_groups": duplicates,
        "collapsed_duplicates": any(len(group) > 1 for group in groups),
        "hierarchical_orthogonality_max_abs": orthogonality,
        "truncated": max_order < len(groups),
        "finite_basis": True,
        "warnings": warnings,
    }
    return _result(
        "empirical_hierarchical_polynomial",
        intercept,
        groups,
        evaluation,
        _predict(predict, evaluation, batch_size),
        effects(evaluation),
        diagnostics,
        effects,
    )
