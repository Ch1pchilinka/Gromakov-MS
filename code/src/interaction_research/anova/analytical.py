"""Exact Gaussian polynomial moments and product-Gaussian forest projections.

Polynomial monomials use standardized Z=(X-mean)/sqrt(diag(covariance)), as in
the old GaussianPolynomialOracle. Conditional projections use the full joint
Gaussian covariance; marginal projections use the product of marginals.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.special import ndtr

from .marginal import _matrix, _positive_int


def _gaussian_parameters(mean, covariance):
    mean = np.asarray(mean, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    if mean.ndim != 1 or not len(mean) or not np.isfinite(mean).all():
        raise ValueError("mean must be a nonempty finite vector")
    if covariance.shape != (len(mean), len(mean)) or not np.isfinite(covariance).all():
        raise ValueError("covariance must match mean and be finite")
    if not np.allclose(covariance, covariance.T, rtol=0, atol=1e-12):
        raise ValueError("covariance must be symmetric")
    if np.any(np.diag(covariance) <= 0):
        raise ValueError("Each marginal variance must be positive")
    scale = np.sqrt(np.diag(covariance))
    correlation = covariance / np.outer(scale, scale)
    if np.linalg.eigvalsh(correlation).min() < -1e-10:
        raise ValueError("covariance must be positive semidefinite")
    return mean.copy(), covariance.copy(), scale, correlation


class GaussianProjectionSampler:
    """Joint-Gaussian conditional draws or independent marginal draws.

    Singular covariance is supported using the Moore-Penrose conditional law
    on its support. Off-support known values for a singular observed block
    are rejected, rather than inventing a conditional distribution there.
    """

    def __init__(self, covariance, scheme="conditional", mean=None):
        covariance = np.asarray(covariance, dtype=float)
        if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
            raise ValueError("covariance must be a square matrix")
        mean = np.zeros(len(covariance)) if mean is None else mean
        self.mean, self.covariance, _, _ = _gaussian_parameters(mean, covariance)
        if scheme not in ("marginal", "conditional"):
            raise ValueError("scheme must be marginal or conditional")
        self.scheme, self.n_features = scheme, len(self.mean)
        self._conditionals = {}

    def draw(self, evaluation, known, n_draws, rng):
        X = _matrix(evaluation, n_features=self.n_features)
        known = _known(known, self.n_features)
        n_draws = _positive_int(n_draws, "n_draws")
        missing = np.asarray([j for j in range(self.n_features) if j not in known])
        result = np.broadcast_to(X, (n_draws, *X.shape)).copy()
        if not len(missing):
            if self.scheme == "conditional":
                block = self.covariance[np.ix_(known, known)]
                support = block @ np.linalg.pinv(block, hermitian=True)
                centered = X[:, list(known)] - self.mean[list(known)]
                if not np.allclose(
                    centered, centered @ support.T, rtol=1e-8, atol=1e-9
                ):
                    raise ValueError(
                        "Observed values lie outside the singular Gaussian support"
                    )
            return result
        if self.scheme == "marginal":
            noise = rng.standard_normal((n_draws, len(X), len(missing)))
            result[:, :, missing] = self.mean[missing] + noise * np.sqrt(
                np.diag(self.covariance)[missing]
            )
            return result
        if known not in self._conditionals:
            indices = np.asarray(known, dtype=int)
            observed = self.covariance[np.ix_(indices, indices)]
            inverse = np.linalg.pinv(observed, hermitian=True)
            weights = self.covariance[np.ix_(missing, indices)] @ inverse
            conditional = (
                self.covariance[np.ix_(missing, missing)]
                - weights @ self.covariance[np.ix_(indices, missing)]
            )
            values, vectors = np.linalg.eigh((conditional + conditional.T) / 2)
            if values.min() < -1e-9:
                raise ValueError("conditional covariance must be positive semidefinite")
            root = vectors * np.sqrt(np.maximum(values, 0))
            self._conditionals[known] = weights, root, observed @ inverse
        weights, root, support = self._conditionals[known]
        centered = X[:, list(known)] - self.mean[list(known)]
        if not np.allclose(centered, centered @ support.T, rtol=1e-8, atol=1e-9):
            raise ValueError(
                "Observed values lie outside the singular Gaussian support"
            )
        location = self.mean[missing] + centered @ weights.T
        noise = rng.standard_normal((n_draws, len(X), len(missing)))
        result[:, :, missing] = location + noise @ root.T
        return result


def _known(known, p):
    values = tuple(known)
    if (
        any(isinstance(j, bool) or not isinstance(j, (int, np.integer)) for j in values)
        or len(set(values)) != len(values)
        or any(j < 0 or j >= p for j in values)
    ):
        raise ValueError("known must contain distinct valid zero-based indices")
    return tuple(sorted(map(int, values)))


def _polynomial_multiply(left, right):
    result = {}
    for a, ca in left.items():
        for b, cb in right.items():
            key = tuple(sorted(a + b))
            result[key] = result.get(key, 0.0) + ca * cb
    return {key: value for key, value in result.items() if value != 0.0}


def _gaussian_polynomial_moment(terms, covariance):
    """Centered Gaussian polynomial expectation by the Isserlis/Wick recursion."""
    from functools import lru_cache

    @lru_cache(None)
    def moment(indices):
        if not indices:
            return 1.0
        if len(indices) % 2:
            return 0.0
        first, remaining = indices[0], indices[1:]
        return sum(
            covariance[first, j] * moment(remaining[:k] + remaining[k + 1 :])
            for k, j in enumerate(remaining)
        )

    return float(sum(coefficient * moment(key) for key, coefficient in terms.items()))


def _gaussian_polynomial_effects(effects, p):
    if effects is None:
        return tuple(key for order in (1, 2) for key in combinations(range(p), order))
    output = []
    for supplied in effects:
        key = tuple(supplied)
        if (
            not 1 <= len(key) <= 4
            or any(
                isinstance(j, bool)
                or not isinstance(j, (int, np.integer))
                or j < 0
                or j >= p
                for j in key
            )
            or len(set(key)) != len(key)
        ):
            raise ValueError(
                "effects require distinct zero-based indices of orders 1 through 4"
            )
        key = tuple(sorted(int(j) for j in key))
        if key not in output:
            output.append(key)
    if not output:
        raise ValueError("at least one effect is required")
    return tuple(output)


def _gaussian_regression(covariance, known, *, singular="raise"):
    """Full-coordinate Gaussian conditional regression and residual covariance.

    The primary mode requires SPD covariance and uses a Cholesky solve.
    ``singular='pinv'`` explicitly enables generalized conditionals on singular
    support. No covariance matrix is silently projected or regularized.
    """
    from scipy.linalg import cho_factor, cho_solve

    if singular not in ("raise", "pinv"):
        raise ValueError("singular must be 'raise' or explicitly 'pinv'")
    cov = np.asarray(covariance, dtype=float)
    p = len(cov)
    B = np.zeros((p, p))
    if not known:
        return B, cov.copy()
    indices = np.asarray(known, dtype=int)
    block = cov[np.ix_(indices, indices)]
    try:
        factor = cho_factor(block, lower=True, check_finite=True)
        regression = cho_solve(factor, cov[:, indices].T, check_finite=True).T
    except np.linalg.LinAlgError as exc:
        if singular != "pinv":
            raise ValueError(
                "singular observed covariance; use singular='pinv' explicitly"
            ) from exc
        regression = cov[:, indices] @ np.linalg.pinv(block, hermitian=True)
    B[:, indices] = regression
    B[indices, :] = 0.0
    B[indices, indices] = 1.0
    residual = cov - regression @ cov[indices, :]
    residual[indices, :] = 0.0
    residual[:, indices] = 0.0
    return B, (residual + residual.T) / 2


class GaussianPolynomialOracle:
    """Exact Gaussian Truth for degree<=4 polynomials of standardized inputs.

    ``terms`` maps monomial tuples, including repeated feature indices, to
    coefficients: ``{(0,1):1, (4,):1.5, (5,5):.5, ():-.5}``. Coordinates are
    ``Z=(X-mean)/sqrt(diag(covariance))``. A tuple ``(0,0,1)`` means z1²*z2.

    Marginal components and their variances are defined under product measure
    Q. Conditional components use the actual Gaussian P. Conditional Möbius
    effects are generally nonorthogonal. In particular a polynomial of degree
    two may have conditional Möbius effects involving more than two variables.
    Only requested sets (orders<=4), and their subsets, are calculated.
    """

    def __init__(self, mean, covariance, terms, *, singular="raise"):
        mu = np.asarray(mean, dtype=float)
        p = len(mu) if mu.ndim == 1 else 0
        mu, cov, scale, correlation = _gaussian_parameters(mu, covariance)
        if singular not in ("raise", "pinv"):
            raise ValueError("singular must be 'raise' or 'pinv'")
        if singular == "raise":
            try:
                np.linalg.cholesky(correlation)
            except np.linalg.LinAlgError as exc:
                raise ValueError(
                    "covariance must be positive definite; use singular='pinv' "
                    "explicitly for a singular Gaussian"
                ) from exc
        cleaned = {}
        for supplied, coefficient in dict(terms).items():
            key = tuple(supplied)
            if len(key) > 4 or any(
                isinstance(j, bool)
                or not isinstance(j, (int, np.integer))
                or j < 0
                or j >= p
                for j in key
            ):
                raise ValueError(
                    "monomials require zero-based indices and degree at most four"
                )
            if not np.isscalar(coefficient) or not np.isfinite(coefficient):
                raise ValueError("polynomial coefficients must be finite scalars")
            key = tuple(sorted(int(j) for j in key))
            cleaned[key] = cleaned.get(key, 0.0) + float(coefficient)
        self.mean, self.covariance, self.scale = mu, cov, scale
        self.correlation, self.n_features = correlation, p
        self.terms = {key: value for key, value in cleaned.items() if value != 0.0}
        self.singular = singular
        self._projections = {}
        self.variance = self.variance_for("conditional")

    def _standardize(self, X):
        return (_matrix(X, n_features=self.n_features) - self.mean) / self.scale

    @staticmethod
    def _evaluate_terms(Z, terms):
        result = np.zeros(len(Z))
        for key, coefficient in terms.items():
            result += coefficient * (np.prod(Z[:, key], axis=1) if key else 1.0)
        return result

    def predict(self, X):
        return self._evaluate_terms(self._standardize(X), self.terms)

    def _check_conditional_support(self, Z, known):
        if known and self.singular == "pinv":
            block = self.correlation[np.ix_(known, known)]
            support = block @ np.linalg.pinv(block, hermitian=True)
            observed = Z[:, known]
            if not np.allclose(observed, observed @ support.T, rtol=1e-8, atol=1e-9):
                raise ValueError(
                    "Observed values lie outside the singular Gaussian support"
                )

    def project(self, X, known, scheme):
        """Evaluate exact v_S; ``scheme`` explicitly chooses Q-product or P-joint."""
        Z = self._standardize(X)
        known = _known(known, self.n_features)
        if scheme == "conditional":
            self._check_conditional_support(Z, known)
        return self._evaluate_terms(Z, self.projection_terms(known, scheme))

    def _measure_covariance(self, scheme):
        if scheme not in ("marginal", "conditional"):
            raise ValueError("scheme must be marginal or conditional")
        return np.eye(self.n_features) if scheme == "marginal" else self.correlation

    def mean_for(self, scheme):
        return _gaussian_polynomial_moment(self.terms, self._measure_covariance(scheme))

    def variance_for(self, scheme):
        R = self._measure_covariance(scheme)
        centered = dict(self.terms)
        centered[()] = centered.get((), 0.0) - _gaussian_polynomial_moment(centered, R)
        value = _gaussian_polynomial_moment(_polynomial_multiply(centered, centered), R)
        if value < -1e-9:
            raise ArithmeticError("negative analytic polynomial variance")
        return float(max(value, 0.0))

    def projection_terms(self, known, scheme):
        """Exact polynomial coefficients of E[f|known] or product projection."""
        known = tuple(sorted(known))
        if len(set(known)) != len(known) or any(
            not isinstance(j, (int, np.integer))
            or isinstance(j, bool)
            or j < 0
            or j >= self.n_features
            for j in known
        ):
            raise ValueError("known must contain distinct valid indices")
        identity = scheme, known
        if identity in self._projections:
            return dict(self._projections[identity])
        if scheme == "conditional":
            B, residual = _gaussian_regression(
                self.correlation, known, singular=self.singular
            )
        elif scheme == "marginal":
            B = np.zeros((self.n_features, self.n_features))
            B[list(known), list(known)] = 1.0
            residual = np.diag(1.0 - np.diag(B))
        else:
            raise ValueError("scheme must be marginal or conditional")
        result = {}
        for monomial, coefficient in self.terms.items():
            degree = len(monomial)
            for bits in range(1 << degree):
                random = tuple(monomial[k] for k in range(degree) if bits & (1 << k))
                if len(random) % 2:
                    continue
                moment = _gaussian_polynomial_moment(
                    {tuple(sorted(random)): 1.0}, residual
                )
                if moment == 0.0:
                    continue
                polynomial = {(): coefficient * moment}
                for k, j in enumerate(monomial):
                    if not bits & (1 << k):
                        linear = {(int(i),): B[j, i] for i in known if B[j, i] != 0.0}
                        polynomial = _polynomial_multiply(polynomial, linear)
                for key, value in polynomial.items():
                    result[key] = result.get(key, 0.0) + value
        self._projections[identity] = {
            key: value for key, value in result.items() if value != 0.0
        }
        return dict(self._projections[identity])

    def component_terms(self, scheme, effects=None):
        effects = _gaussian_polynomial_effects(effects, self.n_features)
        result = {}
        for effect in effects:
            polynomial = {}
            for order in range(len(effect) + 1):
                for subset in combinations(effect, order):
                    sign = (-1.0) ** (len(effect) - order)
                    for key, value in self.projection_terms(subset, scheme).items():
                        polynomial[key] = polynomial.get(key, 0.0) + sign * value
            result[effect] = {
                key: value for key, value in polynomial.items() if value != 0.0
            }
        return result

    def components(self, X, scheme, effects=None):
        Z = self._standardize(X)
        terms = self.component_terms(scheme, effects)
        if scheme == "conditional":
            for key in terms:
                self._check_conditional_support(Z, key)
        components = {
            key: self._evaluate_terms(Z, polynomial)
            for key, polynomial in terms.items()
        }
        return float(self.projection_terms((), scheme).get((), 0.0)), components

    def energies(self, scheme, effects=None):
        """Exact VARIANCES, under Q (marginal) or P (conditional), not E[f_S²]."""
        R = self._measure_covariance(scheme)
        variance = self.variance_for(scheme)
        rows = []
        for effect, terms in self.component_terms(scheme, effects).items():
            component_mean = _gaussian_polynomial_moment(terms, R)
            centered = dict(terms)
            centered[()] = centered.get((), 0.0) - component_mean
            raw = _gaussian_polynomial_moment(
                _polynomial_multiply(centered, centered), R
            )
            if raw < -1e-9:
                raise ArithmeticError("negative analytic component variance")
            raw = float(max(raw, 0.0))
            energy = raw / variance if variance > 0.0 else np.nan
            rows.append(
                {
                    "effect": effect,
                    "features": effect,
                    "order": len(effect),
                    "scheme": scheme,
                    "raw_energy": raw,
                    "energy": energy,
                    "energy_shared": energy,
                    "energy_own": energy,
                    "variance": raw,
                    "second_moment": raw + component_mean**2,
                    "component_mean": component_mean,
                    "truth_variance": variance,
                    "model_variance": variance,
                    "outer_measure": "Q_product" if scheme == "marginal" else "P_joint",
                    "method": "analytic_wick_gaussian_polynomial",
                    "standard_error": 0.0,
                    "component_error_estimate": 0.0,
                    "energy_error_estimate": 0.0,
                    "accuracy_reached": True,
                    "accuracy_not_reached": False,
                    "stop_reason": "analytic",
                }
            )
        return pd.DataFrame(rows)

    def component_covariance(self, scheme, effects=None):
        """Exact covariance of the requested effects under Q or P, without MC."""
        terms = self.component_terms(scheme, effects)
        keys = tuple(terms)
        measure = self._measure_covariance(scheme)
        means = {
            key: _gaussian_polynomial_moment(value, measure)
            for key, value in terms.items()
        }
        matrix = [
            [
                _gaussian_polynomial_moment(
                    _polynomial_multiply(terms[left], terms[right]), measure
                )
                - means[left] * means[right]
                for right in keys
            ]
            for left in keys
        ]
        return pd.DataFrame(
            matrix,
            index=pd.Index(keys, tupleize_cols=False),
            columns=pd.Index(keys, tupleize_cols=False),
        )


class GaussianForestMarginalProjector:
    """Integrate every unknown coordinate over its independent Gaussian marginal.

    A leaf is an axis-aligned rectangle; its unknown-coordinate probability
    factors exactly. Values average across the actual trees. Float32 comparison
    semantics match sklearn's tree prediction. No forest is trained or changed.
    """

    def __init__(self, model, mean, covariance, *, check_X=None, chunk_size=128):
        self.model = model
        self.mean = np.asarray(mean, float)
        covariance = np.asarray(covariance, float)
        self.mean, covariance, _, _ = _gaussian_parameters(self.mean, covariance)
        self.n_features = len(self.mean)
        if covariance.shape != (self.n_features, self.n_features) or np.any(
            np.diag(covariance) <= 0
        ):
            raise ValueError("Positive finite marginal variances required")
        if not np.isfinite(covariance).all() or not np.isfinite(self.mean).all():
            raise ValueError("Gaussian parameters must be finite")
        self.scale = np.sqrt(np.diag(covariance))
        from rit.ensemble import RandomForestRegressor as RITForest
        from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
        from sklearn.utils.validation import check_is_fitted

        if not isinstance(
            model, (RandomForestRegressor, ExtraTreesRegressor, RITForest)
        ):
            raise TypeError(
                "Only fitted scalar RF/ExtraTrees/RIT regression forests are supported; boosting is not averaged as a forest"
            )
        check_is_fitted(model, ["estimators_", "n_features_in_"])
        if model.n_features_in_ != self.n_features:
            raise ValueError(
                "Gaussian mean/covariance must match the forest feature count"
            )
        trees = list(np.asarray(model.estimators_, dtype=object).reshape(-1))
        if not trees or any(not hasattr(tree, "tree_") for tree in trees):
            raise TypeError("Unsupported estimator structure")
        self.chunk_size = _positive_int(chunk_size, "chunk_size")
        lower, upper, values = [], [], []
        for tree in trees:
            raw = tree.tree_
            if raw.value.shape[1:] != (1, 1):
                raise NotImplementedError("Only scalar regression")
            stack = [
                (0, np.full(self.n_features, -np.inf), np.full(self.n_features, np.inf))
            ]
            while stack:
                node, lo, hi = stack.pop()
                left, right = (
                    int(raw.children_left[node]),
                    int(raw.children_right[node]),
                )
                if left == right:
                    lower.append(lo)
                    upper.append(hi)
                    values.append(float(raw.value[node, 0, 0]) / len(trees))
                else:
                    j, cut = int(raw.feature[node]), float(raw.threshold[node])
                    left_hi = hi.copy()
                    left_hi[j] = min(left_hi[j], cut)
                    right_lo = lo.copy()
                    right_lo[j] = max(right_lo[j], cut)
                    stack.append((right, right_lo, hi.copy()))
                    stack.append((left, lo.copy(), left_hi))
        self.lower, self.upper, self.values = (
            np.asarray(lower),
            np.asarray(upper),
            np.asarray(values),
        )

        # predict rounds raw inputs to float32. The effective Gaussian boundary
        # lies halfway between the last accepted and first rejected float32.
        def boundary(a):
            finite = np.isfinite(a)
            rounded = a[finite].astype(np.float32)
            accepted = np.where(
                rounded.astype(float) > a[finite],
                np.nextafter(rounded, np.float32(-np.inf)),
                rounded,
            )
            rejected = np.nextafter(accepted, np.float32(np.inf))
            out = a.copy()
            out[finite] = (accepted.astype(float) + rejected.astype(float)) / 2
            return out

        self.integration_lower = boundary(self.lower)
        self.integration_upper = boundary(self.upper)
        lo = (self.integration_lower - self.mean) / self.scale
        hi = (self.integration_upper - self.mean) / self.scale
        self.probabilities = np.where(
            lo > 0, ndtr(-lo) - ndtr(-hi), ndtr(hi) - ndtr(lo)
        )
        self._weights = {}
        if check_X is not None:
            np.testing.assert_allclose(
                self.project(check_X, tuple(range(self.n_features))),
                model.predict(check_X),
                rtol=1e-10,
                atol=1e-10,
                err_msg="Leaf export does not reproduce the supplied RF",
            )

    def project(self, X, known):
        X = np.asarray(X, float)
        known = _known(known, self.n_features)
        if X.ndim != 2 or X.shape[1] != self.n_features or not np.isfinite(X).all():
            raise ValueError("X shape/values mismatch")
        if len(set(known)) != len(known) or any(
            j < 0 or j >= self.n_features for j in known
        ):
            raise ValueError("Known coordinates must be distinct valid indices")
        if known not in self._weights:
            missing = [j for j in range(self.n_features) if j not in known]
            weights = self.values * np.prod(self.probabilities[:, missing], axis=1)
            self._weights[known] = weights
        weights = self._weights[known]
        if not known:
            return np.full(len(X), float(weights.sum()))
        out = np.zeros(len(X))
        for offset in range(0, len(X), self.chunk_size):
            # sklearn casts incoming features to float32 before threshold checks.
            batch = X[offset : offset + self.chunk_size].astype(np.float32)
            membership = np.ones((len(batch), len(self.values)), dtype=bool)
            for j in known:
                membership &= (batch[:, j, None] > self.lower[None, :, j]) & (
                    batch[:, j, None] <= self.upper[None, :, j]
                )
            out[offset : offset + len(batch)] = membership @ weights
        return out

    def components(self, X, effects):
        needed = {()}
        for effect in effects:
            for n in range(1, len(effect) + 1):
                needed.update(combinations(effect, n))
        projections = {key: self.project(X, key) for key in needed}
        result = {}
        for effect in effects:
            value = np.zeros(len(X))
            for n in range(len(effect) + 1):
                for key in combinations(effect, n):
                    value += (-1) ** (len(effect) - n) * projections[key]
            result[tuple(effect)] = value
        return float(projections[()][0]), result
