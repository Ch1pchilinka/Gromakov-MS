from numbers import Integral

import numpy as np


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def _seed(value):
    return None if value is None else _integer(value, 'seed', 0)


def _number(value, name):
    if isinstance(value, (bool, np.bool_)) or np.ndim(value) != 0 or np.iscomplexobj(value):
        raise ValueError(f'{name} must be a finite real number')
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f'{name} must be a finite real number') from error
    if not np.isfinite(result):
        raise ValueError(f'{name} must be finite')
    return result


def _vector(value, size, name):
    if np.iscomplexobj(value):
        raise ValueError(f'{name} must contain real numbers')
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f'{name} must contain real numbers') from error
    if array.ndim == 0:
        array = np.full(size, float(array))
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f'{name} must be finite: a scalar or a vector of length {size}')
    return array


def _matrix_root(matrix, size, *, correlation=False):
    if np.iscomplexobj(matrix):
        raise ValueError('Covariance/correlation matrix must be real')
    try:
        matrix = np.asarray(matrix, dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('Covariance/correlation matrix must be numeric') from error
    if matrix.shape != (size, size) or not np.isfinite(matrix).all():
        raise ValueError(f'Matrix must be finite with shape ({size}, {size})')
    tolerance = 128 * np.finfo(float).eps * size * max(1., np.linalg.norm(matrix, ord=2))
    if not np.allclose(matrix, matrix.T, rtol=0, atol=tolerance):
        raise ValueError('Covariance/correlation matrix must be symmetric')
    if np.any(np.diag(matrix) < 0):
        raise ValueError('Covariance diagonal must be nonnegative')
    if correlation and not np.allclose(np.diag(matrix), 1., rtol=0, atol=tolerance):
        raise ValueError('Correlation matrix must have a unit diagonal')
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    if values.min() < -tolerance:
        raise ValueError('Covariance/correlation matrix must be positive semidefinite')
    # Only negative roundoff is clipped: genuinely indefinite matrices fail.
    return (vectors * np.sqrt(np.maximum(values, 0))) @ vectors.T


def _correlation(value, size):
    if value is None:
        value = 0.
    if np.ndim(value) != 0:
        return _matrix_root(value, size, correlation=True), False
    rho = _number(value, 'correlation')
    if size == 1:
        if rho != 0:
            raise ValueError('Nonzero correlation needs at least two features')
        return np.eye(1), False
    lower = -1 / (size - 1)
    if not lower <= rho <= 1:
        raise ValueError(f'Common correlation for {size} features must be in [{lower:g}, 1]')
    matrix = np.full((size, size), rho)
    np.fill_diagonal(matrix, 1.)
    return _matrix_root(matrix, size, correlation=True), rho == 1


def _draw_features(n, p, distribution, params, correlation, rng):
    if params is not None and not isinstance(params, dict):
        raise ValueError('distribution_params must be a dictionary')
    params = dict(params or {})
    distribution = str(distribution).lower()
    if distribution in ('gaussian', 'multivariate_normal'):
        distribution = 'normal'
    if distribution == 'normal' and ('covariance' in params or 'covariance_max' in params):
        if 'covariance' in params and 'covariance_max' in params:
            raise ValueError('Pass covariance or covariance_max, not both')
        if correlation is not None and (np.ndim(correlation) != 0 or _number(correlation, 'correlation') != 0):
            raise ValueError('Specify either covariance or correlation')
        if 'loc' in params and 'mean' in params:
            raise ValueError('Pass mean or loc, not both')
        mean = _vector(params.pop('mean', params.pop('loc', 0.)), p, 'mean')
        endpoint = params.pop('covariance', params.pop('covariance_max', None))
        _matrix_root(endpoint, p)
        endpoint = np.asarray(endpoint, dtype=float)
        level = _number(params.pop('level', 1.), 'level')
        if not 0 <= level <= 1:
            raise ValueError('level must be between 0 and 1')
        if params:
            raise ValueError('Unknown covariance parameters: ' + ', '.join(params))
        covariance = float(level) * endpoint
        np.fill_diagonal(covariance, np.diag(endpoint))
        return rng.standard_normal((n, p)) @ _matrix_root(covariance, p) + mean
    root, identical = _correlation(correlation, p)
    latent = rng.standard_normal((n, p))
    latent = np.repeat(latent[:, [0]], p, axis=1) if identical else latent @ root
    if distribution == 'normal':
        if 'mean' in params and 'loc' in params:
            raise ValueError('Pass mean or loc, not both')
        if 'std' in params and 'scale' in params:
            raise ValueError('Pass std or scale, not both')
        mean = _vector(params.pop('mean', params.pop('loc', 0.)), p, 'mean')
        scale = _vector(params.pop('std', params.pop('scale', 1.)), p, 'scale')
        if np.any(scale <= 0):
            raise ValueError('Normal scale must be positive')
        X = mean + scale * latent
    else:
        from scipy.special import ndtr
        u = np.clip(ndtr(latent), np.finfo(float).eps, 1 - np.finfo(float).eps)
        if distribution == 'uniform':
            low = _vector(params.pop('low', -1.), p, 'low')
            high = _vector(params.pop('high', 1.), p, 'high')
            if np.any(high <= low):
                raise ValueError('Uniform high must exceed low')
            X = low + (high - low) * u
        elif distribution == 'bernoulli':
            probability = _vector(params.pop('p', .5), p, 'p')
            if np.any((probability < 0) | (probability > 1)):
                raise ValueError('Bernoulli p must be between 0 and 1')
            X = (u < probability).astype(float)
        elif distribution == 'laplace':
            loc = _vector(params.pop('loc', 0.), p, 'loc')
            scale = _vector(params.pop('scale', 1.), p, 'scale')
            if np.any(scale <= 0):
                raise ValueError('Laplace scale must be positive')
            X = loc - scale * np.sign(u - .5) * np.log1p(-2 * np.abs(u - .5))
        elif distribution == 'lognormal':
            mean = _vector(params.pop('mean', 0.), p, 'mean')
            sigma = _vector(params.pop('sigma', 1.), p, 'sigma')
            if np.any(sigma <= 0):
                raise ValueError('Lognormal sigma must be positive')
            with np.errstate(over='ignore'):
                X = np.exp(mean + sigma * latent)
        elif distribution in ('student_t', 't'):
            from scipy.stats import t
            df = _vector(params.pop('df', 5.), p, 'df')
            if np.any(df <= 0):
                raise ValueError('Student-t df must be positive')
            X = t.ppf(u, df)
        else:
            raise ValueError('distribution: normal, uniform, bernoulli, laplace, lognormal, student_t')
    if params:
        raise ValueError('Unknown distribution parameters: ' + ', '.join(params))
    if not np.isfinite(X).all():
        raise ValueError('Distribution parameters produced nonfinite features')
    return X


def _target_values(X, name, competitor=1.):
    """Original formulas evaluated on the supplied X; no hidden centering."""
    name = {'pair': 'product', 'pure_triple_product': 'triple',
            'pure_fourth_order': 'quadruple', 'squared_sum': 'square_sum',
            'triple_with_main': 'main_triple', 'and3': 'threshold_triple',
            'binary_and3': 'threshold_triple'}.get(name, name)
    def need(count):
        if X.shape[1] < count:
            raise ValueError(f'{name} needs at least {count} features')
    if name == 'sum':
        need(2); return X[:, 0] + X[:, 1]
    if name == 'product':
        need(2); return X[:, 0] * X[:, 1]
    if name == 'pair_plus_main':
        need(3); return X[:, 0] * X[:, 1] + X[:, 2]
    if name == 'pair_main':
        need(3); return 2 * X[:, 2] + X[:, 0] * X[:, 1]
    if name == 'main_pair':
        need(3); return 3 * X[:, 2] + X[:, 0] * X[:, 1]
    if name == 'triple':
        need(3); return np.prod(X[:, :3], axis=1)
    if name == 'quadruple':
        need(4); return np.prod(X[:, :4], axis=1)
    if name == 'triple_main':
        need(4); return np.prod(X[:, :3], axis=1) + competitor * X[:, 3]
    if name == 'demo_triple_main':
        need(3); return 5 * X[:, 2] + np.prod(X[:, :3], axis=1)
    if name == 'main_triple':
        need(4); return 5 * X[:, 0] + X[:, 1] * X[:, 2] * X[:, 3]
    if name == 'triple_disjoint_pair':
        need(5); return np.prod(X[:, :3], axis=1) + competitor * X[:, 3] * X[:, 4]
    if name == 'triple_overlap_pair':
        need(3); return np.prod(X[:, :3], axis=1) + competitor * X[:, 0] * X[:, 1]
    if name == 'mixed':
        need(10); return np.prod(X[:, :3], axis=1) + X[:, 3] * X[:, 4] + np.prod(X[:, 5:9], axis=1) + X[:, 9]
    if name == 'nonlinear_pair':
        need(3); return np.sin(X[:, 0] * X[:, 1]) + X[:, 2]
    if name == 'additive':
        need(2); return sum((1 + j / X.shape[1]) * np.sin(2 * X[:, j]) for j in range(X.shape[1]))
    if name in ('and', 'or', 'xor', 'xor3', 'threshold_pair', 'threshold_triple'):
        count = 3 if name in ('xor3', 'threshold_triple') else 2
        need(count); bits = X[:, :count] > 0
        if name in ('and', 'threshold_pair', 'threshold_triple'):
            return np.all(bits, axis=1).astype(int)
        if name == 'or':
            return np.any(bits, axis=1).astype(int)
        return np.logical_xor.reduce(bits, axis=1).astype(int)
    if name == 'linear':
        need(3); return 2 * X[:, 0] + .7 * X[:, 2]
    if name == 'add_product':
        need(2); return X[:, 0] + X[:, 1] + .8 * X[:, 0] * X[:, 1]
    if name == 'square_sum':
        need(2); return (X[:, 0] + X[:, 1]) ** 2
    if name == 'sin_product':
        need(2); return np.sin(3 * X[:, 0] * X[:, 1])
    if name == 'sin_plus_product':
        need(4); return 1.5 * np.sin(X[:, 0]) + .7 * np.cos(X[:, 3]) + X[:, 0] * X[:, 1]
    if name == 'disjoint_pairs':
        need(5); return X[:, 0] * X[:, 2] + .5 * X[:, 1] * X[:, 3] + 1.5 * X[:, 4]
    if name == 'benchmark_mixed':
        need(9)
        return (X[:, 0] * X[:, 1] + .4 * X[:, 2] * X[:, 3] + 1.7 * X[:, 4]
                + .5 * (X[:, 5] ** 2 - 1) + .7 * np.sin(X[:, 6]) + .2 * X[:, 7] * X[:, 8])
    if name == 'five_mixed':
        need(5)
        return (X[:, 0] * X[:, 1] + .4 * X[:, 2] * X[:, 3] + 1.7 * X[:, 4]
                + .5 * (X[:, 3] ** 2 - 1) + .7 * np.sin(X[:, 4]))
    if name == 'nonlinear_additive':
        need(4); return X[:, 0] ** 2 + np.sin(2 * X[:, 1]) + .5 * np.cos(X[:, 2]) + .3 * np.abs(X[:, 3])
    if name == 'piecewise_additive':
        need(3); return (X[:, 0] > 0).astype(float) + .8 * np.tanh(2 * X[:, 1]) + .4 * np.abs(X[:, 2])
    if name == 'multiple_inside_block':
        need(5); return X[:, 0] * X[:, 1] + .7 * X[:, 2] * X[:, 3] + .3 * X[:, 0] * X[:, 4]
    if name == 'cross_block_pairs':
        need(8); return X[:, 0] * X[:, 5] + .7 * X[:, 1] * X[:, 6] + .4 * X[:, 2] * X[:, 7]
    if name == 'five_cross_block_pairs':
        need(5); return X[:, 0] * X[:, 3] + X[:, 1] * X[:, 4]
    if name == 'outside_block_pairs':
        need(10); return X[:, 5] * X[:, 6] + .5 * X[:, 7] * X[:, 8] + 1.2 * X[:, 9]
    if name == 'five_outside_block_pairs':
        need(5); return X[:, 3] * X[:, 4]
    if name == 'proxy_trap':
        need(7); return X[:, 0] * X[:, 5] + .8 * X[:, 6]
    if name == 'five_proxy_trap':
        need(4); return X[:, 0] * X[:, 3]
    if name == 'signed_competing_pairs':
        need(8); return X[:, 0] * X[:, 5] - X[:, 1] * X[:, 6] + .5 * X[:, 2] * X[:, 7]
    if name == 'weak_interaction':
        need(5); return 2 * X[:, 4] + .15 * X[:, 0] * X[:, 1]
    if name == 'unequal_interaction_strength':
        need(5); return X[:, 0] * X[:, 1] + .05 * X[:, 2] * X[:, 3] + 2 * X[:, 4]
    if name == 'shared_feature_pairs':
        need(4); return X[:, 0] * X[:, 1] + .8 * X[:, 0] * X[:, 2] + .5 * X[:, 0] * X[:, 3]
    if name == 'overlapping_pairs':
        need(4); return X[:, 0] * X[:, 1] + .8 * X[:, 1] * X[:, 2] + .6 * X[:, 2] * X[:, 3]
    if name == 'nonlinear_sum_interaction':
        need(4); return np.sin(X[:, 0] + X[:, 1]) + .4 * X[:, 2] * X[:, 3]
    raise ValueError(f'Unknown target {name!r}; use a supported name or target=lambda X: ...')


def make_synthetic(name=None, n_samples=2000, n_features=10, *, distribution='normal',
                   distribution_params=None, correlation=0., noise=0., seed=0,
                   target=None, competitor=1.):
    """Return X (n_samples, n_features), y (n_samples,).

    ``target`` may be a callable or a name; default is product. Classic mixed
    uses ten columns; benchmark_mixed and five_mixed preserve the other formulas.
    ``competitor`` multiplies the extra term in triple_main/disjoint/overlap.
    For N(mean, Sigma), pass distribution_params={'mean': ..., 'covariance': ...}.
    Optional 'level' scales only off-diagonal covariances from zero to one.
    Boolean targets use X>0 and reject Gaussian target noise. Features retain
    their requested distribution. All random draws use a local default_rng.
    """
    n = _integer(n_samples, 'n_samples')
    p = _integer(n_features, 'n_features')
    if name is not None and target is not None:
        raise ValueError('Specify name or target, not both')
    chosen = target if target is not None else ('product' if name is None else name)
    if not isinstance(chosen, str) and not callable(chosen):
        raise ValueError('target must be a known name or a callable')
    noise = _number(noise, 'noise')
    if noise < 0:
        raise ValueError('noise must be a finite nonnegative standard deviation')
    competitor = _number(competitor, 'competitor')
    rng = np.random.default_rng(_seed(seed))
    X = _draw_features(n, p, distribution, distribution_params, correlation, rng)
    y = np.asarray(chosen(X) if callable(chosen) else _target_values(X, chosen, float(competitor)))
    if (y.shape != (n,) or np.iscomplexobj(y)
            or not (np.issubdtype(y.dtype, np.number) or y.dtype == bool) or not np.isfinite(y).all()):
        raise ValueError('Target must return a finite numeric vector with one value per row')
    binary = isinstance(chosen, str) and chosen in ('and', 'or', 'xor', 'xor3', 'and3', 'binary_and3', 'threshold_pair', 'threshold_triple')
    if binary and noise:
        raise ValueError('Gaussian noise is not supported for Boolean class labels')
    if noise:
        y = y + rng.normal(0, float(noise), n)
    return X, y


def add_feature_copies(X, feature=0, n_copies=1, *, noise=0., seed=0):
    """Append n_copies of column feature; noise is the added Gaussian std.

    feature is a zero-based column index. X is never modified. noise=0 gives
    byte-identical copies; increasing n_copies preserves earlier copies.
    """
    X = np.asarray(X)
    if (X.ndim != 2 or not X.shape[0] or not X.shape[1] or np.iscomplexobj(X)
            or not np.issubdtype(X.dtype, np.number) or not np.isfinite(X).all()):
        raise ValueError('X must be a nonempty finite numeric matrix')
    feature = _integer(feature, 'feature', 0)
    if feature >= X.shape[1]:
        raise ValueError('feature is outside X columns')
    count = _integer(n_copies, 'n_copies', 0)
    noise = _number(noise, 'noise')
    if noise < 0:
        raise ValueError('noise must be a finite nonnegative standard deviation')
    rng = np.random.default_rng(_seed(seed))
    columns = [X.copy()]
    for _ in range(count):
        copy = X[:, feature].copy()
        if noise:
            copy = copy + rng.normal(0, float(noise), len(X))
        columns.append(copy[:, None])
    return np.column_stack(columns)
