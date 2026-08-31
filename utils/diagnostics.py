"""
Model and Spatial Diagnostics
==============================
Diagnostics that a reviewer of a spatial machine-learning study will expect, and
that a single deterministic prediction surface cannot provide on its own:

  * Moran's I of the model residuals - did the model absorb the spatial structure?
  * Empirical variogram range - the distance at which observations stop being
    correlated, which is the defensible basis for a cross-validation buffer.
  * Permutation importance - impurity-based importance is biased towards
    continuous and high-cardinality predictors (Strobl et al., 2007).
  * Area of Applicability - the part of the map that is environmentally similar
    enough to the training data for the prediction to mean anything at all
    (Meyer & Pebesma, 2021).

References
----------
Meyer, H., & Pebesma, E. (2021). Predicting into unknown space? Estimating the
    area of applicability of spatial prediction models. Methods in Ecology and
    Evolution, 12(9), 1620-1633. https://doi.org/10.1111/2041-210X.13650
Moran, P.A.P. (1950). Notes on continuous stochastic phenomena. Biometrika, 37, 17-23.
Strobl, C., Boulesteix, A.-L., Zeileis, A., & Hothorn, T. (2007). Bias in random
    forest variable importance measures. BMC Bioinformatics, 8, 25.
Valavi, R., Elith, J., Lahoz-Monfort, J.J., & Guillera-Arroita, G. (2019). blockCV.
    Methods in Ecology and Evolution, 10(2), 225-232.
"""

import math
from typing import Dict, List, Optional, Sequence

import numpy as np

# Above this many points the O(n^2) routines subsample rather than crawl.
MAX_EXACT_POINTS = 3000


def _kdtree(coords):
    try:
        from scipy.spatial import cKDTree
        return cKDTree(coords)
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Moran's I
# --------------------------------------------------------------------------- #

def morans_i(values, x_coords, y_coords, k: int = 8) -> Dict:
    """
    Moran's I with row-standardised k-nearest-neighbour weights.

    Applied to model residuals this answers the question a reviewer will ask:
    is there spatial structure left that the predictors did not explain?

    Returns
    -------
    dict with I, expected_i, variance, z_score, p_value, k, n, interpretation.
    Returns {'ok': False, ...} when the sample is too small to be meaningful.
    """
    z = np.asarray(values, dtype=float)
    coords = np.column_stack([np.asarray(x_coords, float), np.asarray(y_coords, float)])
    n = len(z)

    if n < 10:
        return {'ok': False, 'reason': f'Only {n} points; Moran\'s I needs at least 10.'}
    if not np.isfinite(z).all():
        return {'ok': False, 'reason': 'Residuals contain non-finite values.'}
    if np.std(z) == 0:
        return {'ok': False, 'reason': 'Residuals are constant.'}

    k = int(max(1, min(k, n - 1)))

    tree = _kdtree(coords)
    if tree is not None:
        _, idx = tree.query(coords, k=k + 1)
        neighbours = np.atleast_2d(idx)[:, 1:]
    else:
        neighbours = np.empty((n, k), dtype=int)
        for i in range(n):
            d = np.sqrt(((coords - coords[i]) ** 2).sum(axis=1))
            d[i] = np.inf
            neighbours[i] = np.argsort(d)[:k]

    # Row-standardised weight matrix (each row sums to 1)
    w = np.zeros((n, n), dtype=float)
    rows = np.repeat(np.arange(n), k)
    w[rows, neighbours.ravel()] = 1.0 / k

    zc = z - z.mean()
    s0 = w.sum()
    numerator = float(zc @ w @ zc)
    denominator = float((zc ** 2).sum())
    i_stat = (n / s0) * (numerator / denominator)

    expected = -1.0 / (n - 1)
    s1 = 0.5 * float(((w + w.T) ** 2).sum())
    s2 = float(((w.sum(axis=1) + w.sum(axis=0)) ** 2).sum())
    var = ((n ** 2 * s1 - n * s2 + 3 * s0 ** 2) / (s0 ** 2 * (n ** 2 - 1))) - expected ** 2

    if var <= 0:
        return {'ok': False, 'reason': 'Degenerate weight structure; variance <= 0.'}

    zscore = (i_stat - expected) / math.sqrt(var)
    p_value = math.erfc(abs(zscore) / math.sqrt(2.0))   # two-sided

    if p_value >= 0.05:
        interp = ('No significant spatial autocorrelation left in the residuals '
                  '(p >= 0.05) - the predictors absorbed the spatial structure.')
    elif i_stat > expected:
        interp = ('Residuals are still positively autocorrelated (p < 0.05): '
                  'a spatially structured driver is missing from the predictors.')
    else:
        interp = ('Residuals are negatively autocorrelated (p < 0.05), which usually '
                  'points at over-smoothing or an artefact of the sampling design.')

    return {
        'ok': True,
        'i': float(i_stat),
        'expected_i': float(expected),
        'variance': float(var),
        'z_score': float(zscore),
        'p_value': float(p_value),
        'k': k,
        'n': n,
        'interpretation': interp,
    }


# --------------------------------------------------------------------------- #
# Empirical variogram
# --------------------------------------------------------------------------- #

def _exponential_model(h, nugget, sill, rng):
    return nugget + sill * (1.0 - np.exp(-3.0 * h / rng))


def variogram_range(values, x_coords, y_coords, n_lags: int = 20,
                    random_state: int = 42) -> Dict:
    """
    Estimate the range of spatial autocorrelation from an empirical variogram.

    This is the quantity a buffered/blocked cross-validation should be sized on
    (Valavi et al., 2019); a buffer derived from nearest-neighbour spacing only
    describes the sampling design, not the phenomenon.

    Returns
    -------
    dict with range, nugget, sill, method, lags, gamma  (or ok=False).
    """
    z = np.asarray(values, dtype=float)
    coords = np.column_stack([np.asarray(x_coords, float), np.asarray(y_coords, float)])
    n = len(z)
    if n < 20:
        return {'ok': False, 'reason': f'Only {n} points; a variogram needs at least 20.'}

    rng_state = np.random.RandomState(random_state)
    if n > MAX_EXACT_POINTS:
        sel = rng_state.choice(n, MAX_EXACT_POINTS, replace=False)
        z, coords, n = z[sel], coords[sel], MAX_EXACT_POINTS

    iu = np.triu_indices(n, k=1)
    d = np.sqrt(((coords[iu[0]] - coords[iu[1]]) ** 2).sum(axis=1))
    semi = 0.5 * (z[iu[0]] - z[iu[1]]) ** 2

    max_lag = float(np.percentile(d, 50))     # standard: half the maximum distance
    if max_lag <= 0:
        return {'ok': False, 'reason': 'All points share the same location.'}

    edges = np.linspace(0.0, max_lag, n_lags + 1)
    centres, gammas, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (d > lo) & (d <= hi)
        if m.sum() >= 10:                     # too few pairs -> unstable lag
            centres.append(0.5 * (lo + hi))
            gammas.append(float(semi[m].mean()))
            counts.append(int(m.sum()))

    if len(centres) < 4:
        return {'ok': False, 'reason': 'Too few point pairs to build a variogram.'}

    centres = np.array(centres)
    gammas = np.array(gammas)
    total_variance = float(np.var(z))

    counts_arr = np.array(counts, dtype=float)

    # Preferred: least-squares fit of an exponential model, weighted by the number
    # of pairs in each lag (Cressie weighting) so that sparse far lags - which are
    # the noisiest - cannot dominate the fit.
    try:
        from scipy.optimize import curve_fit
        p0 = [max(gammas.min(), 1e-9), max(total_variance, 1e-9), max_lag / 3.0]
        # A range beyond the sampling window is not estimable, so do not let the
        # optimiser wander there.
        bounds = ([0.0, 1e-12, centres[0] * 0.5],
                  [max(gammas) * 2 + 1e-9, max(gammas) * 5 + 1e-9, max_lag])
        popt, _ = curve_fit(_exponential_model, centres, gammas, p0=p0,
                            bounds=bounds, sigma=1.0 / np.sqrt(counts_arr),
                            absolute_sigma=False, maxfev=20000)
        nugget, sill, rng_val = (float(v) for v in popt)
        if np.isfinite(rng_val) and rng_val > 0:
            resolved = rng_val < 0.95 * max_lag
            return {'ok': True, 'range': rng_val, 'nugget': nugget, 'sill': sill,
                    'method': 'exponential model fit (pair-weighted)',
                    'resolved': resolved, 'max_lag': max_lag,
                    'lags': centres.tolist(), 'gamma': gammas.tolist(),
                    'n_pairs': counts, 'total_variance': total_variance}
    except Exception:
        pass

    # Fallback: first lag reaching 95% of the sample variance.
    reached = np.where(gammas >= 0.95 * total_variance)[0]
    rng_val = float(centres[reached[0]]) if len(reached) else float(centres[-1])
    return {'ok': True, 'range': rng_val, 'nugget': float(gammas[0]),
            'sill': total_variance, 'method': 'empirical (95% of sample variance)',
            'resolved': bool(len(reached)), 'max_lag': max_lag,
            'lags': centres.tolist(), 'gamma': gammas.tolist(), 'n_pairs': counts,
            'total_variance': total_variance}


# --------------------------------------------------------------------------- #
# Permutation importance
# --------------------------------------------------------------------------- #

def permutation_importance_scores(model, X, y, feature_names: Sequence[str],
                                  n_repeats: int = 20,
                                  random_state: int = 42) -> Dict:
    """
    Permutation importance on held-out data.

    Impurity-based importances (``feature_importances_``) are biased towards
    continuous and high-cardinality predictors, and one-hot encoding fragments a
    categorical variable's importance across its dummy columns (Strobl et al.,
    2007). Permutation importance measures the actual loss in predictive skill.

    Returns
    -------
    dict: {feature: {'mean': .., 'std': ..}} plus 'metric' and 'n_repeats'.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    try:
        from sklearn.inspection import permutation_importance
        r = permutation_importance(model, X, y, n_repeats=n_repeats,
                                   random_state=random_state, scoring='r2')
        means, stds = r.importances_mean, r.importances_std
    except Exception:
        from sklearn.metrics import r2_score
        rng = np.random.RandomState(random_state)
        base = r2_score(y, model.predict(X))
        means, stds = [], []
        for j in range(X.shape[1]):
            drops = []
            for _ in range(n_repeats):
                Xp = X.copy()
                rng.shuffle(Xp[:, j])
                drops.append(base - r2_score(y, model.predict(Xp)))
            means.append(float(np.mean(drops)))
            stds.append(float(np.std(drops)))
        means, stds = np.array(means), np.array(stds)

    return {
        'scores': {name: {'mean': float(m), 'std': float(s)}
                   for name, m, s in zip(feature_names, means, stds)},
        'metric': 'decrease in R2 when the predictor is shuffled',
        'n_repeats': int(n_repeats),
    }


# --------------------------------------------------------------------------- #
# Area of Applicability (Meyer & Pebesma, 2021)
# --------------------------------------------------------------------------- #

def build_aoa_model(X_train_scaled, importances: Optional[Sequence[float]] = None,
                    cv_folds: Optional[List] = None) -> Dict:
    """
    Prepare the Area of Applicability reference from the training data.

    The dissimilarity index (DI) of a new location is its distance to the nearest
    training point, in importance-weighted predictor space, divided by the mean
    of all pairwise training distances. Locations whose DI exceeds the threshold
    derived from the training data are *outside* the area of applicability: the
    model is extrapolating there and its prediction should not be interpreted.

    Parameters
    ----------
    X_train_scaled : np.ndarray (n, p)  - already centred/scaled
    importances : per-predictor weights (e.g. permutation importance); if None,
        every predictor is weighted equally.
    cv_folds : list of (train_idx, test_idx); when given, each training point's
        nearest neighbour is taken from *outside* its own fold, as in CAST.

    Returns
    -------
    dict carrying everything needed to score new data later (also picklable).
    """
    X = np.asarray(X_train_scaled, dtype=float)
    n, p = X.shape

    if importances is None:
        w = np.ones(p, dtype=float)
    else:
        w = np.asarray(importances, dtype=float).copy()
        w[~np.isfinite(w)] = 0.0
        w[w < 0] = 0.0                     # a negative permutation score means "no signal"
        if w.sum() <= 0:
            w = np.ones(p, dtype=float)
    w = w / w.sum() * p                    # keep the average weight at 1

    Xw = X * w

    iu = np.triu_indices(n, k=1)
    pair_d = np.sqrt(((Xw[iu[0]] - Xw[iu[1]]) ** 2).sum(axis=1))
    mean_d = float(pair_d.mean()) if pair_d.size else 1.0
    if mean_d <= 0:
        mean_d = 1.0

    # Nearest-neighbour distance of each training point
    full = np.sqrt(((Xw[:, None, :] - Xw[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(full, np.inf)
    if cv_folds:
        nn = np.full(n, np.inf)
        for train_idx, test_idx in cv_folds:
            if len(train_idx) == 0 or len(test_idx) == 0:
                continue
            block = full[np.ix_(test_idx, train_idx)]
            nn[test_idx] = np.minimum(nn[test_idx], block.min(axis=1))
        nn[~np.isfinite(nn)] = full.min(axis=1)[~np.isfinite(nn)]
    else:
        nn = full.min(axis=1)

    di_train = nn / mean_d
    q25, q75 = np.percentile(di_train, [25, 75])
    threshold = float(q75 + 1.5 * (q75 - q25))

    return {
        'weights': w.tolist(),
        'mean_pairwise_distance': mean_d,
        'threshold': threshold,
        'di_train_median': float(np.median(di_train)),
        'di_train_max': float(di_train.max()),
        'n_train': int(n),
        'reference': 'Meyer & Pebesma (2021), Methods Ecol. Evol. 12(9), 1620-1633',
        '_X': Xw,          # weighted training matrix, used by dissimilarity_index()
    }


def dissimilarity_index(aoa_model: Dict, X_new_scaled) -> np.ndarray:
    """DI of new (already scaled) observations against the AOA reference."""
    w = np.asarray(aoa_model['weights'], dtype=float)
    Xw = np.asarray(X_new_scaled, dtype=float) * w
    train = np.asarray(aoa_model['_X'], dtype=float)

    tree = _kdtree(train)
    if tree is not None:
        d, _ = tree.query(Xw, k=1)
        d = np.asarray(d, dtype=float).ravel()
    else:
        d = np.empty(len(Xw))
        for i, row in enumerate(Xw):
            d[i] = np.sqrt(((train - row) ** 2).sum(axis=1)).min()
    return d / aoa_model['mean_pairwise_distance']


def inside_aoa(aoa_model: Dict, X_new_scaled) -> np.ndarray:
    """Boolean mask: True where the model may legitimately be applied."""
    return dissimilarity_index(aoa_model, X_new_scaled) <= aoa_model['threshold']


# --------------------------------------------------------------------------- #
# Prediction uncertainty
# --------------------------------------------------------------------------- #

def supports_tree_uncertainty(model) -> bool:
    """True for forests whose individual trees can be queried."""
    return hasattr(model, 'estimators_') and len(getattr(model, 'estimators_', [])) > 1


def tree_prediction_std(model, X) -> Optional[np.ndarray]:
    """
    Standard deviation of the individual tree predictions of a forest.

    A spread, not a calibrated confidence interval - but it is the honest way to
    show which parts of the map the model itself disagrees about.
    """
    if not supports_tree_uncertainty(model):
        return None
    X = np.asarray(X, dtype=float)
    preds = np.empty((len(model.estimators_), X.shape[0]), dtype=np.float64)
    for i, est in enumerate(model.estimators_):
        preds[i] = est.predict(X)
    return preds.std(axis=0)


# --------------------------------------------------------------------------- #
# Independent validation
# --------------------------------------------------------------------------- #

def evaluate_against_observations(observed, predicted) -> Dict:
    """
    Compare predictions with an independent observation set.

    Spearman's rho matters more than R2 here: an external source (trail counters,
    geotagged photos, GPS tracks) is rarely on the same scale as the model target,
    so rank agreement is the defensible claim.
    """
    obs = np.asarray(observed, dtype=float)
    pred = np.asarray(predicted, dtype=float)
    m = np.isfinite(obs) & np.isfinite(pred)
    obs, pred = obs[m], pred[m]
    n = len(obs)
    if n < 5:
        return {'ok': False, 'reason': f'Only {n} usable validation points (need 5).'}

    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
    out = {
        'ok': True,
        'n': n,
        'r2': float(r2_score(obs, pred)),
        'rmse': float(np.sqrt(mean_squared_error(obs, pred))),
        'mae': float(mean_absolute_error(obs, pred)),
    }
    try:
        from scipy.stats import spearmanr, pearsonr
        rho, p_rho = spearmanr(obs, pred)
        r, p_r = pearsonr(obs, pred)
        out.update({'spearman_rho': float(rho), 'spearman_p': float(p_rho),
                    'pearson_r': float(r), 'pearson_p': float(p_r)})
    except Exception:
        pass
    return out
