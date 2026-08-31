"""
Spatial Validation Utilities
=============================
Addresses the critical methodological flaw identified in the evaluation:
  - Standard train/test split causes optimistic bias due to spatial autocorrelation.
  - Spatial k-fold cross-validation (geographic blocking) must be used instead.

References
----------
Roberts et al. (2017). Cross-validation strategies for data with temporal,
    spatial, hierarchical, or phylogenetic structure. Ecography, 40(8), 913-929.

Valavi et al. (2019). blockCV: An r package for generating spatially or
    environmentally buffered folds for k-fold cross-validation of species
    distribution models. Methods in Ecology and Evolution, 10(2), 225-232.
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Optional

# A block grid finer than the number of folds keeps the geographic blocking
# meaningful: with one block per fold the "spatial" split degenerates into
# a handful of quadrants (Valavi et al., 2019).
BLOCKS_PER_FOLD = 4

# Minimum share of the non-test points that must survive buffering, otherwise
# the buffer is shrunk. Without this the auto buffer could wipe out virtually
# the whole training set on clustered survey data.
MIN_TRAIN_FRACTION = 0.5


def _pairwise_min_distance(x_coords: np.ndarray, y_coords: np.ndarray) -> np.ndarray:
    """Nearest-neighbour distance for every point."""
    coords = np.column_stack([x_coords, y_coords])
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(coords)
        # k=2 → first neighbour is the point itself
        dist, _ = tree.query(coords, k=min(2, len(coords)))
        if dist.ndim == 1:
            return np.zeros(len(coords))
        return dist[:, 1]
    except Exception:
        n = len(coords)
        out = np.empty(n)
        for i in range(n):
            d = np.sqrt(((coords - coords[i]) ** 2).sum(axis=1))
            d[i] = np.inf
            out[i] = d.min() if n > 1 else 0.0
        return out


def auto_buffer_distance(x_coords: np.ndarray, y_coords: np.ndarray,
                         multiplier: float = 2.0) -> float:
    """
    Default buffer width for a buffered train/test split.

    Based on the median nearest-neighbour distance of the sample rather than the
    extent of the study area. The previous ``0.10 * extent`` rule scaled with the
    size of the map instead of the density of the survey, so on clustered data it
    excluded nearly every training point.
    """
    nn = _pairwise_min_distance(x_coords, y_coords)
    nn = nn[np.isfinite(nn) & (nn > 0)]
    if nn.size == 0:
        return 0.0
    return float(np.median(nn) * multiplier)


def spatial_kfold_split(
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Coordinate-based spatial k-fold cross-validation.

    Points are grouped into geographic blocks, and whole blocks are assigned to
    folds, so that training and validation data are spatially separated
    (Roberts et al., 2017; Valavi et al., 2019).

    The block grid is deliberately finer than ``n_splits`` (see BLOCKS_PER_FOLD);
    the earlier ``int(sqrt(n_splits))`` grid produced only 2x2 = 4 blocks for any
    fold count, so a requested 5-fold CV silently returned 4 quadrant folds.

    Parameters
    ----------
    x_coords : np.ndarray  (n,)
    y_coords : np.ndarray  (n,)
    n_splits : int
    random_state : int

    Returns
    -------
    List of (train_indices, test_indices) tuples
    """
    rng = np.random.RandomState(random_state)
    x_coords = np.asarray(x_coords, dtype=float)
    y_coords = np.asarray(y_coords, dtype=float)
    n = len(x_coords)

    if n_splits < 2:
        raise ValueError('n_splits must be at least 2.')
    if n < n_splits:
        raise ValueError(
            f'Not enough points ({n}) for {n_splits}-fold spatial cross-validation.'
        )

    # Aim for BLOCKS_PER_FOLD blocks per fold, but never more blocks than points.
    target_blocks = min(n_splits * BLOCKS_PER_FOLD, max(n // 2, n_splits))
    n_side = max(2, int(np.ceil(np.sqrt(target_blocks))))

    def _bin(values, q):
        binned = pd.qcut(values, q=q, labels=False, duplicates='drop')
        return np.asarray(pd.Series(binned).fillna(0).astype(int))

    x_bins = _bin(x_coords, n_side)
    y_bins = _bin(y_coords, n_side)
    block_ids = x_bins * (int(x_bins.max()) + 1 + int(y_bins.max())) + y_bins

    unique_blocks = np.unique(block_ids)
    rng.shuffle(unique_blocks)

    # Assign whole blocks to folds, filling the smallest fold first so that
    # folds stay balanced even when blocks hold very different point counts.
    fold_assignments = np.full(n, -1, dtype=int)
    fold_sizes = np.zeros(n_splits, dtype=int)
    for block in unique_blocks:
        mask = block_ids == block
        fold = int(np.argmin(fold_sizes))
        fold_assignments[mask] = fold
        fold_sizes[fold] += int(mask.sum())

    splits = []
    for fold in range(n_splits):
        test_idx = np.where(fold_assignments == fold)[0]
        train_idx = np.where(fold_assignments != fold)[0]
        if len(test_idx) > 0 and len(train_idx) > 0:
            splits.append((train_idx, test_idx))

    return splits


def spatial_train_test_split(
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    test_size: float = 0.3,
    random_state: int = 42,
    buffer_distance: Optional[float] = None,
    min_train_fraction: float = MIN_TRAIN_FRACTION,
    return_info: bool = False
):
    """
    Spatial buffered train/test split.

    A buffer is placed around the test points and any training point inside it
    is dropped, so that spatially autocorrelated neighbours cannot leak into the
    training set.

    The buffer is shrunk automatically when it would consume more than
    ``1 - min_train_fraction`` of the available training points; without this
    guard, clustered survey data could be reduced to a single training point.

    Parameters
    ----------
    x_coords, y_coords : np.ndarray
    test_size : float
    random_state : int
    buffer_distance : float, optional
        Buffer width in map units (metres for a projected CRS). ``None`` →
        automatic (see ``auto_buffer_distance``); ``0`` disables buffering.
    min_train_fraction : float
        Minimum share of non-test points that must remain in the training set.
    return_info : bool
        When True, also return a diagnostics dict.

    Returns
    -------
    (train_idx, test_idx) or (train_idx, test_idx, info)
    """
    rng = np.random.RandomState(random_state)
    x_coords = np.asarray(x_coords, dtype=float)
    y_coords = np.asarray(y_coords, dtype=float)
    n = len(x_coords)

    n_test = int(round(n * test_size))
    n_test = max(1, min(n_test, n - 1))

    test_positions = rng.choice(n, size=n_test, replace=False)
    test_mask = np.zeros(n, dtype=bool)
    test_mask[test_positions] = True

    requested_buffer = (auto_buffer_distance(x_coords, y_coords)
                        if buffer_distance is None else float(buffer_distance))
    requested_buffer = max(0.0, requested_buffer)

    all_coords = np.column_stack([x_coords, y_coords])
    test_coords = all_coords[test_mask]
    n_candidates = int((~test_mask).sum())
    min_train = max(1, int(np.ceil(min_train_fraction * n_candidates)))

    def _train_for(buffer):
        if buffer <= 0:
            return np.where(~test_mask)[0]
        excluded = np.zeros(n, dtype=bool)
        for tc in test_coords:
            distances = np.sqrt(((all_coords - tc) ** 2).sum(axis=1))
            excluded |= (distances < buffer)
        return np.where(~test_mask & ~excluded)[0]

    buffer = requested_buffer
    train_idx = _train_for(buffer)
    shrunk = False
    # Halve the buffer until enough training points survive (max 20 rounds).
    for _ in range(20):
        if len(train_idx) >= min_train or buffer <= 0:
            break
        shrunk = True
        buffer = buffer / 2.0
        if buffer < 1e-9:
            buffer = 0.0
        train_idx = _train_for(buffer)

    test_idx_final = np.where(test_mask)[0]

    if not return_info:
        return train_idx, test_idx_final

    info = {
        'requested_buffer': requested_buffer,
        'applied_buffer': buffer,
        'buffer_reduced': shrunk,
        'n_train': int(len(train_idx)),
        'n_test': int(len(test_idx_final)),
        'n_excluded_by_buffer': int(n_candidates - len(train_idx)),
    }
    return train_idx, test_idx_final, info


def spatial_cross_validate(
    model,
    X: np.ndarray,
    y: np.ndarray,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    scaler,
    n_splits: int = 5,
    random_state: int = 42
) -> dict:
    """
    Model performance metrics via spatial cross-validation.

    Parameters
    ----------
    model : sklearn estimator (fit/predict interface)
    X : np.ndarray  (n, features)
    y : np.ndarray  (n,)
    x_coords, y_coords : np.ndarray
    scaler : sklearn scaler
    n_splits : int
    random_state : int

    Returns
    -------
    dict : r2, rmse, mae per fold + mean/std, plus the out-of-fold predictions.

    ``oof_pred`` holds, for every observation, the prediction made by the fold in
    which that observation was held out. Residuals computed from it are the
    honest basis for a spatial autocorrelation test, because no observation was
    ever predicted by a model that had seen it.
    """
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

    splits = spatial_kfold_split(x_coords, y_coords, n_splits, random_state)

    r2_scores, rmse_scores, mae_scores = [], [], []
    oof_pred = np.full(len(y), np.nan, dtype=float)

    for train_idx, test_idx in splits:
        X_train = X[train_idx]
        X_test = X[test_idx]
        y_train = y[train_idx]
        y_test = y[test_idx]

        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc = scaler.transform(X_test)

        model.fit(X_train_sc, y_train)
        y_pred = model.predict(X_test_sc)
        oof_pred[test_idx] = y_pred

        r2_scores.append(r2_score(y_test, y_pred))
        rmse_scores.append(np.sqrt(mean_squared_error(y_test, y_pred)))
        mae_scores.append(mean_absolute_error(y_test, y_pred))

    if not r2_scores:
        raise ValueError('Spatial cross-validation produced no usable folds.')

    return {
        'r2_scores': r2_scores,
        'rmse_scores': rmse_scores,
        'mae_scores': mae_scores,
        'r2_mean': float(np.mean(r2_scores)),
        'r2_std': float(np.std(r2_scores)),
        'rmse_mean': float(np.mean(rmse_scores)),
        'rmse_std': float(np.std(rmse_scores)),
        'mae_mean': float(np.mean(mae_scores)),
        'mae_std': float(np.std(mae_scores)),
        'n_splits': len(splits),
        'n_splits_requested': n_splits,
        'oof_pred': oof_pred,
        'splits': splits,
    }


def report_missing_data(df: pd.DataFrame, feature_columns: list) -> dict:
    """
    Produces a missing data report instead of listwise deletion.

    Parameters
    ----------
    df : pd.DataFrame
    feature_columns : list

    Returns
    -------
    dict : missing data statistics, recommended imputation strategy
    """
    report = {}
    total = len(df)

    for col in feature_columns:
        if col not in df.columns:
            continue
        n_missing = df[col].isna().sum()
        pct = n_missing / total * 100 if total else 0.0
        report[col] = {
            'n_missing': int(n_missing),
            'pct_missing': round(float(pct), 2),
            'strategy': _suggest_imputation(pct)
        }

    return report


def _suggest_imputation(pct_missing: float) -> str:
    """Suggest imputation strategy based on missing data percentage."""
    if pct_missing == 0:
        return 'none'
    elif pct_missing < 5:
        return 'median_imputation'
    elif pct_missing < 20:
        return 'knn_imputation'
    else:
        return 'exclude_variable'


def impute_missing(df: pd.DataFrame, feature_columns: list,
                   strategy: str = 'median') -> pd.DataFrame:
    """
    Apply simple imputation instead of listwise deletion.

    Parameters
    ----------
    df : pd.DataFrame
    feature_columns : list
    strategy : 'median' | 'mean' | 'drop'

    Returns
    -------
    pd.DataFrame
    """
    df = df.copy()

    for col in feature_columns:
        if col not in df.columns:
            continue
        if df[col].isna().sum() == 0:
            continue

        if strategy == 'median':
            fill = df[col].median()
            df[col] = df[col].fillna(0.0 if pd.isna(fill) else fill)
        elif strategy == 'mean':
            fill = df[col].mean()
            df[col] = df[col].fillna(0.0 if pd.isna(fill) else fill)
        elif strategy == 'drop':
            df = df.dropna(subset=[col])

    return df
