"""
Unit Tests — Spatial Validation Module
Addresses the "lack of tests" finding in the evaluation report.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import numpy as np
import pandas as pd
import pytest

from ecomap.utils.spatial_validation import (
    spatial_kfold_split,
    spatial_train_test_split,
    report_missing_data,
    impute_missing,
    _suggest_imputation,
)


# ------------------------------------------------------------------ #
# Fixtures
# ------------------------------------------------------------------ #

@pytest.fixture
def sample_coords():
    """Synthetic coordinate set with 100 points."""
    np.random.seed(42)
    x = np.random.uniform(500000, 510000, 100)
    y = np.random.uniform(4200000, 4210000, 100)
    return x, y


@pytest.fixture
def sample_df():
    """Sample DataFrame with missing values."""
    return pd.DataFrame({
        'temperature': [10.0, np.nan, 15.0, 12.0, np.nan],
        'elevation':   [300,  400,    np.nan, 500, 350],
        'slope':       [5.0,  8.0,    3.0,   np.nan, 6.0],
    })


# ------------------------------------------------------------------ #
# spatial_kfold_split testleri
# ------------------------------------------------------------------ #

class TestSpatialKfoldSplit:

    def test_returns_correct_number_of_splits(self, sample_coords):
        x, y = sample_coords
        splits = spatial_kfold_split(x, y, n_splits=5)
        assert len(splits) <= 5  # some blocks may be empty
        assert len(splits) >= 1

    def test_no_overlap_between_train_test(self, sample_coords):
        x, y = sample_coords
        splits = spatial_kfold_split(x, y, n_splits=5)
        for train_idx, test_idx in splits:
            overlap = set(train_idx) & set(test_idx)
            assert len(overlap) == 0, "Train and test sets must not overlap"

    def test_all_indices_covered(self, sample_coords):
        x, y = sample_coords
        n = len(x)
        splits = spatial_kfold_split(x, y, n_splits=5)
        all_test = set()
        for _, test_idx in splits:
            all_test.update(test_idx.tolist())
        # All points should appear in the test set at least once
        assert len(all_test) == n

    def test_reproducible_with_same_seed(self, sample_coords):
        x, y = sample_coords
        s1 = spatial_kfold_split(x, y, n_splits=5, random_state=7)
        s2 = spatial_kfold_split(x, y, n_splits=5, random_state=7)
        for (t1, e1), (t2, e2) in zip(s1, s2):
            np.testing.assert_array_equal(t1, t2)
            np.testing.assert_array_equal(e1, e2)


# ------------------------------------------------------------------ #
# spatial_train_test_split testleri
# ------------------------------------------------------------------ #

class TestSpatialTrainTestSplit:

    def test_no_overlap(self, sample_coords):
        x, y = sample_coords
        train, test = spatial_train_test_split(x, y, test_size=0.3)
        overlap = set(train) & set(test)
        assert len(overlap) == 0

    def test_test_size_approximately_correct(self, sample_coords):
        x, y = sample_coords
        n = len(x)
        _, test = spatial_train_test_split(x, y, test_size=0.3, buffer_distance=0)
        ratio = len(test) / n
        # buffer_distance=0 → standard ratio applies
        assert 0.20 <= ratio <= 0.40

    def test_buffer_reduces_train_set(self, sample_coords):
        x, y = sample_coords
        train_no_buf, _ = spatial_train_test_split(x, y, test_size=0.3, buffer_distance=0)
        train_with_buf, _ = spatial_train_test_split(x, y, test_size=0.3, buffer_distance=500)
        # Buffer should reduce training set size
        assert len(train_with_buf) <= len(train_no_buf)


# ------------------------------------------------------------------ #
# Missing data testleri
# ------------------------------------------------------------------ #

class TestMissingData:

    def test_report_counts_correctly(self, sample_df):
        report = report_missing_data(sample_df, ['temperature', 'elevation', 'slope'])
        assert report['temperature']['n_missing'] == 2
        assert report['elevation']['n_missing'] == 1
        assert report['slope']['n_missing'] == 1

    def test_report_percentages(self, sample_df):
        report = report_missing_data(sample_df, ['temperature'])
        assert report['temperature']['pct_missing'] == 40.0

    def test_impute_median_fills_nans(self, sample_df):
        result = impute_missing(sample_df, ['temperature', 'elevation', 'slope'], strategy='median')
        assert result.isna().sum().sum() == 0

    def test_impute_does_not_modify_original(self, sample_df):
        original_nan_count = sample_df.isna().sum().sum()
        impute_missing(sample_df, ['temperature'], strategy='median')
        assert sample_df.isna().sum().sum() == original_nan_count  # original must be unchanged

    def test_suggest_strategy_thresholds(self, sample_df):
        # temperature is 40% missing -> above the 20% knn threshold
        report = report_missing_data(sample_df, ['temperature'])
        assert report['temperature']['strategy'] == 'exclude_variable'

    def test_suggest_imputation_bands(self):
        assert _suggest_imputation(0) == 'none'
        assert _suggest_imputation(4.9) == 'median_imputation'
        assert _suggest_imputation(5) == 'knn_imputation'
        assert _suggest_imputation(19.9) == 'knn_imputation'
        assert _suggest_imputation(20) == 'exclude_variable'


# ------------------------------------------------------------------ #
# Entegrasyon: KFold ile basit sklearn model
# ------------------------------------------------------------------ #

class TestSpatialCrossValidateIntegration:

    def test_spatial_cv_returns_expected_keys(self, sample_coords):
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.preprocessing import StandardScaler
        from ecomap.utils.spatial_validation import spatial_cross_validate

        np.random.seed(0)
        x, y = sample_coords
        n = len(x)
        X = np.column_stack([x, y, np.random.randn(n)])
        target = np.random.randn(n)

        result = spatial_cross_validate(
            RandomForestRegressor(n_estimators=10, random_state=0),
            X, target, x, y, StandardScaler(), n_splits=3, random_state=0
        )

        assert 'r2_mean'  in result
        assert 'r2_std'   in result
        assert 'rmse_mean' in result
        assert 'n_splits' in result


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
