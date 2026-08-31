"""
Unit Tests — Model and Spatial Diagnostics
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import numpy as np
import pytest

from ecomap.utils.diagnostics import (
    morans_i,
    variogram_range,
    permutation_importance_scores,
    build_aoa_model,
    dissimilarity_index,
    inside_aoa,
    supports_tree_uncertainty,
    tree_prediction_std,
    evaluate_against_observations,
)


@pytest.fixture
def coords():
    rng = np.random.RandomState(7)
    return rng.uniform(0, 10000, 150), rng.uniform(0, 10000, 150)


# ------------------------------------------------------------------ #
# Moran's I
# ------------------------------------------------------------------ #

class TestMoransI:

    def test_white_noise_is_not_autocorrelated(self, coords):
        x, y = coords
        z = np.random.RandomState(1).normal(size=len(x))
        r = morans_i(z, x, y)
        assert r['ok']
        assert r['p_value'] > 0.05
        assert 'No significant spatial autocorrelation' in r['interpretation']

    def test_smooth_field_is_autocorrelated(self, coords):
        x, y = coords
        z = np.sin(x / 2500.0) + np.cos(y / 2500.0)
        r = morans_i(z, x, y)
        assert r['ok']
        assert r['i'] > r['expected_i']
        assert r['p_value'] < 0.01

    def test_expected_value_matches_theory(self, coords):
        x, y = coords
        r = morans_i(np.random.RandomState(2).normal(size=len(x)), x, y)
        assert r['expected_i'] == pytest.approx(-1.0 / (len(x) - 1))

    def test_too_few_points_is_reported_not_raised(self):
        r = morans_i([1.0, 2.0, 3.0], [0, 1, 2], [0, 1, 2])
        assert r['ok'] is False and 'reason' in r

    def test_constant_values_are_reported(self, coords):
        x, y = coords
        r = morans_i(np.ones(len(x)), x, y)
        assert r['ok'] is False


# ------------------------------------------------------------------ #
# Variogram
# ------------------------------------------------------------------ #

class TestVariogram:

    @staticmethod
    def _field(true_range, seed=0, n=300, extent=20000.0):
        rng = np.random.RandomState(seed)
        x = rng.uniform(0, extent, n)
        y = rng.uniform(0, extent, n)
        p = np.column_stack([x, y])
        d = np.sqrt(((p[:, None, :] - p[None, :, :]) ** 2).sum(-1))
        cov = np.exp(-3.0 * d / true_range) + 1e-8 * np.eye(n)
        z = np.linalg.cholesky(cov) @ rng.normal(size=n)
        return z, x, y

    def test_range_tracks_the_true_correlation_scale(self):
        short = np.median([variogram_range(*self._field(800.0, s))['range']
                           for s in range(4)])
        long = np.median([variogram_range(*self._field(5000.0, s))['range']
                          for s in range(4)])
        assert short < long
        assert 300.0 < short < 2500.0

    def test_reports_when_sample_is_too_small(self):
        rng = np.random.RandomState(0)
        r = variogram_range(rng.normal(size=8), rng.normal(size=8), rng.normal(size=8))
        assert r['ok'] is False

    def test_returns_lags_and_gamma(self):
        z, x, y = self._field(2000.0, 3)
        r = variogram_range(z, x, y)
        assert r['ok']
        assert len(r['lags']) == len(r['gamma']) >= 4
        assert r['range'] > 0


# ------------------------------------------------------------------ #
# Permutation importance
# ------------------------------------------------------------------ #

class TestPermutationImportance:

    def test_only_the_informative_predictor_scores(self):
        from sklearn.ensemble import RandomForestRegressor
        rng = np.random.RandomState(0)
        X = rng.normal(size=(200, 4))
        y = 3.0 * X[:, 0] + rng.normal(0, 0.3, 200)
        model = RandomForestRegressor(n_estimators=60, random_state=0).fit(X, y)

        res = permutation_importance_scores(
            model, X, y, ['signal', 'n1', 'n2', 'n3'], n_repeats=8)
        scores = res['scores']
        assert scores['signal']['mean'] > 0.5
        for noise in ('n1', 'n2', 'n3'):
            assert scores[noise]['mean'] < 0.05


# ------------------------------------------------------------------ #
# Area of Applicability
# ------------------------------------------------------------------ #

class TestAreaOfApplicability:

    @pytest.fixture
    def trained(self):
        rng = np.random.RandomState(5)
        return build_aoa_model(rng.normal(size=(150, 4)))

    def test_similar_data_is_inside(self, trained):
        rng = np.random.RandomState(6)
        assert inside_aoa(trained, rng.normal(size=(300, 4))).mean() > 0.8

    def test_shifted_data_is_outside(self, trained):
        rng = np.random.RandomState(7)
        assert inside_aoa(trained, rng.normal(size=(300, 4)) + 10.0).mean() < 0.05

    def test_dissimilarity_grows_with_distance(self, trained):
        near = dissimilarity_index(trained, np.zeros((1, 4)))
        far = dissimilarity_index(trained, np.full((1, 4), 8.0))
        assert far[0] > near[0]

    def test_importance_weights_are_honoured(self):
        rng = np.random.RandomState(8)
        X = rng.normal(size=(120, 3))
        weighted = build_aoa_model(X, importances=[1.0, 0.0, 0.0])
        # A shift along an unimportant axis should matter far less than one along
        # the important axis.
        shift_important = np.column_stack([np.full(50, 6.0), np.zeros(50), np.zeros(50)])
        shift_ignored = np.column_stack([np.zeros(50), np.full(50, 6.0), np.zeros(50)])
        assert (dissimilarity_index(weighted, shift_important).mean()
                > dissimilarity_index(weighted, shift_ignored).mean())

    def test_model_is_picklable(self, trained):
        import pickle
        restored = pickle.loads(pickle.dumps(trained))
        assert restored['threshold'] == trained['threshold']
        assert inside_aoa(restored, np.zeros((3, 4))).all()


# ------------------------------------------------------------------ #
# Uncertainty and external validation
# ------------------------------------------------------------------ #

class TestUncertainty:

    def test_forest_spread_is_positive(self):
        from sklearn.ensemble import RandomForestRegressor
        rng = np.random.RandomState(0)
        X = rng.normal(size=(120, 3))
        y = X[:, 0] + rng.normal(0, 0.5, 120)
        model = RandomForestRegressor(n_estimators=40, random_state=0).fit(X, y)
        assert supports_tree_uncertainty(model)
        std = tree_prediction_std(model, X)
        assert std.shape == (120,)
        assert (std >= 0).all() and std.max() > 0

    def test_non_forest_returns_none(self):
        from sklearn.linear_model import LinearRegression
        rng = np.random.RandomState(0)
        X = rng.normal(size=(50, 2))
        model = LinearRegression().fit(X, X[:, 0])
        assert supports_tree_uncertainty(model) is False
        assert tree_prediction_std(model, X) is None


class TestExternalValidation:

    def test_perfect_agreement(self):
        obs = np.arange(20, dtype=float)
        r = evaluate_against_observations(obs, obs)
        assert r['ok'] and r['r2'] == pytest.approx(1.0)
        assert r['spearman_rho'] == pytest.approx(1.0)

    def test_rank_agreement_survives_a_scale_change(self):
        obs = np.arange(1, 21, dtype=float)
        r = evaluate_against_observations(obs, obs * 7.0 + 100.0)
        assert r['spearman_rho'] == pytest.approx(1.0)
        assert r['r2'] < 0.5          # different scale, so R2 is poor by design

    def test_too_few_points_is_reported(self):
        r = evaluate_against_observations([1.0, 2.0], [1.0, 2.0])
        assert r['ok'] is False

    def test_nan_pairs_are_dropped(self):
        # two pairs are unusable; the five that remain are exactly the minimum
        obs = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0])
        pred = np.array([1.0, 2.0, 3.0, np.nan, 5.0, 6.0, 7.0])
        r = evaluate_against_observations(obs, pred)
        assert r['ok'] and r['n'] == 5


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
