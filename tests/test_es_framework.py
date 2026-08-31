"""
Unit Tests — Ecosystem Service Framework (CICES v5.1)
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import numpy as np
import pandas as pd
import pytest

from ecomap.utils.es_framework import (
    get_activity_mapping, get_cices_label,
    compute_weighted_target, generate_es_summary,
    CICESSection, ACTIVITY_ES_TABLE,
)


class TestActivityMapping:

    def test_known_activity_returns_mapping(self):
        m = get_activity_mapping('hiking')
        assert m is not None
        assert m.cices_section == CICESSection.CULTURAL

    def test_case_insensitive(self):
        assert get_activity_mapping('HIKING') is not None
        assert get_activity_mapping('Hiking') is not None

    def test_unknown_activity_returns_none(self):
        assert get_activity_mapping('paragliding_xyz') is None

    def test_all_activities_have_references(self):
        for code, mapping in ACTIVITY_ES_TABLE.items():
            assert len(mapping.references) > 0, f'{code} has no references'

    def test_intensity_weights_in_range(self):
        for code, mapping in ACTIVITY_ES_TABLE.items():
            assert 1.0 <= mapping.intensity_weight <= 5.0, \
                f'{code} intensity weight out of range: {mapping.intensity_weight}'

    def test_fishing_is_consumptive(self):
        m = get_activity_mapping('fishing')
        assert m.is_consumptive is True

    def test_hiking_is_not_consumptive(self):
        m = get_activity_mapping('hiking')
        assert m.is_consumptive is False


class TestCICESLabel:

    def test_label_contains_section(self):
        label = get_cices_label('hiking')
        assert 'Cultural' in label

    def test_unknown_activity_label(self):
        label = get_cices_label('unknown_xyz')
        assert 'Unknown' in label or 'Not Classified' in label


class TestComputeWeightedTarget:

    @pytest.fixture
    def sample_df(self):
        np.random.seed(1)
        n = 50
        return pd.DataFrame({
            'X': np.random.uniform(500000, 502000, n),
            'Y': np.random.uniform(4200000, 4202000, n),
            'activity': np.random.choice(['hiking', 'camping', 'picnic'], n),
        })

    def test_actual_use_returns_correct_length(self, sample_df):
        y = compute_weighted_target(sample_df, 'activity', 'X', 'Y',
                                    radius_m=500, target_concept='actual_use')
        assert len(y) == len(sample_df)

    def test_weighted_use_geq_actual_use(self, sample_df):
        y_actual   = compute_weighted_target(sample_df, 'activity', 'X', 'Y',
                                              radius_m=500, target_concept='actual_use')
        y_weighted = compute_weighted_target(sample_df, 'activity', 'X', 'Y',
                                              radius_m=500, target_concept='weighted_use')
        # Weights ≥ 1, so weighted ≥ actual
        assert (y_weighted >= y_actual).all()

    def test_all_values_nonnegative(self, sample_df):
        y = compute_weighted_target(sample_df, 'activity', 'X', 'Y',
                                    radius_m=500, target_concept='weighted_use')
        assert (y >= 0).all()


class TestGenerateESSummary:

    def test_summary_has_required_keys(self):
        df = pd.DataFrame({'activity': ['hiking', 'camping', 'fishing', 'hiking']})
        summary = generate_es_summary(df, 'activity')
        assert 'cices_sections' in summary
        assert 'avg_intensity_weight' in summary
        assert 'consumptive_activities' in summary
        assert 'note' in summary

    def test_consumptive_count(self):
        df = pd.DataFrame({'activity': ['hiking', 'fishing', 'camping']})
        summary = generate_es_summary(df, 'activity')
        assert summary['consumptive_activities'] == 1   # only fishing

    def test_note_mentions_villamagna(self):
        df = pd.DataFrame({'activity': ['hiking']})
        summary = generate_es_summary(df, 'activity')
        assert 'Villamagna' in summary['note']


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
