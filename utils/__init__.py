"""EcoMap - Utility Modules"""
from .spatial_validation import (
    spatial_kfold_split, spatial_train_test_split,
    spatial_cross_validate, report_missing_data, impute_missing,
    auto_buffer_distance
)
from .es_framework import (
    get_activity_mapping, get_cices_label,
    compute_weighted_target, generate_es_summary, describe_activity_matching,
    CICESSection, CICESDivision, ACTIVITY_ES_TABLE
)

# raster_utils needs GDAL, which is only present inside QGIS. Importing the
# package outside QGIS (unit tests, linters) must not fail because of it.
try:
    from .raster_utils import (
        extract_raster_values, save_raster, get_raster_info,
        resolve_raster_source, load_raster_stack,
        check_grid_compatible, check_points_within_raster, RASTER_PARAMS
    )
except ImportError:  # pragma: no cover - GDAL unavailable
    pass
