"""
Ecosystem Service Use Intensity Analysis Algorithm
===================================================
Predicts recreational ecosystem service use intensity with Random Forest / XGBoost.

Design decisions, and the review comment each of them answers:

  * The response variable may be a measured field from the survey table, not only
    a self-derived neighbourhood density - a density target is a kernel smoother
    of the sample itself and confounds the sampling design with the phenomenon.
  * Arbitrary additional covariates can be supplied, so accessibility variables
    (distance to roads, trailheads, parking, settlements) are not excluded by a
    fixed variable list.
  * The train/test buffer is sized from the empirical variogram range of the
    target, i.e. from the autocorrelation of the phenomenon rather than from the
    spacing of the survey.
  * Model selection uses the spatial cross-validation score, not the optimistic
    hold-out score.
  * Permutation importance is reported alongside (biased) impurity importance.
  * Moran's I of the out-of-fold residuals shows whether spatial structure remains.
  * An uncertainty surface and an Area of Applicability mask can be written, so
    the prediction is not presented as uniformly trustworthy.
  * Predictions can be checked against an independent observation set.

References
----------
Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32.
Chen, T., & Guestrin, C. (2016). XGBoost. KDD '16. doi:10.1145/2939672.2939785
Meyer, H., & Pebesma, E. (2021). Predicting into unknown space? Methods in
    Ecology and Evolution, 12(9), 1620-1633.
Roberts et al. (2017). Cross-validation strategies. Ecography, 40(8), 913-929.
Strobl et al. (2007). Bias in random forest variable importance measures.
    BMC Bioinformatics, 8, 25.
Valavi et al. (2019). blockCV. Methods in Ecology and Evolution, 10(2), 225-232.
Villamagna et al. (2013). Capacity, pressure, demand, and flow.
    Ecological Complexity, 15, 114-121.
"""

import os
import re
import sys
import pickle
from typing import Dict, List, Optional, Tuple

if sys.stderr is None:
    import io
    sys.stderr = io.StringIO()

import numpy as np
import pandas as pd

from qgis.core import (
    QgsProcessing,
    QgsProcessingAlgorithm,
    QgsProcessingParameterDefinition,
    QgsProcessingParameterFile,
    QgsProcessingParameterRasterLayer,
    QgsProcessingParameterMultipleLayers,
    QgsProcessingParameterRasterDestination,
    QgsProcessingParameterEnum,
    QgsProcessingParameterNumber,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterString,
    QgsProcessingParameterFileDestination,
    QgsProcessingException,
    QgsProcessingMultiStepFeedback,
)

try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

from ..utils.raster_utils import (
    extract_raster_values, save_raster, get_raster_info, resolve_raster_source,
    check_grid_compatible, check_points_within_raster, load_raster_stack,
    RASTER_PARAMS,
)
from ..utils.spatial_validation import (
    spatial_train_test_split, spatial_cross_validate, spatial_kfold_split,
    auto_buffer_distance, report_missing_data, impute_missing
)
from ..utils.es_framework import (
    compute_weighted_target, generate_es_summary, describe_activity_matching,
    load_weights_table
)
from ..utils import diagnostics as diag

# Minimum number of training samples the model needs to be meaningful at all.
MIN_TRAIN_SAMPLES = 10
# Below this the map should be treated as exploratory, not as a management product.
ADVISED_MIN_SAMPLES = 100
ADVISED_MIN_TRAIN = 50


def _advanced(param):
    """Mark a parameter as advanced so the dialog stays readable."""
    try:
        param.setFlags(param.flags() | QgsProcessingParameterDefinition.Flag.FlagAdvanced)
    except AttributeError:          # pragma: no cover - older QGIS enum layout
        try:
            param.setFlags(param.flags() | QgsProcessingParameterDefinition.FlagAdvanced)
        except Exception:
            pass
    return param


def _safe_name(name: str) -> str:
    """Turn a layer name into an identifier usable as a feature column."""
    cleaned = re.sub(r'[^0-9a-zA-Z]+', '_', str(name)).strip('_').lower()
    return cleaned or 'layer'


class EcosystemPotentialAlgorithm(QgsProcessingAlgorithm):
    """
    Ecosystem Service Use Intensity Prediction Algorithm.

    NOTE: This algorithm models recreational use intensity (Actual Use / Flow).
    The output map is a spatial prediction of observed use patterns,
    not biophysical potential (Villamagna et al., 2013).
    """

    # ---- inputs ----
    INPUT_CSV               = 'INPUT_CSV'
    X_FIELD                 = 'X_FIELD'
    Y_FIELD                 = 'Y_FIELD'
    ACTIVITY_FIELD          = 'ACTIVITY_FIELD'
    TARGET_FIELD            = 'TARGET_FIELD'

    TEMPERATURE_RASTER      = 'TEMPERATURE_RASTER'
    PRECIPITATION_RASTER    = 'PRECIPITATION_RASTER'
    WIND_RASTER             = 'WIND_RASTER'
    ELEVATION_RASTER        = 'ELEVATION_RASTER'
    SLOPE_RASTER            = 'SLOPE_RASTER'
    ASPECT_RASTER           = 'ASPECT_RASTER'
    LAND_RASTER             = 'LAND_RASTER'
    WATER_DISTANCE_RASTER   = 'WATER_DISTANCE_RASTER'
    GHM_RASTER              = 'GHM_RASTER'
    NDVI_RASTER             = 'NDVI_RASTER'
    EXTRA_RASTERS           = 'EXTRA_RASTERS'

    TEMPERATURE_CATEGORICAL     = 'TEMPERATURE_CATEGORICAL'
    PRECIPITATION_CATEGORICAL   = 'PRECIPITATION_CATEGORICAL'
    WIND_CATEGORICAL            = 'WIND_CATEGORICAL'
    ELEVATION_CATEGORICAL       = 'ELEVATION_CATEGORICAL'
    SLOPE_CATEGORICAL           = 'SLOPE_CATEGORICAL'
    ASPECT_CATEGORICAL          = 'ASPECT_CATEGORICAL'
    LAND_CATEGORICAL            = 'LAND_CATEGORICAL'
    WATER_DISTANCE_CATEGORICAL  = 'WATER_DISTANCE_CATEGORICAL'
    GHM_CATEGORICAL             = 'GHM_CATEGORICAL'
    NDVI_CATEGORICAL            = 'NDVI_CATEGORICAL'

    ML_METHOD           = 'ML_METHOD'
    TEST_SIZE           = 'TEST_SIZE'
    RANDOM_STATE        = 'RANDOM_STATE'
    N_ESTIMATORS        = 'N_ESTIMATORS'
    MAX_DEPTH           = 'MAX_DEPTH'
    USE_SPATIAL_CV      = 'USE_SPATIAL_CV'
    CV_FOLDS            = 'CV_FOLDS'
    BUFFER_MODE         = 'BUFFER_MODE'
    CV_BUFFER           = 'CV_BUFFER'
    TARGET_CONCEPT      = 'TARGET_CONCEPT'
    TARGET_RADIUS       = 'TARGET_RADIUS'
    WEIGHTS_CSV         = 'WEIGHTS_CSV'
    PERM_IMPORTANCE     = 'PERM_IMPORTANCE'
    PERM_REPEATS        = 'PERM_REPEATS'

    VALIDATION_CSV      = 'VALIDATION_CSV'
    VAL_X_FIELD         = 'VAL_X_FIELD'
    VAL_Y_FIELD         = 'VAL_Y_FIELD'
    VAL_VALUE_FIELD     = 'VAL_VALUE_FIELD'

    OUTPUT_RASTER       = 'OUTPUT_RASTER'
    OUTPUT_UNCERTAINTY  = 'OUTPUT_UNCERTAINTY'
    OUTPUT_AOA          = 'OUTPUT_AOA'
    OUTPUT_REPORT       = 'OUTPUT_REPORT'
    SAVE_MODEL          = 'SAVE_MODEL'
    MODEL_FILE          = 'MODEL_FILE'

    _RASTER_PAIRS = [
        ('temperature',   'TEMPERATURE_RASTER',    'TEMPERATURE_CATEGORICAL'),
        ('precipitation', 'PRECIPITATION_RASTER',  'PRECIPITATION_CATEGORICAL'),
        ('wind',          'WIND_RASTER',           'WIND_CATEGORICAL'),
        ('elevation',     'ELEVATION_RASTER',      'ELEVATION_CATEGORICAL'),
        ('slope',         'SLOPE_RASTER',          'SLOPE_CATEGORICAL'),
        ('aspect',        'ASPECT_RASTER',         'ASPECT_CATEGORICAL'),
        ('land',          'LAND_RASTER',           'LAND_CATEGORICAL'),
        ('water_distance','WATER_DISTANCE_RASTER', 'WATER_DISTANCE_CATEGORICAL'),
        ('ghm',           'GHM_RASTER',            'GHM_CATEGORICAL'),
        ('ndvi',          'NDVI_RASTER',           'NDVI_CATEGORICAL'),
    ]

    BUFFER_MODES = [
        'Automatic - variogram range of the target (recommended)',
        'Automatic - 2 x median nearest-neighbour distance',
        'Manual (use the buffer distance below)',
        'None - no buffer',
    ]

    # ---------------------------------------------------------------- setup --

    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterFile(
            self.INPUT_CSV, 'Survey Data CSV File (X, Y coordinates and activity type)',
            behavior=QgsProcessingParameterFile.Behavior.File, fileFilter='CSV files (*.csv)'
        ))
        self.addParameter(QgsProcessingParameterString(self.X_FIELD, 'X Coordinate Field Name', defaultValue='X'))
        self.addParameter(QgsProcessingParameterString(self.Y_FIELD, 'Y Coordinate Field Name', defaultValue='Y'))
        self.addParameter(QgsProcessingParameterString(self.ACTIVITY_FIELD, 'Activity Type Field Name', defaultValue='activity'))

        raster_labels = {
            'temperature':    'Temperature Raster Layer',
            'precipitation':  'Precipitation Raster Layer',
            'wind':           'Wind Raster Layer',
            'elevation':      'Elevation Raster Layer',
            'slope':          'Slope Raster Layer',
            'aspect':         'Aspect Raster Layer',
            'land':           'Land Cover / Land Use Raster Layer',
            'water_distance': 'Water Proximity Raster Layer',
            'ghm':            'Global Human Modification Index Raster (gHM, 0-1)',
            'ndvi':           'NDVI Raster Layer (vegetation index)',
        }
        categorical_defaults = {'land': True}

        for name, raster_param, cat_param in self._RASTER_PAIRS:
            self.addParameter(QgsProcessingParameterRasterLayer(
                raster_param, raster_labels[name], optional=True
            ))
            self.addParameter(QgsProcessingParameterBoolean(
                cat_param, '  > Categorical Variable',
                defaultValue=categorical_defaults.get(name, False)
            ))

        # Arbitrary further covariates - accessibility above all
        self.addParameter(QgsProcessingParameterMultipleLayers(
            self.EXTRA_RASTERS,
            'Additional Covariate Rasters (e.g. distance to roads, trailheads, '
            'parking, settlements)',
            layerType=QgsProcessing.TypeRaster, optional=True
        ))

        # ---- target definition ----
        self.addParameter(QgsProcessingParameterEnum(
            self.TARGET_CONCEPT, 'Target Variable Concept',
            options=['Actual Use (point count in radius)',
                     'Weighted Use (CICES intensity weights in radius)'],
            defaultValue=1
        ))
        self.addParameter(QgsProcessingParameterNumber(
            self.TARGET_RADIUS,
            'Target Neighbourhood Radius (map units, e.g. metres)',
            type=QgsProcessingParameterNumber.Double,
            defaultValue=1000.0, minValue=1.0
        ))
        self.addParameter(QgsProcessingParameterString(
            self.TARGET_FIELD,
            'Measured Response Field (optional - overrides the radius-based target)',
            defaultValue='', optional=True
        ))
        self.addParameter(_advanced(QgsProcessingParameterFile(
            self.WEIGHTS_CSV, 'Activity Weight Table (CSV: activity,weight)',
            behavior=QgsProcessingParameterFile.Behavior.File,
            fileFilter='CSV files (*.csv)', optional=True
        )))

        # ---- validation design ----
        self.addParameter(QgsProcessingParameterBoolean(
            self.USE_SPATIAL_CV,
            'Use Spatial Cross-Validation (recommended - prevents optimistic bias)',
            defaultValue=True
        ))
        self.addParameter(QgsProcessingParameterEnum(
            self.BUFFER_MODE, 'Train/Test Buffer Rule',
            options=self.BUFFER_MODES, defaultValue=0
        ))
        self.addParameter(_advanced(QgsProcessingParameterNumber(
            self.CV_BUFFER, 'Manual Buffer Distance (map units)',
            type=QgsProcessingParameterNumber.Double, defaultValue=0.0, minValue=0.0
        )))
        self.addParameter(_advanced(QgsProcessingParameterNumber(
            self.CV_FOLDS, 'Spatial CV Folds',
            type=QgsProcessingParameterNumber.Integer,
            defaultValue=5, minValue=2, maxValue=20
        )))
        self.addParameter(QgsProcessingParameterNumber(
            self.TEST_SIZE, 'Test Data Ratio (0.1-0.5)',
            type=QgsProcessingParameterNumber.Double,
            defaultValue=0.3, minValue=0.1, maxValue=0.5
        ))

        # ---- model ----
        self.addParameter(QgsProcessingParameterEnum(
            self.ML_METHOD, 'Machine Learning Method',
            options=['Random Forest', 'XGBoost', 'Both (Comparative)'], defaultValue=0
        ))
        self.addParameter(QgsProcessingParameterNumber(
            self.N_ESTIMATORS, 'Number of Trees (n_estimators)',
            type=QgsProcessingParameterNumber.Integer,
            defaultValue=100, minValue=10, maxValue=1000
        ))
        self.addParameter(QgsProcessingParameterNumber(
            self.MAX_DEPTH, 'Maximum Depth (0 = unlimited)',
            type=QgsProcessingParameterNumber.Integer,
            defaultValue=10, minValue=0, maxValue=100
        ))
        self.addParameter(_advanced(QgsProcessingParameterNumber(
            self.RANDOM_STATE, 'Random State (reproducibility)',
            type=QgsProcessingParameterNumber.Integer, defaultValue=42
        )))
        self.addParameter(QgsProcessingParameterBoolean(
            self.PERM_IMPORTANCE,
            'Compute Permutation Importance (unbiased variable importance)',
            defaultValue=True
        ))
        self.addParameter(_advanced(QgsProcessingParameterNumber(
            self.PERM_REPEATS, 'Permutation Repeats',
            type=QgsProcessingParameterNumber.Integer,
            defaultValue=20, minValue=5, maxValue=200
        )))

        # ---- independent validation ----
        self.addParameter(QgsProcessingParameterFile(
            self.VALIDATION_CSV,
            'Independent Validation CSV (optional - e.g. trail counters, GPS tracks)',
            behavior=QgsProcessingParameterFile.Behavior.File,
            fileFilter='CSV files (*.csv)', optional=True
        ))
        self.addParameter(_advanced(QgsProcessingParameterString(
            self.VAL_X_FIELD, 'Validation X Field', defaultValue='X', optional=True)))
        self.addParameter(_advanced(QgsProcessingParameterString(
            self.VAL_Y_FIELD, 'Validation Y Field', defaultValue='Y', optional=True)))
        self.addParameter(_advanced(QgsProcessingParameterString(
            self.VAL_VALUE_FIELD, 'Validation Observed-Value Field',
            defaultValue='observed', optional=True)))

        # ---- outputs ----
        self.addParameter(QgsProcessingParameterRasterDestination(
            self.OUTPUT_RASTER, 'Ecosystem Service Use Intensity Map'
        ))
        self.addParameter(QgsProcessingParameterRasterDestination(
            self.OUTPUT_UNCERTAINTY, 'Prediction Uncertainty Map (forest spread)',
            optional=True, createByDefault=False
        ))
        self.addParameter(QgsProcessingParameterRasterDestination(
            self.OUTPUT_AOA, 'Area of Applicability Mask (1 = inside)',
            optional=True, createByDefault=False
        ))
        self.addParameter(QgsProcessingParameterFileDestination(
            self.OUTPUT_REPORT, 'Model Performance Report', fileFilter='Text files (*.txt)'
        ))
        self.addParameter(QgsProcessingParameterBoolean(
            self.SAVE_MODEL, 'Save Trained Model', defaultValue=True
        ))
        self.addParameter(QgsProcessingParameterFileDestination(
            self.MODEL_FILE, 'Model File (.pkl)', fileFilter='Pickle files (*.pkl)', optional=True
        ))

    # ------------------------------------------------------------- helpers --

    def _layer_for(self, param_name, parameters, context):
        return resolve_raster_source(
            parameters.get(param_name) or
            self.parameterAsRasterLayer(parameters, param_name, context)
        )

    def _collect_layers(self, parameters, context, feedback):
        """
        Resolve the ten named rasters plus any additional covariates.

        Returns (ordered_names, {name: layer}, extra_names).
        """
        layers: Dict[str, object] = {}
        order: List[str] = []

        for name, raster_param, _ in self._RASTER_PAIRS:
            layer = self._layer_for(raster_param, parameters, context)
            if layer is not None:
                layers[name] = layer
                order.append(name)

        extra_names: List[str] = []
        try:
            extra_layers = self.parameterAsLayerList(parameters, self.EXTRA_RASTERS, context) or []
        except Exception:
            extra_layers = []
        for layer in extra_layers:
            layer = resolve_raster_source(layer)
            if layer is None:
                continue
            base = 'x_' + _safe_name(layer.name())
            name, i = base, 2
            while name in layers:
                name, i = '%s_%d' % (base, i), i + 1
            layers[name] = layer
            order.append(name)
            extra_names.append(name)
            feedback.pushInfo('  additional covariate: %s  <- "%s"' % (name, layer.name()))

        return order, layers, extra_names

    # ------------------------------------------------------------- process --

    def processAlgorithm(self, parameters, context, feedback):
        if not SKLEARN_AVAILABLE:
            raise QgsProcessingException(
                'scikit-learn not found. Install: pip install scikit-learn'
            )

        csv_file        = self.parameterAsFile(parameters, self.INPUT_CSV, context)
        x_field         = self.parameterAsString(parameters, self.X_FIELD, context)
        y_field         = self.parameterAsString(parameters, self.Y_FIELD, context)
        activity_field  = self.parameterAsString(parameters, self.ACTIVITY_FIELD, context)
        target_field    = (self.parameterAsString(parameters, self.TARGET_FIELD, context) or '').strip()
        weights_csv     = self.parameterAsFile(parameters, self.WEIGHTS_CSV, context)
        ml_method       = self.parameterAsEnum(parameters, self.ML_METHOD, context)
        target_concept  = 'weighted_use' if self.parameterAsEnum(parameters, self.TARGET_CONCEPT, context) == 1 else 'actual_use'
        target_radius   = self.parameterAsDouble(parameters, self.TARGET_RADIUS, context)
        use_spatial_cv  = self.parameterAsBool(parameters, self.USE_SPATIAL_CV, context)
        buffer_mode     = self.parameterAsEnum(parameters, self.BUFFER_MODE, context)
        cv_folds        = self.parameterAsInt(parameters, self.CV_FOLDS, context)
        manual_buffer   = self.parameterAsDouble(parameters, self.CV_BUFFER, context)
        test_size       = self.parameterAsDouble(parameters, self.TEST_SIZE, context)
        random_state    = self.parameterAsInt(parameters, self.RANDOM_STATE, context)
        n_estimators    = self.parameterAsInt(parameters, self.N_ESTIMATORS, context)
        max_depth_raw   = self.parameterAsInt(parameters, self.MAX_DEPTH, context)
        max_depth       = None if max_depth_raw == 0 else max_depth_raw
        do_perm         = self.parameterAsBool(parameters, self.PERM_IMPORTANCE, context)
        perm_repeats    = self.parameterAsInt(parameters, self.PERM_REPEATS, context)
        validation_csv  = self.parameterAsFile(parameters, self.VALIDATION_CSV, context)
        val_x           = self.parameterAsString(parameters, self.VAL_X_FIELD, context) or 'X'
        val_y           = self.parameterAsString(parameters, self.VAL_Y_FIELD, context) or 'Y'
        val_value       = self.parameterAsString(parameters, self.VAL_VALUE_FIELD, context) or 'observed'
        output_raster   = self.parameterAsOutputLayer(parameters, self.OUTPUT_RASTER, context)
        output_unc      = self.parameterAsOutputLayer(parameters, self.OUTPUT_UNCERTAINTY, context)
        output_aoa      = self.parameterAsOutputLayer(parameters, self.OUTPUT_AOA, context)
        output_report   = self.parameterAsFileOutput(parameters, self.OUTPUT_REPORT, context)
        save_model      = self.parameterAsBool(parameters, self.SAVE_MODEL, context)
        model_file      = self.parameterAsFileOutput(parameters, self.MODEL_FILE, context)

        want_unc = bool(parameters.get(self.OUTPUT_UNCERTAINTY)) and bool(output_unc)
        want_aoa = bool(parameters.get(self.OUTPUT_AOA)) and bool(output_aoa)

        feedback = QgsProcessingMultiStepFeedback(9, feedback)

        # ------------------------------------------------------------- 1. CSV
        feedback.setCurrentStep(0)
        feedback.pushInfo('Reading CSV file...')
        try:
            df = pd.read_csv(csv_file)
        except Exception as e:
            raise QgsProcessingException(f'Cannot read CSV: {e}')

        needed_fields = [x_field, y_field]
        if not target_field:
            needed_fields.append(activity_field)
        missing_fields = [f for f in needed_fields if f not in df.columns]
        if missing_fields:
            raise QgsProcessingException(
                f'Missing fields: {", ".join(missing_fields)}. '
                f'Available columns: {", ".join(map(str, df.columns))}'
            )
        if target_field and target_field not in df.columns:
            raise QgsProcessingException(
                f'Measured response field "{target_field}" is not a column of the CSV.'
            )

        df[x_field] = pd.to_numeric(df[x_field], errors='coerce')
        df[y_field] = pd.to_numeric(df[y_field], errors='coerce')
        drop_on = [x_field, y_field]
        if target_field:
            df[target_field] = pd.to_numeric(df[target_field], errors='coerce')
            drop_on.append(target_field)

        n_before = len(df)
        df = df.dropna(subset=drop_on).reset_index(drop=True)
        if len(df) < n_before:
            feedback.pushWarning(
                f'  {n_before - len(df)} record(s) dropped: missing/non-numeric '
                f'{"coordinates or response" if target_field else "coordinates"}.'
            )
        if len(df) < MIN_TRAIN_SAMPLES:
            raise QgsProcessingException(
                f'Only {len(df)} usable survey records; at least {MIN_TRAIN_SAMPLES} are required.'
            )
        feedback.pushInfo(f'Loaded {len(df)} records.')
        if len(df) < ADVISED_MIN_SAMPLES:
            feedback.pushWarning(
                f'  {len(df)} records is below the {ADVISED_MIN_SAMPLES} generally advised for '
                f'a defensible spatially cross-validated model. Treat the output as exploratory.'
            )

        # ------------------------------------------------- 2. CICES summary --
        feedback.setCurrentStep(1)
        weights_override = None
        if weights_csv:
            try:
                weights_override = load_weights_table(weights_csv)
                feedback.pushInfo(
                    f'Activity weight table loaded: {len(weights_override)} entries '
                    f'(overrides the built-in CICES defaults).'
                )
            except Exception as e:
                raise QgsProcessingException(f'Cannot read the activity weight table: {e}')

        es_summary, match_info = None, None
        if activity_field in df.columns:
            feedback.pushInfo('')
            feedback.pushInfo('=' * 60)
            feedback.pushInfo('ECOSYSTEM SERVICE CLASSIFICATION (CICES v5.1)')
            feedback.pushInfo('=' * 60)
            es_summary = generate_es_summary(df, activity_field)
            match_info = describe_activity_matching(df, activity_field, weights_override)
            for section, count in es_summary['cices_sections'].items():
                feedback.pushInfo(f'  {section}: {count} activity types')
            feedback.pushInfo(
                f'  Activity labels matched: '
                f'{len(match_info["matched"])}/'
                f'{len(match_info["matched"]) + len(match_info["unmatched"])} '
                f'({match_info["pct_matched_records"]:.0f}% of records); '
                f'weights from {match_info["weights_source"]}'
            )
            if match_info['unmatched']:
                feedback.pushWarning(
                    '  Unmatched activity labels (weight defaults to 1.0): '
                    + ', '.join(match_info['unmatched'][:15])
                    + (' ...' if len(match_info['unmatched']) > 15 else '')
                )
                if (target_concept == 'weighted_use' and not target_field
                        and match_info['pct_matched_records'] == 0):
                    feedback.pushWarning(
                        '  NO activity label matched: "Weighted Use" is identical to '
                        '"Actual Use" for this dataset.'
                    )
            feedback.pushInfo('=' * 60)
            feedback.pushInfo('')

        # -------------------------------------------------- 3. raster inputs --
        feedback.setCurrentStep(2)
        feedback.pushInfo('Resolving raster layers...')

        feature_order, layer_map, extra_names = self._collect_layers(parameters, context, feedback)
        if not feature_order:
            raise QgsProcessingException('At least one raster layer is required!')

        x_coords = df[x_field].values.astype(float)
        y_coords_arr = df[y_field].values.astype(float)

        infos = {}
        for name in feature_order:
            try:
                infos[name] = get_raster_info(layer_map[name])
            except ValueError as e:
                raise QgsProcessingException(str(e))

        reference_name = feature_order[0]
        reference_info = infos[reference_name]
        for name in feature_order[1:]:
            problem = check_grid_compatible(reference_info, infos[name], reference_name, name)
            if problem:
                raise QgsProcessingException(
                    problem + ' All input rasters must share one grid '
                              '(same CRS, extent, cell size); use Raster > Align Rasters.'
                )

        fraction, problem = check_points_within_raster(reference_info, x_coords, y_coords_arr)
        if problem:
            raise QgsProcessingException(problem)
        feedback.pushInfo(f'  {fraction:.0%} of survey points fall inside the raster extent.')

        feature_data: Dict[str, np.ndarray] = {}
        for name in feature_order:
            feature_data[name] = extract_raster_values(layer_map[name], x_coords, y_coords_arr)
            feedback.pushInfo(f'  + {name}')

        # --------------------------------------------------- 4. feature prep --
        feedback.setCurrentStep(3)
        feedback.pushInfo('Preparing features...')

        cat_flags = {name: self.parameterAsBool(parameters, cat_p, context)
                     for name, _, cat_p in self._RASTER_PAIRS}
        categorical_features = [n for n in feature_order if cat_flags.get(n)]
        ignored_cat = [n for n, on in cat_flags.items() if on and n not in feature_data]
        if ignored_cat:
            feedback.pushWarning(
                '  Categorical flag ignored (no raster supplied): ' + ', '.join(ignored_cat)
            )

        df_feat = pd.DataFrame(feature_data)
        missing_report = report_missing_data(df_feat, feature_order)
        for col, info in missing_report.items():
            if info['n_missing'] > 0:
                feedback.pushWarning(
                    f'  {col}: {info["n_missing"]} missing ({info["pct_missing"]}%) '
                    f'-> strategy: {info["strategy"]}'
                )
        fully_missing = [c for c, i in missing_report.items() if i['n_missing'] == len(df_feat)]
        if fully_missing:
            raise QgsProcessingException(
                'No raster value could be read at any survey point for: '
                + ', '.join(fully_missing)
                + '. Check that the survey coordinates and the rasters use the same CRS.'
            )
        df_feat = impute_missing(df_feat, feature_order, strategy='median')

        feature_columns = list(feature_order)
        if categorical_features:
            df_feat = pd.get_dummies(df_feat, columns=categorical_features, drop_first=False)
            feature_columns = list(df_feat.columns)
            feedback.pushInfo(f'  One-hot encoded -> {len(feature_columns)} features total')
        X = df_feat.values.astype(float)

        # ------------------------------------------------------- 5. target ---
        feedback.setCurrentStep(4)
        if target_field:
            y = df[target_field].values.astype(float)
            target_desc = f'measured field "{target_field}"'
            feedback.pushInfo(f'Response variable: {target_desc}')
        else:
            feedback.pushInfo(
                f'Computing target variable: {target_concept} (radius {target_radius:g})...'
            )
            y = compute_weighted_target(
                df, activity_field, x_field, y_field,
                radius_m=target_radius, target_concept=target_concept,
                weights_override=weights_override
            )
            target_desc = f'{target_concept} within {target_radius:g} map units'
            feedback.pushWarning(
                '  NOTE: this response is derived from the survey points themselves, so it '
                'partly encodes the sampling design. Supply a measured response field, and '
                'an independent validation set, wherever possible.'
            )
        feedback.pushInfo(f'  Target: min={y.min():.2f}, max={y.max():.2f}, mean={y.mean():.2f}')
        if float(np.std(y)) == 0.0:
            raise QgsProcessingException(
                f'The target variable is constant ({y[0]:.2f} everywhere). '
                f'Choose a neighbourhood radius comparable to the spacing of the survey points, '
                f'or supply a measured response field.'
            )

        # spatial structure of the response - also drives the buffer
        vario = diag.variogram_range(y, x_coords, y_coords_arr, random_state=random_state)
        if vario.get('ok'):
            feedback.pushInfo(
                f'  Variogram range of the target: {vario["range"]:.1f} map units '
                f'({vario["method"]})'
            )
            if not vario.get('resolved', True):
                feedback.pushWarning(
                    '  The range was not resolved inside the sampling window; treat it as a '
                    'lower bound and consider setting the buffer manually.'
                )
        else:
            feedback.pushWarning(f'  Variogram not estimated: {vario.get("reason")}')

        # ------------------------------------------------------ 6. training ---
        feedback.setCurrentStep(5)
        feedback.pushInfo('Training model...')

        scaler = StandardScaler()
        models: Dict = {}
        results: Dict = {}
        cv_results: Dict = {}

        if use_spatial_cv:
            if buffer_mode == 0 and vario.get('ok'):
                buffer_value = float(vario['range'])
                buffer_rule = 'variogram range of the target'
            elif buffer_mode == 0:
                buffer_value = auto_buffer_distance(x_coords, y_coords_arr)
                buffer_rule = 'nearest-neighbour fallback (variogram unavailable)'
            elif buffer_mode == 1:
                buffer_value = auto_buffer_distance(x_coords, y_coords_arr)
                buffer_rule = '2 x median nearest-neighbour distance'
            elif buffer_mode == 2:
                buffer_value = manual_buffer
                buffer_rule = 'manual'
            else:
                buffer_value = 0.0
                buffer_rule = 'none'

            feedback.pushInfo(f'  Buffer rule: {buffer_rule} -> {buffer_value:.1f} map units')
            train_idx, test_idx, split_info = spatial_train_test_split(
                x_coords, y_coords_arr, test_size=test_size, random_state=random_state,
                buffer_distance=buffer_value, return_info=True
            )
            split_info['rule'] = buffer_rule
            feedback.pushInfo(
                f'  Buffer applied: {split_info["applied_buffer"]:.1f} '
                f'(requested {split_info["requested_buffer"]:.1f}); '
                f'{split_info["n_excluded_by_buffer"]} point(s) excluded as neighbours.'
            )
            if split_info['buffer_reduced']:
                feedback.pushWarning(
                    '  The requested buffer removed too much of the training data and was '
                    'reduced automatically. Report the applied value, not the requested one.'
                )
        else:
            feedback.pushWarning(
                '  Using a standard random train/test split. With spatially autocorrelated '
                'data this inflates the apparent skill (Roberts et al., 2017).'
            )
            from sklearn.model_selection import train_test_split
            all_idx = np.arange(len(X))
            train_idx, test_idx = train_test_split(
                all_idx, test_size=test_size, random_state=random_state
            )
            split_info = {'applied_buffer': 0.0, 'requested_buffer': 0.0,
                          'buffer_reduced': False, 'n_train': len(train_idx),
                          'n_test': len(test_idx), 'n_excluded_by_buffer': 0,
                          'rule': 'random split (no buffer)'}

        if len(train_idx) < MIN_TRAIN_SAMPLES or len(test_idx) < 2:
            raise QgsProcessingException(
                f'Train/test split left too few samples '
                f'(train={len(train_idx)}, test={len(test_idx)}). '
                f'Reduce the test ratio or the buffer distance, or add more survey points.'
            )
        feedback.pushInfo(f'  Train: {len(train_idx)}  |  Test: {len(test_idx)}')
        if len(train_idx) < ADVISED_MIN_TRAIN:
            feedback.pushWarning(
                f'  Effective training sample is only {len(train_idx)} points. A management '
                f'product should not rest on this; report it explicitly.'
            )

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc = scaler.transform(X_test)

        if ml_method == 1 and not XGBOOST_AVAILABLE:
            feedback.pushWarning(
                'XGBoost not available (pip install xgboost). Falling back to Random Forest.'
            )
            ml_method = 0

        cv_note = None
        if use_spatial_cv and len(X) < cv_folds * 2:
            cv_note = f'Spatial CV skipped: {len(X)} samples are too few for {cv_folds} folds.'
            feedback.pushWarning('  ' + cv_note)

        def _run_cv(estimator, label):
            if not use_spatial_cv or cv_note:
                return
            try:
                cv = spatial_cross_validate(
                    estimator, X, y, x_coords, y_coords_arr,
                    StandardScaler(), n_splits=cv_folds, random_state=random_state
                )
                cv_results[label] = cv
                if cv['n_splits'] != cv['n_splits_requested']:
                    feedback.pushWarning(
                        f'  {label}: only {cv["n_splits"]} of {cv["n_splits_requested"]} '
                        f'spatial folds could be formed.'
                    )
                feedback.pushInfo(
                    f'  {label} Spatial CV R2: {cv["r2_mean"]:.3f} +/- {cv["r2_std"]:.3f} '
                    f'({cv["n_splits"]} folds)'
                )
            except Exception as e:
                feedback.pushWarning(f'  {label}: spatial CV failed ({e}).')

        if ml_method in (0, 2):
            feedback.pushInfo('  Training Random Forest...')
            rf = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth,
                                       random_state=random_state, n_jobs=-1)
            rf.fit(X_train_sc, y_train)
            results['Random Forest'] = self._evaluate(y_test, rf.predict(X_test_sc))
            models['Random Forest'] = rf
            _run_cv(RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth,
                                          random_state=random_state, n_jobs=-1),
                    'Random Forest')

        if ml_method in (1, 2):
            if not XGBOOST_AVAILABLE:
                feedback.pushWarning('XGBoost not available; using Random Forest only.')
            else:
                feedback.pushInfo('  Training XGBoost...')
                xgb_model = xgb.XGBRegressor(
                    n_estimators=n_estimators, max_depth=max_depth if max_depth else 6,
                    random_state=random_state, n_jobs=-1)
                xgb_model.fit(X_train_sc, y_train)
                results['XGBoost'] = self._evaluate(y_test, xgb_model.predict(X_test_sc))
                models['XGBoost'] = xgb_model
                _run_cv(xgb.XGBRegressor(
                    n_estimators=n_estimators, max_depth=max_depth if max_depth else 6,
                    random_state=random_state, n_jobs=-1), 'XGBoost')

        if not results:
            raise QgsProcessingException('No model was successfully trained.')

        # Model selection on the spatial CV score, not the optimistic hold-out score.
        if cv_results:
            best_name = max(cv_results, key=lambda k: cv_results[k]['r2_mean'])
            selection_metric = 'spatial CV R2'
        else:
            best_name = max(results, key=lambda k: results[k]['r2'])
            selection_metric = 'hold-out R2'
        best_model = models[best_name]
        feedback.pushInfo(f'  Best model: {best_name} (selected on {selection_metric})')

        # --------------------------------------------- 7. model diagnostics --
        feedback.setCurrentStep(6)
        feedback.pushInfo('Running model diagnostics...')

        perm_result = None
        if do_perm:
            try:
                perm_result = diag.permutation_importance_scores(
                    best_model, X_test_sc, y_test, feature_columns,
                    n_repeats=perm_repeats, random_state=random_state)
                top = sorted(perm_result['scores'].items(),
                             key=lambda kv: kv[1]['mean'], reverse=True)[:5]
                feedback.pushInfo('  Permutation importance (top 5): '
                                  + ', '.join(f'{k}={v["mean"]:.3f}' for k, v in top))
            except Exception as e:
                feedback.pushWarning(f'  Permutation importance failed: {e}')

        residual_test = None
        if best_name in cv_results and np.isfinite(cv_results[best_name]['oof_pred']).any():
            oof = cv_results[best_name]['oof_pred']
            mask = np.isfinite(oof)
            residual_test = diag.morans_i(y[mask] - oof[mask],
                                          x_coords[mask], y_coords_arr[mask])
            residual_source = 'out-of-fold residuals (spatial CV)'
        else:
            residual_test = diag.morans_i(y_test - best_model.predict(X_test_sc),
                                          x_coords[test_idx], y_coords_arr[test_idx])
            residual_source = 'hold-out residuals'
        if residual_test.get('ok'):
            feedback.pushInfo(
                f'  Moran\'s I of {residual_source}: I={residual_test["i"]:+.3f} '
                f'(p={residual_test["p_value"]:.3g})')
            if residual_test['p_value'] < 0.05 and residual_test['i'] > residual_test['expected_i']:
                feedback.pushWarning('  ' + residual_test['interpretation'])
        else:
            feedback.pushWarning(f'  Moran\'s I not computed: {residual_test.get("reason")}')

        # Area of Applicability reference, weighted by permutation importance
        aoa_model = None
        try:
            if perm_result:
                imp = [perm_result['scores'][c]['mean'] for c in feature_columns]
            elif hasattr(best_model, 'feature_importances_'):
                imp = list(best_model.feature_importances_)
            else:
                imp = None
            folds = None
            if use_spatial_cv and not cv_note:
                try:
                    all_folds = spatial_kfold_split(x_coords, y_coords_arr, cv_folds, random_state)
                    pos = {g: i for i, g in enumerate(train_idx)}
                    folds = []
                    for tr, te in all_folds:
                        tr_l = [pos[g] for g in tr if g in pos]
                        te_l = [pos[g] for g in te if g in pos]
                        if tr_l and te_l:
                            folds.append((np.array(tr_l), np.array(te_l)))
                except Exception:
                    folds = None
            aoa_model = diag.build_aoa_model(X_train_sc, importances=imp, cv_folds=folds)
            feedback.pushInfo(
                f'  Area of Applicability threshold: DI <= {aoa_model["threshold"]:.3f}')
        except Exception as e:
            feedback.pushWarning(f'  Area of Applicability could not be built: {e}')

        # ------------------------------------------------------ 8. predict ---
        feedback.setCurrentStep(7)
        feedback.pushInfo('Predicting for entire study area...')
        aoa_stats = self._predict_raster(
            best_model, scaler, feature_columns, feature_order, layer_map,
            output_raster, feedback, categorical_features,
            uncertainty_path=output_unc if want_unc else None,
            aoa_path=output_aoa if want_aoa else None,
            aoa_model=aoa_model,
        )

        # --------------------------------------- 9. independent validation ---
        feedback.setCurrentStep(8)
        external = None
        if validation_csv:
            external = self._external_validation(
                validation_csv, val_x, val_y, val_value, output_raster, feedback)

        report_text = self._generate_report(
            results=results, cv_results=cv_results, best_name=best_name,
            selection_metric=selection_metric, feature_columns=feature_columns,
            feature_order=feature_order, extra_names=extra_names,
            best_model=best_model, n_samples=len(df), test_size=test_size,
            target_desc=target_desc, target_field=target_field,
            target_radius=target_radius, es_summary=es_summary, match_info=match_info,
            missing_report=missing_report, split_info=split_info,
            use_spatial_cv=use_spatial_cv, cv_folds=cv_folds, cv_note=cv_note,
            vario=vario, perm_result=perm_result, residual_test=residual_test,
            residual_source=residual_source, aoa_model=aoa_model, aoa_stats=aoa_stats,
            external=external,
        )
        with open(output_report, 'w', encoding='utf-8') as f:
            f.write(report_text)
        feedback.pushInfo(f'Report saved: {output_report}')

        if save_model and model_file:
            model_data = {
                'model': best_model,
                'scaler': scaler,
                'feature_columns': feature_columns,
                'base_features': list(feature_order),
                'extra_features': list(extra_names),
                'categorical_features': categorical_features,
                'model_name': best_name,
                'selection_metric': selection_metric,
                'performance': results[best_name],
                'spatial_cv': {k: v for k, v in cv_results.get(best_name, {}).items()
                               if k not in ('oof_pred', 'splits')} or None,
                'permutation_importance': perm_result,
                'residual_morans_i': residual_test,
                'variogram': {k: v for k, v in vario.items() if k not in ('lags', 'gamma', 'n_pairs')},
                'aoa': aoa_model,
                'target_concept': target_concept,
                'target_field': target_field or None,
                'target_radius': target_radius,
                'split_info': split_info,
                'plugin_version': '1.0.0',
                'framework': 'CICES v5.1',
            }
            with open(model_file, 'wb') as f:
                pickle.dump(model_data, f)
            feedback.pushInfo(f'Model saved: {model_file}')

        feedback.pushInfo('Processing complete!')
        return {
            self.OUTPUT_RASTER: output_raster,
            self.OUTPUT_UNCERTAINTY: output_unc if want_unc else None,
            self.OUTPUT_AOA: output_aoa if want_aoa else None,
            self.OUTPUT_REPORT: output_report,
            self.MODEL_FILE: model_file if save_model else None,
        }

    # ---------------------------------------------------------------------- #

    def _evaluate(self, y_true, y_pred) -> Dict:
        mse = mean_squared_error(y_true, y_pred)
        return {
            'r2':   float(r2_score(y_true, y_pred)),
            'rmse': float(np.sqrt(mse)),
            'mae':  float(mean_absolute_error(y_true, y_pred)),
            'mse':  float(mse),
        }

    def _predict_raster(self, model, scaler, feature_columns, feature_order, layer_map,
                        output_path, feedback, categorical_features=None,
                        uncertainty_path=None, aoa_path=None, aoa_model=None):
        """
        Predict over the whole study area, optionally with uncertainty and an
        Area of Applicability mask.

        Rasters are held in memory as one float32 stack; prediction runs row by
        row. Peak memory is about 4 bytes x rows x cols x number_of_rasters.
        """
        categorical_features = categorical_features or []

        try:
            loaded = load_raster_stack(layer_map, feature_order, feedback=None)
        except ValueError as e:
            raise QgsProcessingException(str(e))

        info = loaded['info']
        stack = loaded['stack']
        base_names = loaded['base_names']
        y_size, x_size = info['y_size'], info['x_size']

        prediction = np.full((y_size, x_size), -9999, dtype=np.float32)
        uncertainty = np.full((y_size, x_size), -9999, dtype=np.float32) if uncertainty_path else None
        aoa = np.full((y_size, x_size), -9999, dtype=np.float32) if (aoa_path and aoa_model) else None

        if uncertainty_path and not diag.supports_tree_uncertainty(model):
            feedback.pushWarning(
                '  The selected model is not a forest; no uncertainty surface can be derived '
                'from tree spread. Skipping the uncertainty output.')
            uncertainty = None
        if uncertainty is not None:
            feedback.pushInfo('  Uncertainty surface requested - this multiplies prediction time '
                              'by the number of trees.')

        n_predicted = 0
        inside_count = 0
        for i in range(y_size):
            if feedback.isCanceled():
                break
            if i % 10 == 0:
                feedback.setProgress(int(i / y_size * 100))

            row = stack[:, i, :].T
            valid = ~np.isnan(row).any(axis=1)
            if not valid.any():
                continue

            df_row = pd.DataFrame(row[valid], columns=base_names)
            if categorical_features:
                df_row = pd.get_dummies(df_row, columns=categorical_features, drop_first=False)
                for col in feature_columns:
                    if col not in df_row.columns:
                        df_row[col] = 0
                df_row = df_row[feature_columns]

            X_row = scaler.transform(df_row.values.astype(float))
            prediction[i, valid] = model.predict(X_row)
            n_predicted += int(valid.sum())

            if uncertainty is not None:
                std = diag.tree_prediction_std(model, X_row)
                if std is not None:
                    uncertainty[i, valid] = std
            if aoa is not None:
                mask = diag.inside_aoa(aoa_model, X_row)
                aoa[i, valid] = mask.astype(np.float32)
                inside_count += int(mask.sum())

        if n_predicted == 0:
            raise QgsProcessingException(
                'No pixel could be predicted: every cell has a NoData value in at least '
                'one input raster. Check the NoData masks and the extent overlap.')

        feedback.pushInfo(
            f'  {n_predicted} of {y_size * x_size} cells predicted '
            f'({n_predicted / (y_size * x_size):.0%}).')

        save_raster(output_path, prediction, info['gt'], info['proj'],
                    description='Ecosystem Service Use Intensity (Actual Flow)', nodata=-9999)

        if uncertainty is not None:
            save_raster(uncertainty_path, uncertainty, info['gt'], info['proj'],
                        description='Prediction uncertainty (SD of forest trees)', nodata=-9999)
            feedback.pushInfo(f'  Uncertainty map saved: {uncertainty_path}')

        stats = None
        if aoa is not None:
            save_raster(aoa_path, aoa, info['gt'], info['proj'],
                        description='Area of Applicability (1 = inside, 0 = extrapolation)',
                        nodata=-9999)
            share = inside_count / n_predicted if n_predicted else 0.0
            stats = {'inside': inside_count, 'predicted': n_predicted, 'share': share}
            feedback.pushInfo(
                f'  Area of Applicability: {share:.0%} of predicted cells are inside.')
            if share < 0.5:
                feedback.pushWarning(
                    '  More than half of the map is outside the area of applicability - '
                    'those predictions are extrapolations and should not be interpreted.')
        return stats

    def _external_validation(self, path, x_field, y_field, value_field,
                             prediction_path, feedback) -> Optional[Dict]:
        """Compare the prediction surface with an independent observation set."""
        feedback.pushInfo('Validating against the independent observation set...')
        try:
            vdf = pd.read_csv(path)
        except Exception as e:
            feedback.pushWarning(f'  Cannot read the validation CSV: {e}')
            return None

        for f in (x_field, y_field, value_field):
            if f not in vdf.columns:
                feedback.pushWarning(
                    f'  Validation CSV has no column "{f}" '
                    f'(available: {", ".join(map(str, vdf.columns))}).')
                return None

        for f in (x_field, y_field, value_field):
            vdf[f] = pd.to_numeric(vdf[f], errors='coerce')
        vdf = vdf.dropna(subset=[x_field, y_field, value_field])
        if len(vdf) < 5:
            feedback.pushWarning('  Fewer than 5 usable validation points.')
            return None

        from ..utils.raster_utils import resolve_raster_source as _rrs
        layer = _rrs(prediction_path)
        if layer is None:
            feedback.pushWarning('  Prediction raster could not be reopened for validation.')
            return None

        predicted = extract_raster_values(layer, vdf[x_field].values, vdf[y_field].values)
        predicted = np.where(predicted == -9999, np.nan, predicted)
        result = diag.evaluate_against_observations(vdf[value_field].values, predicted)
        if result.get('ok'):
            feedback.pushInfo(
                f'  Independent validation (n={result["n"]}): R2={result["r2"]:.3f}, '
                f'Spearman rho={result.get("spearman_rho", float("nan")):.3f}')
        else:
            feedback.pushWarning(f'  Independent validation: {result.get("reason")}')
        return result

    # ---------------------------------------------------------------------- #

    def _generate_report(self, **k) -> str:
        results = k['results']; cv_results = k['cv_results']; best = k['best_name']
        L = [
            '=' * 80,
            'ECOSYSTEM SERVICE USE INTENSITY ANALYSIS - MODEL PERFORMANCE REPORT',
            '=' * 80,
            '',
            'CONCEPTUAL NOTE:',
            '  This model estimates recreational USE INTENSITY (Actual Flow/Use),',
            '  NOT biophysical ecosystem service supply/capacity.',
            '  Reference: Villamagna et al. (2013), Ecological Complexity 15, 114-121.',
            '',
            '-' * 80,
            '1. RESPONSE VARIABLE',
            '-' * 80,
            f'  Definition        : {k["target_desc"]}',
        ]
        if k['target_field']:
            L.append('  Source            : measured field from the survey table')
            L.append('  Note              : the response is an independent measurement, so it')
            L.append('                      does not encode the sampling design.')
        else:
            L.append(f'  Neighbourhood     : {k["target_radius"]:g} map units')
            L.append('  CAUTION           : the response is derived from the survey points')
            L.append('                      themselves (a kernel density of the sample) and')
            L.append('                      therefore partly reflects the sampling design.')
            L.append('                      Report a sensitivity analysis over the radius, and')
            L.append('                      validate against an independent source.')
        v = k['vario']
        if v.get('ok'):
            L.append(f'  Variogram range   : {v["range"]:.1f} map units ({v["method"]})')
            L.append(f'  Nugget / sill     : {v.get("nugget", float("nan")):.4g} / '
                     f'{v.get("sill", float("nan")):.4g}')
            if not v.get('resolved', True):
                L.append('  NOTE              : range not resolved within the sampling window.')

        L += ['', '-' * 80, '2. PREDICTORS', '-' * 80,
              f'  Rasters used      : {len(k["feature_order"])} '
              f'({", ".join(k["feature_order"])})']
        if k['extra_names']:
            L.append(f'  Additional        : {", ".join(k["extra_names"])}')
        else:
            L.append('  Additional        : none - consider adding accessibility variables')
            L.append('                      (roads, trailheads, parking, settlements), which')
            L.append('                      usually dominate recreational use.')
        L.append(f'  Model matrix      : {len(k["feature_columns"])} columns after encoding')
        miss = [f'  {c}: {i["n_missing"]} ({i["pct_missing"]}%) -> {i["strategy"]}'
                for c, i in k['missing_report'].items() if i['n_missing'] > 0]
        L += ['', '  Missing raster values at survey points:'] + (miss or ['    none'])

        s = k['split_info']
        L += ['', '-' * 80, '3. VALIDATION DESIGN', '-' * 80,
              f'  Records           : {k["n_samples"]}',
              f'  Test split        : {k["test_size"]:.0%}',
              f'  Train / test      : {s.get("n_train", "?")} / {s.get("n_test", "?")}']
        if k['use_spatial_cv']:
            L += [f'  Buffer rule       : {s.get("rule", "?")}',
                  f'  Buffer requested  : {s.get("requested_buffer", 0.0):.1f} map units',
                  f'  Buffer applied    : {s.get("applied_buffer", 0.0):.1f} map units',
                  f'  Excluded by buffer: {s.get("n_excluded_by_buffer", 0)}',
                  f'  Spatial CV folds  : {k["cv_folds"]} requested']
            if s.get('buffer_reduced'):
                L.append('  NOTE              : buffer reduced automatically to keep a usable '
                         'training set.')
            if k['cv_note']:
                L.append(f'  NOTE              : {k["cv_note"]}')
        else:
            L += ['  WARNING           : random split - with spatially autocorrelated data',
                  '                      this inflates R2 (Roberts et al., 2017).']
        if s.get('n_train', 0) and s['n_train'] < ADVISED_MIN_TRAIN:
            L.append(f'  WARNING           : effective training sample is only {s["n_train"]} '
                     f'points.')

        L += ['', '-' * 80, '4. MODEL PERFORMANCE', '-' * 80, '']
        for name, m in results.items():
            L.append(f'{name}:')
            L.append(f'  Hold-out R2       : {m["r2"]:.4f}')
            L.append(f'  RMSE / MAE        : {m["rmse"]:.4f} / {m["mae"]:.4f}')
            if name in cv_results:
                cv = cv_results[name]
                L.append(f'  Spatial CV R2     : {cv["r2_mean"]:.4f} +/- {cv["r2_std"]:.4f} '
                         f'({cv["n_splits"]} of {cv["n_splits_requested"]} folds)')
                L.append(f'  Spatial CV RMSE   : {cv["rmse_mean"]:.4f} +/- {cv["rmse_std"]:.4f}')
                gap = m['r2'] - cv['r2_mean']
                L.append(f'  Optimism (gap)    : {gap:+.4f} - how much of the hold-out score')
                L.append('                      came from spatial autocorrelation.')
            L.append('')
        L += [f'  BEST MODEL        : {best}  (selected on {k["selection_metric"]})',
              '  Report the spatial CV score, not the hold-out score, in publications.']

        L += ['', '-' * 80, '5. SPATIAL DIAGNOSTICS', '-' * 80]
        r = k['residual_test'] or {}
        if r.get('ok'):
            L += [f'  Moran\'s I         : {r["i"]:+.4f} (expected {r["expected_i"]:+.4f})',
                  f'  z / p             : {r["z_score"]:+.3f} / {r["p_value"]:.4g}',
                  f'  Weights           : {r["k"]}-nearest neighbours, row-standardised',
                  f'  Computed on       : {k["residual_source"]}',
                  f'  Interpretation    : {r["interpretation"]}']
        else:
            L.append(f'  Moran\'s I not computed: {r.get("reason", "unavailable")}')

        a = k['aoa_model']
        if a:
            L += ['', f'  Area of Applicability (Meyer & Pebesma, 2021)',
                  f'  DI threshold      : {a["threshold"]:.4f}',
                  f'  Training DI       : median {a["di_train_median"]:.4f}, '
                  f'max {a["di_train_max"]:.4f}']
            st = k['aoa_stats']
            if st:
                L.append(f'  Map inside AOA    : {st["share"]:.1%} of predicted cells '
                         f'({st["inside"]} of {st["predicted"]})')
                if st['share'] < 0.5:
                    L.append('  WARNING           : most of the map is an extrapolation.')

        L += ['', '-' * 80, '6. VARIABLE IMPORTANCE', '-' * 80]
        p = k['perm_result']
        if p:
            L += [f'  Permutation importance ({p["metric"]}, {p["n_repeats"]} repeats)',
                  '  This is the figure to report; it is not biased by the measurement',
                  '  scale or cardinality of a predictor (Strobl et al., 2007).', '']
            for rank, (name, sc) in enumerate(
                    sorted(p['scores'].items(), key=lambda kv: kv[1]['mean'], reverse=True), 1):
                L.append(f'  {rank:2d}. {name}: {sc["mean"]:+.4f} +/- {sc["std"]:.4f}')
        else:
            L.append('  Permutation importance was not computed.')

        bm = k['best_model']
        if hasattr(bm, 'feature_importances_'):
            L += ['', '  Impurity-based importance (BIASED - for comparison only):']
            imps = bm.feature_importances_
            for rank, i in enumerate(np.argsort(imps)[::-1], 1):
                L.append(f'  {rank:2d}. {k["feature_columns"][i]}: {imps[i]:.4f}')

        e = k['external']
        L += ['', '-' * 80, '7. INDEPENDENT VALIDATION', '-' * 80]
        if e and e.get('ok'):
            L += [f'  Validation points : {e["n"]}',
                  f'  R2                : {e["r2"]:.4f}',
                  f'  RMSE / MAE        : {e["rmse"]:.4f} / {e["mae"]:.4f}']
            if 'spearman_rho' in e:
                L.append(f'  Spearman rho      : {e["spearman_rho"]:.4f} '
                         f'(p={e["spearman_p"]:.4g})')
                L.append('  Rank agreement is the defensible claim when the external source')
                L.append('  is not on the same scale as the model target.')
        elif e:
            L.append(f'  Not evaluated: {e.get("reason")}')
        else:
            L += ['  No independent validation set was supplied.',
                  '  Validation against an external source (trail counters, GPS tracks,',
                  '  geotagged photographs, ticket records) is the single strongest way to',
                  '  show that the map reflects visitor behaviour rather than survey effort.']

        es = k['es_summary']; mi = k['match_info']
        if es and mi:
            L += ['', '-' * 80, '8. CICES v5.1 ACTIVITY CLASSIFICATION', '-' * 80]
            for section, cnt in es.get('cices_sections', {}).items():
                L.append(f'  {section}: {cnt}')
            L.append(f'  Labels matched    : {len(mi["matched"])} '
                     f'({mi["pct_matched_records"]:.0f}% of records)')
            L.append(f'  Weight source     : {mi["weights_source"]}')
            if mi['unmatched']:
                L.append('  Unmatched labels  : ' + ', '.join(mi['unmatched']))
            if mi['weights_source'] == 'built-in CICES defaults':
                L += ['  NOTE              : the built-in intensity weights are indicative',
                      '                      defaults with no empirical derivation. A study',
                      '                      using the weighted target should supply its own',
                      '                      table (expert elicitation / AHP) and report a',
                      '                      sensitivity analysis of the weighting scheme.']

        L += ['', '-' * 80, 'REFERENCES', '-' * 80,
              '  Breiman (2001). Random Forests. Machine Learning, 45(1), 5-32.',
              '  Chen & Guestrin (2016). XGBoost. KDD. doi:10.1145/2939672.2939785',
              '  Meyer & Pebesma (2021). Predicting into unknown space? Methods Ecol.',
              '      Evol., 12(9), 1620-1633.',
              '  Roberts et al. (2017). Cross-validation strategies. Ecography, 40(8).',
              '  Strobl et al. (2007). Bias in random forest variable importance.',
              '      BMC Bioinformatics, 8, 25.',
              '  Valavi et al. (2019). blockCV. Methods Ecol. Evol., 10(2), 225-232.',
              '  Villamagna et al. (2013). Capacity, pressure, demand, flow.',
              '      Ecological Complexity, 15, 114-121.',
              '  CICES v5.1 - Haines-Young & Potschin (2018).',
              '=' * 80]
        return '\n'.join(L)

    # ------------------------------------------------------------ metadata --

    def name(self):        return 'ecosystem_potential'
    def displayName(self): return 'Ecosystem Service Use Intensity Analysis'
    def group(self):       return 'Analysis'
    def groupId(self):     return 'analysis'
    def createInstance(self): return EcosystemPotentialAlgorithm()

    def shortHelpString(self):
        return """
        <p><b>Ecosystem Service Use Intensity Analysis</b></p>

        <p>Models the spatial distribution of recreational <b>use intensity</b>
        (Actual Flow) using Random Forest / XGBoost, aligned with <b>CICES v5.1</b>.</p>

        <p><b>Response variable.</b> By default it is the number (or CICES-weighted
        sum) of survey points within the target radius. That quantity is a kernel
        density of the sample itself and therefore partly encodes where you
        surveyed. If you have a measured response - counter readings, visit counts,
        track density - put it in a CSV column and name it in
        <i>Measured Response Field</i>; the radius is then ignored.</p>

        <p><b>Predictors.</b> Ten named variables plus any number of
        <i>Additional Covariate Rasters</i>. Recreational use is dominated by
        accessibility, so distance to roads, trailheads, parking and settlements
        belong in the model.</p>

        <p><b>Validation.</b> A buffered spatial train/test split sized on the
        empirical variogram range of the response, plus spatial block
        cross-validation. Model selection uses the spatial CV score. Moran's I of
        the out-of-fold residuals shows whether spatial structure remains.</p>

        <p><b>Honest maps.</b> Optional outputs: an uncertainty surface (spread of
        the forest) and an <b>Area of Applicability</b> mask (Meyer &amp; Pebesma,
        2021) marking where the model is extrapolating. An independent validation
        CSV can be scored against the prediction surface.</p>

        <p><b>All input rasters must share one grid</b> (same CRS, extent and cell
        size), and the survey X/Y must be in that CRS.</p>

        <p><b>Required libraries:</b> scikit-learn, scipy, pandas; xgboost optional.</p>
        """
