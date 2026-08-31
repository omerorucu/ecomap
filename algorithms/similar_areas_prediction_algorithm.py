"""
Similar Areas Prediction Algorithm
====================================
Applies a trained EcoMap model to a new extent.

Beyond producing a prediction surface, this algorithm carries the model's own
diagnostics forward: the Area of Applicability stored with the model marks the
cells where the prediction is an extrapolation, and the forest spread gives a
per-cell uncertainty. A map applied to a *new* area is exactly where those two
layers matter most.
"""

import re
import sys
if sys.stderr is None:
    import io
    sys.stderr = io.StringIO()

import pickle
import numpy as np
import pandas as pd
from typing import Dict, List, Optional

from qgis.core import (
    QgsProcessingAlgorithm,
    QgsProcessingParameterFile,
    QgsProcessingParameterRasterLayer,
    QgsProcessingParameterMultipleLayers,
    QgsProcessingParameterRasterDestination,
    QgsProcessingParameterEnum,
    QgsProcessingParameterNumber,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterFeatureSink,
    QgsProcessing,
    QgsProcessingException,
    QgsProcessingMultiStepFeedback,
    QgsFeature, QgsGeometry, QgsPointXY,
    QgsFields, QgsField, QgsWkbTypes,
    QgsCoordinateReferenceSystem,
)

from ..utils.raster_utils import (
    save_raster, resolve_raster_source, load_raster_stack, RASTER_PARAMS
)
from ..utils import diagnostics as diag

try:                                    # QGIS 3.38+ / Qt6
    from qgis.PyQt.QtCore import QMetaType
    _FIELD_INT = QMetaType.Type.Int
    _FIELD_DOUBLE = QMetaType.Type.Double
except (ImportError, AttributeError):   # older QGIS / Qt5
    from qgis.PyQt.QtCore import QVariant
    _FIELD_INT = QVariant.Int
    _FIELD_DOUBLE = QVariant.Double

POINT_WARN_THRESHOLD = 200_000


def _safe_name(name: str) -> str:
    cleaned = re.sub(r'[^0-9a-zA-Z]+', '_', str(name)).strip('_').lower()
    return cleaned or 'layer'


class SimilarAreasPredictionAlgorithm(QgsProcessingAlgorithm):
    """Predict Areas with Similar Ecosystem Service Use Intensity."""

    MODEL_FILE            = 'MODEL_FILE'
    TEMPERATURE_RASTER    = 'TEMPERATURE_RASTER'
    PRECIPITATION_RASTER  = 'PRECIPITATION_RASTER'
    WIND_RASTER           = 'WIND_RASTER'
    ELEVATION_RASTER      = 'ELEVATION_RASTER'
    SLOPE_RASTER          = 'SLOPE_RASTER'
    ASPECT_RASTER         = 'ASPECT_RASTER'
    LAND_RASTER           = 'LAND_RASTER'
    WATER_DISTANCE_RASTER = 'WATER_DISTANCE_RASTER'
    GHM_RASTER            = 'GHM_RASTER'
    NDVI_RASTER           = 'NDVI_RASTER'
    EXTRA_RASTERS         = 'EXTRA_RASTERS'

    THRESHOLD_METHOD    = 'THRESHOLD_METHOD'
    THRESHOLD_VALUE     = 'THRESHOLD_VALUE'
    TOP_PERCENT         = 'TOP_PERCENT'
    RESTRICT_TO_AOA     = 'RESTRICT_TO_AOA'
    OUTPUT_RASTER       = 'OUTPUT_RASTER'
    OUTPUT_UNCERTAINTY  = 'OUTPUT_UNCERTAINTY'
    OUTPUT_AOA          = 'OUTPUT_AOA'
    OUTPUT_POINTS       = 'OUTPUT_POINTS'

    _RASTER_PARAMS = list(RASTER_PARAMS.items())

    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterFile(
            self.MODEL_FILE, 'Trained Model File (.pkl)',
            behavior=QgsProcessingParameterFile.Behavior.File,
            fileFilter='Pickle files (*.pkl)'
        ))

        for name, param_const in self._RASTER_PARAMS:
            self.addParameter(QgsProcessingParameterRasterLayer(
                param_const, f'{name.replace("_", " ").title()} Raster Layer', optional=True
            ))
        self.addParameter(QgsProcessingParameterMultipleLayers(
            self.EXTRA_RASTERS,
            'Additional Covariate Rasters (must match the layer names used in training)',
            layerType=QgsProcessing.TypeRaster, optional=True
        ))

        self.addParameter(QgsProcessingParameterEnum(
            self.THRESHOLD_METHOD, 'Similar Area Selection Method',
            options=['Manual Threshold', 'Top Percentile', 'Above Standard Deviation'],
            defaultValue=1
        ))
        self.addParameter(QgsProcessingParameterNumber(
            self.THRESHOLD_VALUE, 'Manual Threshold Value',
            type=QgsProcessingParameterNumber.Double, defaultValue=50, optional=True
        ))
        self.addParameter(QgsProcessingParameterNumber(
            self.TOP_PERCENT, 'Top Percent Slice',
            type=QgsProcessingParameterNumber.Double,
            defaultValue=10, minValue=1, maxValue=50
        ))
        self.addParameter(QgsProcessingParameterBoolean(
            self.RESTRICT_TO_AOA,
            'Restrict results to the Area of Applicability (recommended)',
            defaultValue=True
        ))

        self.addParameter(QgsProcessingParameterRasterDestination(
            self.OUTPUT_RASTER, 'Prediction Map'
        ))
        self.addParameter(QgsProcessingParameterRasterDestination(
            self.OUTPUT_UNCERTAINTY, 'Prediction Uncertainty Map (forest spread)',
            optional=True, createByDefault=False
        ))
        self.addParameter(QgsProcessingParameterRasterDestination(
            self.OUTPUT_AOA, 'Area of Applicability Mask (1 = inside)',
            optional=True, createByDefault=False
        ))
        self.addParameter(QgsProcessingParameterFeatureSink(
            self.OUTPUT_POINTS, 'Similar Areas (Points)',
            type=QgsProcessing.TypeVectorPoint, optional=True, createByDefault=False
        ))

    # ---------------------------------------------------------------------- #

    def processAlgorithm(self, parameters, context, feedback):
        model_file       = self.parameterAsFile(parameters, self.MODEL_FILE, context)
        threshold_method = self.parameterAsEnum(parameters, self.THRESHOLD_METHOD, context)
        threshold_value  = self.parameterAsDouble(parameters, self.THRESHOLD_VALUE, context)
        top_percent      = self.parameterAsDouble(parameters, self.TOP_PERCENT, context)
        restrict_aoa     = self.parameterAsBool(parameters, self.RESTRICT_TO_AOA, context)
        output_raster    = self.parameterAsOutputLayer(parameters, self.OUTPUT_RASTER, context)
        output_unc       = self.parameterAsOutputLayer(parameters, self.OUTPUT_UNCERTAINTY, context)
        output_aoa       = self.parameterAsOutputLayer(parameters, self.OUTPUT_AOA, context)
        want_points      = bool(parameters.get(self.OUTPUT_POINTS))
        want_unc         = bool(parameters.get(self.OUTPUT_UNCERTAINTY)) and bool(output_unc)
        want_aoa         = bool(parameters.get(self.OUTPUT_AOA)) and bool(output_aoa)

        feedback = QgsProcessingMultiStepFeedback(4, feedback)

        # -------------------------------------------------------- 1. model --
        feedback.setCurrentStep(0)
        feedback.pushInfo('Loading trained model...')
        try:
            with open(model_file, 'rb') as f:
                model_data = pickle.load(f)
        except Exception as e:
            raise QgsProcessingException(f'Cannot load model: {e}')

        missing_keys = [k for k in ('model', 'scaler', 'feature_columns')
                        if k not in model_data]
        if missing_keys:
            raise QgsProcessingException(
                f'The .pkl file is missing {", ".join(missing_keys)}. '
                f'It does not look like an EcoMap model file.')

        model = model_data['model']
        scaler = model_data['scaler']
        feature_columns: List[str] = list(model_data['feature_columns'])
        categorical_features: List[str] = list(model_data.get('categorical_features', []))
        aoa_model = model_data.get('aoa')

        feedback.pushInfo(f'  Model        : {model_data.get("model_name", "Unknown")}')
        feedback.pushInfo(f'  Plugin       : v{model_data.get("plugin_version", "1.x")}')
        feedback.pushInfo(f'  Target       : {model_data.get("target_field") or model_data.get("target_concept", "?")}')
        feedback.pushInfo(f'  Features     : {len(feature_columns)}')
        if model_data.get('selection_metric'):
            feedback.pushInfo(f'  Selected on  : {model_data["selection_metric"]}')
        cv = model_data.get('spatial_cv')
        if cv:
            feedback.pushInfo(f'  Spatial CV R2: {cv["r2_mean"]:.3f} +/- {cv["r2_std"]:.3f}')
        res = model_data.get('residual_morans_i')
        if res and res.get('ok'):
            feedback.pushInfo(
                f"  Residual Moran's I: {res['i']:+.3f} (p={res['p_value']:.3g})")
        if aoa_model:
            feedback.pushInfo(f'  AOA threshold: DI <= {aoa_model["threshold"]:.3f}')
        else:
            feedback.pushWarning(
                '  This model carries no Area of Applicability reference (trained with an '
                'older version). Extrapolation cannot be flagged.')

        known_names = [n for n, _ in self._RASTER_PARAMS]
        base_features = list(model_data.get('base_features') or [])
        if not base_features:
            base_features = [n for n in known_names
                             if any(c == n or c.startswith(n + '_') for c in feature_columns)]

        # -------------------------------------------------------- 2. inputs --
        feedback.setCurrentStep(1)
        feedback.pushInfo('Loading raster layers...')

        param_by_name = dict(self._RASTER_PARAMS)
        supplied_extra = {}
        try:
            for layer in (self.parameterAsLayerList(parameters, self.EXTRA_RASTERS, context) or []):
                layer = resolve_raster_source(layer)
                if layer is not None:
                    supplied_extra['x_' + _safe_name(layer.name())] = layer
        except Exception:
            pass

        layers: Dict[str, object] = {}
        missing: List[str] = []
        for name in base_features:
            if name in param_by_name:
                layer = resolve_raster_source(
                    parameters.get(param_by_name[name]) or
                    self.parameterAsRasterLayer(parameters, param_by_name[name], context))
            else:
                layer = supplied_extra.get(name)
            if layer is None:
                missing.append(name)
            else:
                layers[name] = layer

        if missing:
            extra_hint = ''
            if any(n.startswith('x_') for n in missing):
                extra_hint = (' Additional covariates are matched by layer name: a layer named '
                              '"Roads dist" becomes "x_roads_dist".')
                if supplied_extra:
                    extra_hint += ' Supplied: ' + ', '.join(sorted(supplied_extra)) + '.'
            raise QgsProcessingException(
                'The model was trained with these variables, but no raster was supplied for: '
                + ', '.join(missing)
                + '. All variables used in training must be provided for prediction.'
                + extra_hint)

        try:
            loaded = load_raster_stack(layers, base_features, feedback=feedback)
        except ValueError as e:
            raise QgsProcessingException(
                str(e) + ' All input rasters must share one grid '
                         '(same CRS, extent, cell size); use Raster > Align Rasters.')

        info = loaded['info']
        stack = loaded['stack']
        base_names = loaded['base_names']

        # ------------------------------------------------------ 3. predict --
        feedback.setCurrentStep(2)
        feedback.pushInfo('Computing predictions...')

        x_size, y_size = info['x_size'], info['y_size']
        prediction = np.full((y_size, x_size), -9999, dtype=np.float32)
        uncertainty = np.full((y_size, x_size), -9999, dtype=np.float32) if want_unc else None
        aoa = np.full((y_size, x_size), -9999, dtype=np.float32) if (aoa_model is not None) else None

        if want_unc and not diag.supports_tree_uncertainty(model):
            feedback.pushWarning('  Model is not a forest; no uncertainty surface available.')
            uncertainty = None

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
            elif list(df_row.columns) != feature_columns:
                raise QgsProcessingException(
                    f'Feature mismatch: the model expects {feature_columns} but the '
                    f'supplied rasters provide {list(df_row.columns)}.')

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

        if feedback.isCanceled():
            raise QgsProcessingException('Cancelled by user.')
        if n_predicted == 0:
            raise QgsProcessingException(
                'No pixel could be predicted: every cell has a NoData value in at least '
                'one input raster. Check the NoData masks and the extent overlap.')

        data_mask = prediction != -9999
        valid_preds = prediction[data_mask]
        feedback.pushInfo(
            f'Prediction stats: min={valid_preds.min():.2f}, max={valid_preds.max():.2f}, '
            f'mean={valid_preds.mean():.2f} ({n_predicted} of {y_size * x_size} cells)')

        aoa_mask = None
        if aoa is not None:
            aoa_mask = aoa == 1.0
            share = inside_count / n_predicted if n_predicted else 0.0
            feedback.pushInfo(f'Area of Applicability: {share:.0%} of predicted cells inside.')
            if share < 0.5:
                feedback.pushWarning(
                    '  More than half of this extent is outside the area of applicability. '
                    'The model was not trained on conditions like these; those cells are '
                    'extrapolations and should not be interpreted.')

        # --------------------------------------------------------- 4. save --
        feedback.setCurrentStep(3)
        save_raster(output_raster, prediction, info['gt'], info['proj'],
                    description=f'Ecosystem Service Use Intensity '
                                f'({model_data.get("target_concept", "actual_use")})')
        if uncertainty is not None and want_unc:
            save_raster(output_unc, uncertainty, info['gt'], info['proj'],
                        description='Prediction uncertainty (SD of forest trees)')
            feedback.pushInfo(f'Uncertainty map saved: {output_unc}')
        if aoa is not None and want_aoa:
            save_raster(output_aoa, aoa, info['gt'], info['proj'],
                        description='Area of Applicability (1 = inside, 0 = extrapolation)')
            feedback.pushInfo(f'Area of Applicability map saved: {output_aoa}')

        dest_id = None
        if want_points:
            selectable = data_mask.copy()
            if restrict_aoa and aoa_mask is not None:
                selectable &= aoa_mask
                feedback.pushInfo('  Point selection restricted to the area of applicability.')
            pool = prediction[selectable]
            if pool.size == 0:
                raise QgsProcessingException(
                    'No cell is available for point extraction. Disable the area-of-'
                    'applicability restriction, or check the inputs.')

            if threshold_method == 0:
                threshold = threshold_value
            elif threshold_method == 1:
                threshold = float(np.percentile(pool, 100 - top_percent))
            else:
                threshold = float(pool.mean() + pool.std())

            feedback.pushInfo(f'Threshold: {threshold:.2f}')
            ys, xs = np.where(selectable & (prediction > threshold))
            feedback.pushInfo(f'{len(ys)} high-potential pixels found.')
            if len(ys) > POINT_WARN_THRESHOLD:
                feedback.pushWarning(
                    f'  {len(ys)} point features will be created; consider a stricter '
                    f'threshold or use the prediction raster directly.')

            fields = QgsFields()
            fields.append(QgsField('id', _FIELD_INT))
            fields.append(QgsField('intensity', _FIELD_DOUBLE))
            fields.append(QgsField('uncertainty', _FIELD_DOUBLE))
            fields.append(QgsField('in_aoa', _FIELD_INT))
            fields.append(QgsField('x', _FIELD_DOUBLE))
            fields.append(QgsField('y', _FIELD_DOUBLE))

            crs = QgsCoordinateReferenceSystem()
            if info['proj']:
                crs = QgsCoordinateReferenceSystem.fromWkt(info['proj'])

            (sink, dest_id) = self.parameterAsSink(
                parameters, self.OUTPUT_POINTS, context, fields, QgsWkbTypes.Point, crs)
            if sink is None:
                raise QgsProcessingException('Could not create the output point layer.')

            gt = info['gt']
            for idx, (yi, xi) in enumerate(zip(ys, xs)):
                if idx % 1000 == 0:
                    if feedback.isCanceled():
                        break
                    feedback.setProgress(int(idx / max(len(ys), 1) * 100))
                gx = gt[0] + (xi + 0.5) * gt[1] + (yi + 0.5) * gt[2]
                gy = gt[3] + (xi + 0.5) * gt[4] + (yi + 0.5) * gt[5]
                feat = QgsFeature(fields)
                feat.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(gx, gy)))
                feat.setAttributes([
                    idx + 1,
                    float(prediction[yi, xi]),
                    float(uncertainty[yi, xi]) if uncertainty is not None else None,
                    int(aoa[yi, xi]) if aoa is not None else None,
                    gx, gy,
                ])
                sink.addFeature(feat)

        feedback.pushInfo('Processing complete!')
        return {
            self.OUTPUT_RASTER: output_raster,
            self.OUTPUT_UNCERTAINTY: output_unc if (want_unc and uncertainty is not None) else None,
            self.OUTPUT_AOA: output_aoa if (want_aoa and aoa is not None) else None,
            self.OUTPUT_POINTS: dest_id,
        }

    def name(self):        return 'similar_areas_prediction'
    def displayName(self): return 'Predict Similar Areas'
    def group(self):       return 'Prediction'
    def groupId(self):     return 'prediction'
    def createInstance(self): return SimilarAreasPredictionAlgorithm()

    def shortHelpString(self):
        return """
        <p><b>Predict Similar Areas</b></p>
        <p>Applies a model trained with <i>Ecosystem Service Use Intensity Analysis</i>
        to a new extent.</p>
        <p>Every variable used during training must be supplied again, on a single
        shared grid. Additional covariates are matched by layer name: a layer called
        "Roads dist" is looked up as <code>x_roads_dist</code>.</p>
        <p>Transferring a model to a new area is where extrapolation is most likely,
        so the <b>Area of Applicability</b> mask carried inside the model is applied
        here by default: cells whose conditions are unlike anything in the training
        data are excluded from the point selection and flagged in the mask raster
        (Meyer &amp; Pebesma, 2021).</p>
        <p>Model provenance - spatial CV score, selection metric, residual Moran's I,
        target definition - is printed at run time.</p>
        """
