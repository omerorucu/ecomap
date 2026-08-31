"""
Recreational Activity Density Analysis Algorithm
=================================================
Kernel Density Estimation (KDE) and relative hotspot mapping.

Design notes:
  1. Shared raster_utils module (DRY principle)
  2. Conceptual clarity: KDE -> Actual Use / Pressure (Villamagna 2013)
  3. Output grid is sampled at pixel centres so it matches its own geotransform
  4. KDE is evaluated in chunks so large rasters stay cancellable

References
----------
Silverman, B.W. (1986). Density Estimation for Statistics and Data Analysis.
    Chapman & Hall, London.
Scott, D.W. (1992). Multivariate Density Estimation. Wiley, New York.
"""

import sys
if sys.stderr is None:
    import io
    sys.stderr = io.StringIO()

import numpy as np
import pandas as pd
from typing import Optional

from qgis.core import (
    QgsProcessingAlgorithm,
    QgsProcessingParameterFile,
    QgsProcessingParameterRasterLayer,
    QgsProcessingParameterRasterDestination,
    QgsProcessingParameterEnum,
    QgsProcessingParameterNumber,
    QgsProcessingParameterString,
    QgsProcessingException,
    QgsProcessingMultiStepFeedback,
)

try:
    from scipy.stats import gaussian_kde
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

from ..utils.raster_utils import save_raster, get_raster_info, resolve_raster_source
from ..utils.es_framework import get_activity_mapping, describe_activity_matching

# Rows evaluated per KDE call; keeps memory bounded and progress responsive.
KDE_CHUNK_ROWS = 32
# Guard against accidentally requesting an enormous output grid.
MAX_OUTPUT_CELLS = 200_000_000


class DensityAnalysisAlgorithm(QgsProcessingAlgorithm):
    """
    Recreational Activity Use Intensity Analysis (KDE).

    Conceptual note: This output corresponds to the 'Actual Use / Flow' or
    'Pressure' component in the Villamagna et al. (2013) framework;
    it must not be confused with biophysical potential (Supply/Capacity).
    """

    INPUT_CSV        = 'INPUT_CSV'
    X_FIELD          = 'X_FIELD'
    Y_FIELD          = 'Y_FIELD'
    ACTIVITY_FIELD   = 'ACTIVITY_FIELD'
    WEIGHT_METHOD    = 'WEIGHT_METHOD'
    REFERENCE_RASTER = 'REFERENCE_RASTER'
    BANDWIDTH_METHOD = 'BANDWIDTH_METHOD'
    BANDWIDTH_VALUE  = 'BANDWIDTH_VALUE'
    CELL_SIZE        = 'CELL_SIZE'
    OUTPUT_DENSITY   = 'OUTPUT_DENSITY'
    OUTPUT_HOTSPOT   = 'OUTPUT_HOTSPOT'

    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterFile(
            self.INPUT_CSV, 'Survey Data CSV File',
            behavior=QgsProcessingParameterFile.Behavior.File, fileFilter='CSV files (*.csv)'
        ))
        self.addParameter(QgsProcessingParameterString(
            self.X_FIELD, 'X Coordinate Field Name', defaultValue='X'
        ))
        self.addParameter(QgsProcessingParameterString(
            self.Y_FIELD, 'Y Coordinate Field Name', defaultValue='Y'
        ))
        self.addParameter(QgsProcessingParameterString(
            self.ACTIVITY_FIELD, 'Activity Type Field Name (used only when weighting)',
            defaultValue='activity', optional=True
        ))
        self.addParameter(QgsProcessingParameterEnum(
            self.WEIGHT_METHOD, 'Point Weighting',
            options=['Unweighted (point count)',
                     'CICES intensity weighted (needs activity field)'],
            defaultValue=0
        ))
        self.addParameter(QgsProcessingParameterRasterLayer(
            self.REFERENCE_RASTER,
            'Reference Raster Layer (for resolution and extent)'
        ))
        self.addParameter(QgsProcessingParameterEnum(
            self.BANDWIDTH_METHOD, 'Bandwidth Calculation Method',
            options=['Automatic (Scott)', 'Automatic (Silverman)', 'Manual'],
            defaultValue=0
        ))
        self.addParameter(QgsProcessingParameterNumber(
            self.BANDWIDTH_VALUE, 'Manual Bandwidth Value (map units)',
            type=QgsProcessingParameterNumber.Double,
            defaultValue=1000, minValue=10, optional=True
        ))
        self.addParameter(QgsProcessingParameterNumber(
            self.CELL_SIZE, 'Cell Size (map units, 0 = same as reference raster)',
            type=QgsProcessingParameterNumber.Double,
            defaultValue=0, minValue=0
        ))
        self.addParameter(QgsProcessingParameterRasterDestination(
            self.OUTPUT_DENSITY, 'Density Map (Actual Use Intensity)'
        ))
        self.addParameter(QgsProcessingParameterRasterDestination(
            self.OUTPUT_HOTSPOT, 'Relative Hotspot Map (Z-score)', optional=True,
            createByDefault=False
        ))

    def processAlgorithm(self, parameters, context, feedback):
        if not SCIPY_AVAILABLE:
            raise QgsProcessingException(
                'scipy not found. Install: pip install scipy'
            )

        csv_file         = self.parameterAsFile(parameters, self.INPUT_CSV, context)
        x_field          = self.parameterAsString(parameters, self.X_FIELD, context)
        y_field          = self.parameterAsString(parameters, self.Y_FIELD, context)
        activity_field   = self.parameterAsString(parameters, self.ACTIVITY_FIELD, context)
        weight_method    = self.parameterAsEnum(parameters, self.WEIGHT_METHOD, context)
        reference_raster = resolve_raster_source(
            parameters.get(self.REFERENCE_RASTER) or
            self.parameterAsRasterLayer(parameters, self.REFERENCE_RASTER, context)
        )
        bandwidth_method = self.parameterAsEnum(parameters, self.BANDWIDTH_METHOD, context)
        bandwidth_value  = self.parameterAsDouble(parameters, self.BANDWIDTH_VALUE, context)
        cell_size_param  = self.parameterAsDouble(parameters, self.CELL_SIZE, context)
        output_density   = self.parameterAsOutputLayer(parameters, self.OUTPUT_DENSITY, context)
        output_hotspot   = self.parameterAsOutputLayer(parameters, self.OUTPUT_HOTSPOT, context)

        if reference_raster is None:
            raise QgsProcessingException('A reference raster layer is required.')

        feedback = QgsProcessingMultiStepFeedback(4, feedback)

        # ------------------------------------------------------------------ #
        # 1. Read CSV
        # ------------------------------------------------------------------ #
        feedback.setCurrentStep(0)
        feedback.pushInfo('Reading CSV file...')
        try:
            df = pd.read_csv(csv_file)
        except Exception as e:
            raise QgsProcessingException(f'Cannot read CSV: {e}')

        for field in (x_field, y_field):
            if field not in df.columns:
                raise QgsProcessingException(
                    f'Required field not found: {field}. '
                    f'Available columns: {", ".join(map(str, df.columns))}'
                )

        df[x_field] = pd.to_numeric(df[x_field], errors='coerce')
        df[y_field] = pd.to_numeric(df[y_field], errors='coerce')
        df = df.dropna(subset=[x_field, y_field]).reset_index(drop=True)
        coords = df[[x_field, y_field]].values.astype(float)
        n = len(coords)
        feedback.pushInfo(f'Loaded {n} point records.')

        if n < 3:
            raise QgsProcessingException(
                f'Kernel density estimation needs at least 3 points (found {n}).'
            )

        # Optional CICES intensity weighting
        weights = None
        if weight_method == 1:
            if not activity_field or activity_field not in df.columns:
                raise QgsProcessingException(
                    'CICES intensity weighting requires a valid activity field; '
                    f'"{activity_field}" is not a column of the CSV.'
                )
            match_info = describe_activity_matching(df, activity_field)
            if match_info['unmatched']:
                feedback.pushWarning(
                    '  Unmatched activity labels (weight 1.0): '
                    + ', '.join(match_info['unmatched'][:15])
                )
            weights = np.array([
                (get_activity_mapping(str(a)).intensity_weight
                 if get_activity_mapping(str(a)) else 1.0)
                for a in df[activity_field]
            ], dtype=float)
            feedback.pushInfo(
                f'  CICES weighting active (mean weight {weights.mean():.2f}).'
            )

        # ------------------------------------------------------------------ #
        # 2. Output grid
        # ------------------------------------------------------------------ #
        feedback.setCurrentStep(1)
        info = get_raster_info(reference_raster)
        cell_size = info['cell_size'] if cell_size_param == 0 else cell_size_param
        if cell_size <= 0:
            raise QgsProcessingException('Cell size must be greater than zero.')

        x_min, y_max = info['x_min'], info['y_max']
        x_max, y_min = info['x_max'], info['y_min']
        x_size = max(1, int(round((x_max - x_min) / cell_size)))
        y_size = max(1, int(round((y_max - y_min) / cell_size)))
        if x_size * y_size > MAX_OUTPUT_CELLS:
            raise QgsProcessingException(
                f'Requested output grid is {x_size} x {y_size} cells. '
                f'Increase the cell size.'
            )
        feedback.pushInfo(f'Output grid: {x_size} x {y_size}, cell size: {cell_size:.1f}')

        # Sample at pixel CENTRES so the values line up with the geotransform that
        # is written below. Sampling with linspace() over the full extent produced a
        # spacing of extent/(size-1) while the geotransform claimed `cell_size`,
        # shifting the surface by up to a full pixel at the far edge.
        gt = (x_min, cell_size, 0.0, y_max, 0.0, -cell_size)
        x_grid = x_min + (np.arange(x_size) + 0.5) * cell_size
        y_grid = y_max - (np.arange(y_size) + 0.5) * cell_size

        # ------------------------------------------------------------------ #
        # 3. KDE
        # ------------------------------------------------------------------ #
        feedback.setCurrentStep(2)
        feedback.pushInfo('Computing Kernel Density Estimation...')

        std_x = float(np.std(coords[:, 0]))
        std_y = float(np.std(coords[:, 1]))
        mean_std = float(np.mean([std_x, std_y]))
        if mean_std <= 0:
            raise QgsProcessingException(
                'All survey points share the same location; density cannot be estimated.'
            )

        d = 2  # bivariate point pattern
        if bandwidth_method == 2:
            bw = bandwidth_value
            method_name = 'Manual'
        elif bandwidth_method == 0:   # Scott (1992)
            bw = n ** (-1. / (d + 4)) * mean_std
            method_name = 'Scott'
        else:                          # Silverman (1986)
            # d-dimensional Silverman factor: (n*(d+2)/4)^(-1/(d+4)).
            # The previous code used the 1-D constant (3/4), overestimating the
            # bandwidth by ~5% for a bivariate pattern.
            bw = (n * (d + 2) / 4.) ** (-1. / (d + 4)) * mean_std
            method_name = 'Silverman'

        if bw <= 0:
            raise QgsProcessingException('Computed bandwidth is not positive.')

        factor = bw / mean_std
        feedback.pushInfo(f'Bandwidth: {bw:.2f} map units ({method_name})')
        feedback.pushInfo(
            f'  Effective kernel width: {factor * std_x:.1f} (X) / '
            f'{factor * std_y:.1f} (Y) - scipy scales the kernel by the data '
            f'covariance, so it is anisotropic when the point cloud is.'
        )
        if bandwidth_method in (0, 1):
            feedback.pushInfo(
                '  Note: for bivariate data the Scott and Silverman factors coincide.'
            )
        feedback.pushInfo('Reference: Silverman (1986); Scott (1992)')

        density = self._evaluate_kde(
            coords, weights, factor, x_grid, y_grid, bw, feedback
        )
        if density is None:
            raise QgsProcessingException('Cancelled by user.')

        d_max = float(np.nanmax(density))
        if not np.isfinite(d_max) or d_max <= 0:
            raise QgsProcessingException(
                'Kernel density estimation produced no positive values; '
                'check the bandwidth and the survey coordinates.'
            )
        density = density / d_max * 1000.0   # normalise to 0-1000

        # ------------------------------------------------------------------ #
        # 4. Save
        # ------------------------------------------------------------------ #
        feedback.setCurrentStep(3)
        save_raster(
            output_density, density, gt, info['proj'],
            description='Recreational Activity Density (Actual Use Intensity)'
        )
        feedback.pushInfo(f'Density map saved: {output_density}')

        if output_hotspot:
            mean_d = float(density.mean())
            std_d = float(density.std())
            z_scores = ((density - mean_d) / std_d) if std_d > 0 else np.zeros_like(density)
            save_raster(
                output_hotspot, z_scores, gt, info['proj'],
                description='Relative density Z-score (descriptive, not a significance test)'
            )
            feedback.pushInfo(
                f'Hotspot map saved (Z min={z_scores.min():.2f}, max={z_scores.max():.2f})'
            )
            feedback.pushInfo(
                '  Z-scores describe relative density only; they are not a test of '
                'statistical significance (see Getis-Ord Gi* for that).'
            )

        feedback.pushInfo('Processing complete!')

        return {
            self.OUTPUT_DENSITY: output_density,
            self.OUTPUT_HOTSPOT: output_hotspot if output_hotspot else None,
        }

    # ---------------------------------------------------------------------- #

    def _evaluate_kde(self, coords, weights, factor, x_grid, y_grid, bandwidth, feedback):
        """
        Evaluate the KDE surface in row chunks.

        Returns None when the user cancels. Falls back to a direct (vectorised)
        Gaussian sum if scipy's gaussian_kde cannot be constructed, e.g. for a
        singular covariance matrix (all points on one line).
        """
        y_size = len(y_grid)
        x_size = len(x_grid)
        density = np.zeros((y_size, x_size), dtype=np.float64)

        kde = None
        try:
            kwargs = {'bw_method': factor}
            if weights is not None:
                kwargs['weights'] = weights
            kde = gaussian_kde(coords.T, **kwargs)
        except Exception as e:
            feedback.pushWarning(
                f'Gaussian KDE could not be built ({e}); using a direct Gaussian sum.'
            )

        xx_row = np.repeat(x_grid[None, :], min(KDE_CHUNK_ROWS, y_size), axis=0)

        for start in range(0, y_size, KDE_CHUNK_ROWS):
            if feedback.isCanceled():
                return None
            stop = min(start + KDE_CHUNK_ROWS, y_size)
            rows = stop - start
            xx = xx_row[:rows] if rows == xx_row.shape[0] else np.repeat(x_grid[None, :], rows, axis=0)
            yy = np.repeat(y_grid[start:stop][:, None], x_size, axis=1)

            if kde is not None:
                block = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(rows, x_size)
            else:
                block = self._direct_density(coords, weights, xx, yy, bandwidth)

            density[start:stop, :] = block
            feedback.setProgress(int(stop / y_size * 100))

        return density

    @staticmethod
    def _direct_density(coords, weights, xx, yy, bandwidth):
        """
        Vectorised isotropic Gaussian sum fallback.

        The previous implementation looped over every pixel in pure Python, which
        made the fallback path effectively unusable on real rasters.
        """
        if weights is None:
            weights = np.ones(len(coords), dtype=float)
        pts = np.column_stack([xx.ravel(), yy.ravel()])          # (m, 2)
        dx = pts[:, 0][:, None] - coords[:, 0][None, :]          # (m, n)
        dy = pts[:, 1][:, None] - coords[:, 1][None, :]
        d2 = dx * dx + dy * dy
        vals = np.exp(-0.5 * d2 / (bandwidth ** 2)) @ weights
        return vals.reshape(xx.shape)

    def name(self):        return 'density_analysis'
    def displayName(self): return 'Density Analysis (Use Intensity)'
    def group(self):       return 'Analysis'
    def groupId(self):     return 'analysis'
    def createInstance(self): return DensityAnalysisAlgorithm()

    def shortHelpString(self):
        return """
        <p><b>Density Analysis (Use Intensity)</b></p>

        <p>Computes spatial density of recreational activities using
        <b>Kernel Density Estimation (KDE)</b>. Output represents
        <i>Actual Use / Pressure</i> (Villamagna et al., 2013) -
        not biophysical supply.</p>

        <p>Bandwidth options: Scott (1992), Silverman (1986), or manual. For a
        bivariate point pattern the two automatic rules give the same factor.
        Points can optionally be weighted by their CICES intensity weight.</p>

        <p>The hotspot layer is a <b>Z-score of the density surface</b>: a
        descriptive measure of relative intensity. It is <i>not</i> a test of
        statistical significance - use Getis-Ord Gi* if you need one.</p>
        """
