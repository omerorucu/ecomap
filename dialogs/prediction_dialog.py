"""
Similar Areas Prediction — Two-Column Dialog
"""

from qgis.PyQt.QtWidgets import (
    QGridLayout, QComboBox, QDoubleSpinBox, QWidget, QMessageBox, QCheckBox
)
from qgis.PyQt.QtCore import Qt, QCoreApplication
from qgis.core import QgsMapLayerProxyModel
from qgis import processing

from .base_algorithm_dialog import (
    BaseAlgorithmDialog, LayerCheckList, make_layer_combo, make_file_picker,
    make_save_picker, make_label,
    _combo_style, _spin_style, _checkbox_style, ACCENT_COLOR
)


class PredictionDialog(BaseAlgorithmDialog):

    def __init__(self, parent=None):
        super().__init__(
            parent,
            title=QCoreApplication.translate(
                'EcoMapDialog', 'Predict Similar Areas'
            )
        )

    def _build_content(self):
        cl = self._content_layout
        cl.addWidget(self._build_model_group())
        cl.addWidget(self._build_raster_group())
        cl.addWidget(self._build_covariate_group())
        cl.addWidget(self._build_threshold_group())
        cl.addWidget(self._build_output_group())

    def _build_covariate_group(self):
        grid = QGridLayout()
        grid.setSpacing(8)
        note = make_label(self.tr(
            "If the model was trained with additional covariates, tick the matching "
            "layers here. They are matched by layer name."
        ))
        note.setStyleSheet("color:#777; font-size:9px; font-style:italic;")
        grid.addWidget(note, 0, 0)
        self._covariates = LayerCheckList()
        grid.addWidget(self._covariates, 1, 0)
        return self._make_group(self.tr("Additional Covariates"), grid)

    # ---- 1. Model ----------------------------------------------- #

    def _build_model_group(self):
        grid = QGridLayout()
        grid.setSpacing(10)
        grid.setColumnStretch(1, 4)

        grid.addWidget(make_label("Model File (.pkl)", bold=True), 0, 0)
        self._model_row, self._model_le = make_file_picker(
            "Trained model (.pkl)", "Pickle files (*.pkl)"
        )
        w = QWidget(); w.setLayout(self._model_row)
        grid.addWidget(w, 0, 1, 1, 4)

        note = make_label(self.tr(
            "The model is a .pkl file trained with 'Ecosystem Service Use Intensity "
            "Analysis'. Every raster variable used in training must be provided again, "
            "on one shared grid (same CRS, extent and cell size)."
        ))
        note.setStyleSheet("color:#777; font-size:9px; font-style:italic;")
        grid.addWidget(note, 1, 0, 1, 5)

        return self._make_group(self.tr("Trained Model"), grid)

    # ---- 2. Raster ---------------------------------------------- #

    def _build_raster_group(self):
        raster_defs = [
            ("Temperature",                  "temperature"),
            ("Precipitation",                    "precipitation"),
            ("Wind",                            "wind"),
            ("Elevation",                    "elevation"),
            ("Slope",                             "slope"),
            ("Aspect",                            "aspect"),
            ("Land Cover / Land Use", "land"),
            ("Water Proximity",           "water_distance"),
            ("Global Human Modification — gHM (0–1)",   "ghm"),
            ("NDVI",                         "ndvi"),
        ]
        self._raster_combos = {}

        grid = QGridLayout()
        grid.setSpacing(8)
        grid.setColumnStretch(0, 3)
        grid.setColumnStretch(1, 4)
        grid.setColumnMinimumWidth(2, 16)
        grid.setColumnStretch(3, 3)
        grid.setColumnStretch(4, 4)

        # Headers
        for col, txt in enumerate(["Layer", "Select", "", "Layer", "Select"]):
            h = make_label(txt, bold=True, color=ACCENT_COLOR)
            grid.addWidget(h, 0, col)

        left  = raster_defs[::2]
        right = raster_defs[1::2]

        for r, (l_def, r_def) in enumerate(
            zip(left, right + [None] * max(0, len(left) - len(right))),
            start=1
        ):
            lbl_l = make_label(l_def[0])
            lbl_l.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            combo_l = make_layer_combo(QgsMapLayerProxyModel.Filter.RasterLayer)
            self._raster_combos[l_def[1]] = combo_l
            grid.addWidget(lbl_l,   r, 0)
            grid.addWidget(combo_l, r, 1)

            if r_def:
                lbl_r = make_label(r_def[0])
                lbl_r.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                combo_r = make_layer_combo(QgsMapLayerProxyModel.Filter.RasterLayer)
                self._raster_combos[r_def[1]] = combo_r
                grid.addWidget(lbl_r,   r, 3)
                grid.addWidget(combo_r, r, 4)

        return self._make_group(self.tr("Raster Layers"), grid)

    # ---- 3. Threshold ------------------------------------------------ #

    def _build_threshold_group(self):
        grid = QGridLayout()
        grid.setSpacing(10)
        grid.setColumnStretch(1, 2)
        grid.setColumnStretch(4, 2)
        grid.setColumnMinimumWidth(2, 20)

        grid.addWidget(make_label("Selection Method", bold=True), 0, 0)
        self._threshold_combo = QComboBox()
        self._threshold_combo.setStyleSheet(_combo_style())
        self._threshold_combo.addItems([
            "Manual Threshold Value",
            "Top % Percentile (recommended)",
            "Above Std. Deviation"
        ])
        self._threshold_combo.setCurrentIndex(1)
        grid.addWidget(self._threshold_combo, 0, 1)

        grid.addWidget(make_label("Value", bold=True), 0, 3)
        self._threshold_value = QDoubleSpinBox()
        self._threshold_value.setRange(0, 1e9)
        self._threshold_value.setValue(50)
        self._threshold_value.setStyleSheet(_spin_style())
        grid.addWidget(self._threshold_value, 0, 4)

        grid.addWidget(make_label("Top Percentile %", bold=True), 1, 0)
        self._top_percent = QDoubleSpinBox()
        self._top_percent.setRange(1, 50)
        self._top_percent.setValue(10)
        self._top_percent.setSuffix("  %")
        self._top_percent.setStyleSheet(_spin_style())
        grid.addWidget(self._top_percent, 1, 1)

        self._aoa_cb = QCheckBox(self.tr("Restrict results to the Area of Applicability"))
        self._aoa_cb.setChecked(True)
        self._aoa_cb.setStyleSheet(_checkbox_style())
        self._aoa_cb.setToolTip(self.tr(
            "Cells whose conditions are unlike anything in the training data are "
            "extrapolations and are excluded from the selection."
        ))
        grid.addWidget(self._aoa_cb, 1, 3, 1, 2)

        return self._make_group(self.tr("Similar Area Threshold"), grid)

    # ---- 4. Output ----------------------------------------------- #

    def _build_output_group(self):
        grid = QGridLayout()
        grid.setSpacing(10)
        grid.setColumnStretch(1, 3)
        grid.setColumnStretch(4, 3)
        grid.setColumnMinimumWidth(2, 20)

        grid.addWidget(make_label("Prediction Map (Raster)", bold=True), 0, 0)
        self._out_raster_row, self._out_raster_le = make_save_picker(
            "Prediction map...", "GeoTIFF (*.tif)"
        )
        w1 = QWidget(); w1.setLayout(self._out_raster_row)
        grid.addWidget(w1, 0, 1)

        grid.addWidget(make_label("Similar Areas (Points, optional)", bold=True), 0, 3)
        self._out_points_row, self._out_points_le = make_save_picker(
            "Point layer...", "GeoPackage (*.gpkg);;Shapefile (*.shp)"
        )
        w2 = QWidget(); w2.setLayout(self._out_points_row)
        grid.addWidget(w2, 0, 4)

        grid.addWidget(make_label(self.tr("Uncertainty Map"), bold=True), 1, 0)
        self._out_unc_row, self._out_unc_le = make_save_picker(
            self.tr("Forest spread (optional)..."), self.tr("GeoTIFF (*.tif)"))
        w3 = QWidget(); w3.setLayout(self._out_unc_row)
        grid.addWidget(w3, 1, 1)

        grid.addWidget(make_label(self.tr("Area of Applicability"), bold=True), 1, 3)
        self._out_aoa_row, self._out_aoa_le = make_save_picker(
            self.tr("Extrapolation mask (optional)..."), self.tr("GeoTIFF (*.tif)"))
        w4 = QWidget(); w4.setLayout(self._out_aoa_row)
        grid.addWidget(w4, 1, 4)

        return self._make_group(self.tr("Outputs"), grid)

    # ---- Run ----------------------------------------------- #

    def _on_run(self):
        model = self._model_le.text().strip()
        if not model:
            QMessageBox.warning(self, self.tr("Missing Input"),
                                self.tr("No model file selected."))
            return

        if not any(c.currentLayer() for c in self._raster_combos.values()):
            QMessageBox.warning(self, self.tr("Missing Input"),
                                self.tr("Select at least one raster layer."))
            return

        raster_param_map = {
            'temperature':    'TEMPERATURE_RASTER',
            'precipitation':  'PRECIPITATION_RASTER',
            'wind':           'WIND_RASTER',
            'elevation':      'ELEVATION_RASTER',
            'slope':          'SLOPE_RASTER',
            'aspect':         'ASPECT_RASTER',
            'land':           'LAND_RASTER',
            'water_distance': 'WATER_DISTANCE_RASTER',
            'ghm':            'GHM_RASTER',
            'ndvi':           'NDVI_RASTER',
        }

        params = {
            'MODEL_FILE':       model,
            'THRESHOLD_METHOD': self._threshold_combo.currentIndex(),
            'THRESHOLD_VALUE':  self._threshold_value.value(),
            'TOP_PERCENT':      self._top_percent.value(),
            'RESTRICT_TO_AOA':  self._aoa_cb.isChecked(),
        }
        extra = self._covariates.checked_layers()
        if extra:
            params['EXTRA_RASTERS'] = extra
        for combo_key, param_key in raster_param_map.items():
            layer = self._raster_combos[combo_key].currentLayer()
            if layer:
                params[param_key] = layer

        out_r = self._out_raster_le.text().strip()
        if out_r:
            params['OUTPUT_RASTER'] = out_r
        out_p = self._out_points_le.text().strip()
        if out_p:
            params['OUTPUT_POINTS'] = out_p
        out_unc = self._out_unc_le.text().strip()
        if out_unc:
            params['OUTPUT_UNCERTAINTY'] = out_unc
        out_aoa = self._out_aoa_le.text().strip()
        if out_aoa:
            params['OUTPUT_AOA'] = out_aoa

        self.accept()
        processing.execAlgorithmDialog(
            'ecomap:similar_areas_prediction', params
        )
