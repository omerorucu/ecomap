"""
Ecosystem Service Use Intensity Analysis — Two-Column Dialog
==============================================================
Raster layers, model parameters and outputs
displayed in two-column groups.
"""

from qgis.PyQt.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QGridLayout, QGroupBox,
    QLabel, QLineEdit, QComboBox, QCheckBox,
    QDoubleSpinBox, QSpinBox, QWidget, QSizePolicy, QMessageBox
)
from qgis.PyQt.QtCore import Qt, QCoreApplication
from qgis.core import QgsMapLayerProxyModel
from qgis import processing

from .base_algorithm_dialog import (
    BaseAlgorithmDialog, LayerCheckList, make_layer_combo, make_file_picker,
    make_save_picker, make_label, divider,
    _group_style, _combo_style, _spin_style,
    _line_edit_style, _checkbox_style,
    HEADER_COLOR, ACCENT_COLOR
)

# Canonical feature order, matching EcosystemPotentialAlgorithm._RASTER_PAIRS
RASTER_KEYS = [
    'temperature', 'precipitation', 'wind', 'elevation', 'slope',
    'aspect', 'land', 'water_distance', 'ghm', 'ndvi',
]


class PotentialAnalysisDialog(BaseAlgorithmDialog):
    """Ecosystem Service Use Intensity Analysis — custom two-column dialog."""

    def __init__(self, parent=None):
        super().__init__(
            parent,
            title=QCoreApplication.translate(
                'EcoMapDialog',
                'Ecosystem Service Use Intensity Analysis'
            )
        )

    # ------------------------------------------------------------------ #
    # Content construction
    # ------------------------------------------------------------------ #

    def _build_content(self):
        cl = self._content_layout
        cl.addWidget(self._build_input_group())
        cl.addWidget(self._build_raster_group())
        cl.addWidget(self._build_covariate_group())
        cl.addWidget(self._build_model_params_group())
        cl.addWidget(self._build_output_group())

    # ---- 1. Input group ---------------------------------------- #

    def _build_input_group(self):
        grid = QGridLayout()
        grid.setSpacing(10)
        grid.setColumnStretch(1, 2)
        grid.setColumnStretch(3, 2)

        # Left: CSV file (full width)
        grid.addWidget(make_label(self.tr("CSV File"), bold=True), 0, 0)
        self._csv_row, self._csv_le = make_file_picker(
            self.tr("Survey data (.csv)"), self.tr("CSV files (*.csv)")
        )
        csv_row_widget = QWidget()
        csv_row_widget.setLayout(self._csv_row)
        grid.addWidget(csv_row_widget, 0, 1, 1, 3)

        # X field | Y field
        grid.addWidget(make_label(self.tr("X Field Name"), bold=True), 1, 0)
        self._x_field = QLineEdit("X")
        self._x_field.setStyleSheet(_line_edit_style())
        grid.addWidget(self._x_field, 1, 1)

        grid.addWidget(make_label(self.tr("Y Field Name"), bold=True), 1, 2)
        self._y_field = QLineEdit("Y")
        self._y_field.setStyleSheet(_line_edit_style())
        grid.addWidget(self._y_field, 1, 3)

        # Activity field | Target concept
        grid.addWidget(make_label(self.tr("Activity Field Name"), bold=True), 2, 0)
        self._activity_field = QLineEdit("activity")
        self._activity_field.setStyleSheet(_line_edit_style())
        grid.addWidget(self._activity_field, 2, 1)

        grid.addWidget(make_label(self.tr("Target Variable"), bold=True), 2, 2)
        self._target_combo = QComboBox()
        self._target_combo.setStyleSheet(_combo_style())
        self._target_combo.addItems([
            self.tr("Actual Use (point count)"),
            self.tr("Weighted Use (CICES intensity weight)")
        ])
        self._target_combo.setCurrentIndex(1)
        grid.addWidget(self._target_combo, 2, 3)

        # Target neighbourhood radius — defines the response variable
        grid.addWidget(make_label(self.tr("Target Radius (map units)"), bold=True), 3, 0)
        self._target_radius = QDoubleSpinBox()
        self._target_radius.setRange(1.0, 1e7)
        self._target_radius.setDecimals(1)
        self._target_radius.setValue(1000.0)
        self._target_radius.setStyleSheet(_spin_style())
        grid.addWidget(self._target_radius, 3, 1)

        grid.addWidget(make_label(self.tr("Measured Response Field"), bold=True), 3, 2)
        self._target_field = QLineEdit("")
        self._target_field.setPlaceholderText(self.tr("optional — overrides the radius"))
        self._target_field.setStyleSheet(_line_edit_style())
        grid.addWidget(self._target_field, 3, 3)

        hint = make_label(self.tr(
            "Without a measured response the target is the number (or CICES-weighted sum) of "
            "survey points within the radius — a density of the sample itself, which partly "
            "encodes your sampling design. If you have counter readings or visit counts, name "
            "that column here instead."
        ))
        hint.setStyleSheet("color:#777; font-size:9px; font-style:italic;")
        grid.addWidget(hint, 4, 0, 1, 4)

        return self._make_group(self.tr("Input Data"), grid)

    # ---- 2b. Additional covariates ------------------------------ #

    def _build_covariate_group(self):
        grid = QGridLayout()
        grid.setSpacing(8)
        grid.setContentsMargins(4, 4, 4, 8)

        note = make_label(self.tr(
            "Recreational use is dominated by accessibility. Add distance-to-road, "
            "trailhead, parking or settlement rasters here — they must share the same "
            "grid as the layers above."
        ))
        note.setStyleSheet("color:#777; font-size:9px; font-style:italic;")
        grid.addWidget(note, 0, 0)

        self._covariates = LayerCheckList()
        grid.addWidget(self._covariates, 1, 0)

        return self._make_group(self.tr("Additional Covariates"), grid)

    # ---- 2. Raster group --------------------------------------- #

    def _build_raster_group(self):
        raster_defs = [
            (self.tr("Temperature"),                     False),
            (self.tr("Precipitation"),                   False),
            (self.tr("Wind"),                            False),
            (self.tr("Elevation"),                       False),
            (self.tr("Slope"),                           False),
            (self.tr("Aspect"),                          False),
            (self.tr("Land Cover / Land Use"),           True),
            (self.tr("Water Proximity"),                 False),
            (self.tr("Global Human Modification — gHM (0–1)"), False),
            (self.tr("NDVI"),                            False),
        ]

        self._raster_combos = {}
        self._raster_cat_cbs = {}

        rows = []
        for key, (label, cat_default) in zip(RASTER_KEYS, raster_defs):
            combo = make_layer_combo(QgsMapLayerProxyModel.Filter.RasterLayer)
            self._raster_combos[key] = combo

            cat_cb = QCheckBox(self.tr("Categorical"))
            cat_cb.setChecked(cat_default)
            cat_cb.setToolTip(self.tr(
                "One-hot encode this variable. Ignored when no layer is selected."
            ))
            cat_cb.setStyleSheet(_checkbox_style())
            self._raster_cat_cbs[key] = cat_cb

            rows.append((label, combo, cat_cb))

        grid = self._build_raster_grid(rows)
        return self._make_group(
            self.tr("Raster Layers  (Categorical = one-hot encoding)"), grid
        )

    def _build_raster_grid(self, rows):
        """
        rows: list of (label_str, layer_combo, cat_checkbox)
        → 6-column grid: label | combo | cb | label | combo | cb
        """
        grid = QGridLayout()
        grid.setSpacing(8)
        grid.setContentsMargins(4, 4, 4, 8)

        grid.setColumnStretch(0, 3)   # left label
        grid.setColumnStretch(1, 4)   # left combo
        grid.setColumnStretch(2, 1)   # left checkbox
        grid.setColumnStretch(3, 3)   # right label
        grid.setColumnStretch(4, 4)   # right combo
        grid.setColumnStretch(5, 1)   # right checkbox

        headers = [self.tr("Layer"), self.tr("Select"), self.tr("Cat."),
                   self.tr("Layer"), self.tr("Select"), self.tr("Cat.")]
        for col, txt in enumerate(headers):
            h = QLabel(txt)
            h.setStyleSheet(
                f"font-weight:bold; font-size:9px; color:{ACCENT_COLOR};"
            )
            h.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(h, 0, col)

        grid.addWidget(divider(), 1, 0, 1, 6)

        left = rows[::2]
        right = rows[1::2]

        for r, (l, rr) in enumerate(
            zip(left, right + [None] * max(0, len(left) - len(right))),
            start=2
        ):
            lbl_l = make_label(l[0])
            lbl_l.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            grid.addWidget(lbl_l, r, 0)
            grid.addWidget(l[1], r, 1)
            l[2].setText("")          # header already says "Cat."
            grid.addWidget(l[2], r, 2, alignment=Qt.AlignmentFlag.AlignCenter)

            if rr:
                lbl_r = make_label(rr[0])
                lbl_r.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                grid.addWidget(lbl_r, r, 3)
                grid.addWidget(rr[1], r, 4)
                rr[2].setText("")
                grid.addWidget(rr[2], r, 5, alignment=Qt.AlignmentFlag.AlignCenter)

        return grid

    # ---- 3. Model parameters -------------------------------- #

    def _build_model_params_group(self):
        grid = QGridLayout()
        grid.setSpacing(10)
        grid.setContentsMargins(4, 4, 4, 8)
        grid.setColumnStretch(1, 2)
        grid.setColumnStretch(4, 2)
        grid.setColumnMinimumWidth(2, 20)

        self._ml_combo = self._make_ml_combo()
        self._cv_combo = self._make_cv_combo()
        self._n_estimators = self._make_spin(10, 1000, 100)
        self._max_depth = self._make_spin(0, 100, 10)
        self._test_size = self._make_dspin(0.1, 0.5, 0.3, 2)
        self._random_state = self._make_spin(0, 9999, 42)
        self._cv_folds = self._make_spin(2, 20, 5)
        self._cv_buffer = self._make_dspin(0.0, 1e7, 0.0, 1)
        self._cv_buffer.setToolTip(self.tr(
            "Used only with the Manual buffer rule. The applied buffer is reduced "
            "automatically if it would empty the training set."
        ))
        self._buffer_mode = QComboBox()
        self._buffer_mode.setStyleSheet(_combo_style())
        self._buffer_mode.addItems([
            self.tr("Variogram range of the target (recommended)"),
            self.tr("2 x median nearest-neighbour distance"),
            self.tr("Manual value"),
            self.tr("No buffer"),
        ])
        self._buffer_mode.setToolTip(self.tr(
            "The buffer should be sized on the autocorrelation of the phenomenon, "
            "which the empirical variogram of the response estimates."
        ))
        self._cv_buffer.setEnabled(False)
        self._buffer_mode.currentIndexChanged.connect(
            lambda i: self._cv_buffer.setEnabled(i == 2))
        self._perm_cb = QCheckBox(self.tr("Permutation importance (unbiased)"))
        self._perm_cb.setChecked(True)
        self._perm_cb.setStyleSheet(_checkbox_style())
        self._perm_cb.setToolTip(self.tr(
            "Impurity-based importance is biased towards continuous and "
            "high-cardinality predictors (Strobl et al., 2007)."
        ))

        params_left = [
            (self.tr("ML Method"), self._ml_combo),
            (self.tr("Number of Trees (n_estimators)"), self._n_estimators),
            (self.tr("Test Data Ratio"), self._test_size),
            (self.tr("Spatial CV Folds"), self._cv_folds),
            (self.tr("Buffer Rule"), self._buffer_mode),
        ]
        params_right = [
            (self.tr("Validation Method"), self._cv_combo),
            (self.tr("Max Depth (0 = unlimited)"), self._max_depth),
            (self.tr("Random State"), self._random_state),
            (self.tr("Manual Buffer Distance"), self._cv_buffer),
            (self.tr("Variable Importance"), self._perm_cb),
        ]

        for row, ((lbl_l, wgt_l), (lbl_r, wgt_r)) in enumerate(
            zip(params_left, params_right)
        ):
            grid.addWidget(make_label(lbl_l, bold=True), row, 0)
            grid.addWidget(wgt_l, row, 1)
            grid.addWidget(make_label(lbl_r, bold=True), row, 3)
            grid.addWidget(wgt_r, row, 4)

        return self._make_group(self.tr("Model Parameters"), grid)

    def _make_ml_combo(self):
        cb = QComboBox()
        cb.setStyleSheet(_combo_style())
        cb.addItems([self.tr("Random Forest"), self.tr("XGBoost"),
                     self.tr("Both (Comparative)")])
        return cb

    def _make_cv_combo(self):
        cb = QComboBox()
        cb.setStyleSheet(_combo_style())
        cb.addItems([
            self.tr("Spatial Cross-Validation (recommended)"),
            self.tr("Standard Random Split")
        ])
        return cb

    def _make_spin(self, mn, mx, default):
        sp = QSpinBox()
        sp.setRange(mn, mx)
        sp.setValue(default)
        sp.setStyleSheet(_spin_style())
        return sp

    def _make_dspin(self, mn, mx, default, decimals=2):
        sp = QDoubleSpinBox()
        sp.setRange(mn, mx)
        sp.setDecimals(decimals)
        sp.setValue(default)
        sp.setSingleStep(0.05 if mx <= 1 else 10.0)
        sp.setStyleSheet(_spin_style())
        return sp

    # ---- 4. Output group ---------------------------------------- #

    def _build_output_group(self):
        grid = QGridLayout()
        grid.setSpacing(10)
        grid.setContentsMargins(4, 4, 4, 8)
        grid.setColumnStretch(1, 3)
        grid.setColumnStretch(4, 3)
        grid.setColumnMinimumWidth(2, 20)

        grid.addWidget(make_label(self.tr("Output Raster"), bold=True), 0, 0)
        self._out_raster_row, self._out_raster_le = make_save_picker(
            self.tr("Use intensity map..."), self.tr("GeoTIFF (*.tif)")
        )
        out_w = QWidget(); out_w.setLayout(self._out_raster_row)
        grid.addWidget(out_w, 0, 1)

        grid.addWidget(make_label(self.tr("Performance Report"), bold=True), 0, 3)
        self._out_report_row, self._out_report_le = make_save_picker(
            self.tr("Report file..."), self.tr("Text (*.txt)")
        )
        rpt_w = QWidget(); rpt_w.setLayout(self._out_report_row)
        grid.addWidget(rpt_w, 0, 4)

        self._save_model_cb = QCheckBox(self.tr("Save trained model (.pkl)"))
        self._save_model_cb.setChecked(True)
        self._save_model_cb.setStyleSheet(_checkbox_style())
        grid.addWidget(self._save_model_cb, 1, 0, 1, 2)

        grid.addWidget(make_label(self.tr("Model File (.pkl)"), bold=True), 1, 3)
        self._out_model_row, self._out_model_le = make_save_picker(
            self.tr("Model file..."), self.tr("Pickle (*.pkl)")
        )
        mdl_w = QWidget(); mdl_w.setLayout(self._out_model_row)
        grid.addWidget(mdl_w, 1, 4)

        self._save_model_cb.toggled.connect(mdl_w.setEnabled)

        grid.addWidget(make_label(self.tr("Uncertainty Map"), bold=True), 2, 0)
        self._out_unc_row, self._out_unc_le = make_save_picker(
            self.tr("Forest spread (optional)..."), self.tr("GeoTIFF (*.tif)"))
        unc_w = QWidget(); unc_w.setLayout(self._out_unc_row)
        grid.addWidget(unc_w, 2, 1)

        grid.addWidget(make_label(self.tr("Area of Applicability"), bold=True), 2, 3)
        self._out_aoa_row, self._out_aoa_le = make_save_picker(
            self.tr("Extrapolation mask (optional)..."), self.tr("GeoTIFF (*.tif)"))
        aoa_w = QWidget(); aoa_w.setLayout(self._out_aoa_row)
        grid.addWidget(aoa_w, 2, 4)

        grid.addWidget(make_label(self.tr("Independent Validation CSV"), bold=True), 3, 0)
        self._val_row, self._val_le = make_file_picker(
            self.tr("Counters, GPS tracks, photos (optional)..."), self.tr("CSV files (*.csv)"))
        val_w = QWidget(); val_w.setLayout(self._val_row)
        grid.addWidget(val_w, 3, 1)

        grid.addWidget(make_label(self.tr("Observed-Value Field"), bold=True), 3, 3)
        self._val_field = QLineEdit("observed")
        self._val_field.setStyleSheet(_line_edit_style())
        grid.addWidget(self._val_field, 3, 4)

        note = make_label(self.tr(
            "The uncertainty and applicability layers are what keep the map honest: "
            "they show where the forest disagrees with itself and where the model is "
            "extrapolating beyond its training data."
        ))
        note.setStyleSheet("color:#777; font-size:9px; font-style:italic;")
        grid.addWidget(note, 4, 0, 1, 5)

        return self._make_group(self.tr("Outputs"), grid)

    # ------------------------------------------------------------------ #
    # Run
    # ------------------------------------------------------------------ #

    def _on_run(self):
        params = self._collect_parameters()
        if params is None:
            return
        self.accept()
        processing.execAlgorithmDialog('ecomap:ecosystem_potential', params)

    def _collect_parameters(self):
        """Collect form values and convert to processing parameters."""
        csv = self._csv_le.text().strip()
        if not csv:
            QMessageBox.warning(self, self.tr("Missing Input"),
                                self.tr("No CSV file selected."))
            return None

        if not any(c.currentLayer() for c in self._raster_combos.values()):
            QMessageBox.warning(self, self.tr("Missing Input"),
                                self.tr("Select at least one raster layer."))
            return None

        params = {
            'INPUT_CSV':      csv,
            'X_FIELD':        self._x_field.text(),
            'Y_FIELD':        self._y_field.text(),
            'ACTIVITY_FIELD': self._activity_field.text(),
            'ML_METHOD':      self._ml_combo.currentIndex(),
            'TARGET_CONCEPT': self._target_combo.currentIndex(),
            'TARGET_RADIUS':  self._target_radius.value(),
            'USE_SPATIAL_CV': self._cv_combo.currentIndex() == 0,
            'CV_FOLDS':       self._cv_folds.value(),
            'BUFFER_MODE':    self._buffer_mode.currentIndex(),
            'CV_BUFFER':      self._cv_buffer.value(),
            'TARGET_FIELD':   self._target_field.text().strip(),
            'PERM_IMPORTANCE': self._perm_cb.isChecked(),
            'TEST_SIZE':      self._test_size.value(),
            'RANDOM_STATE':   self._random_state.value(),
            'N_ESTIMATORS':   self._n_estimators.value(),
            'MAX_DEPTH':      self._max_depth.value(),
            'SAVE_MODEL':     self._save_model_cb.isChecked(),
        }

        for key in RASTER_KEYS:
            layer = self._raster_combos[key].currentLayer()
            param_key = f'{key.upper()}_RASTER'
            if layer:
                params[param_key] = layer
            # Only flag as categorical when a layer is actually selected —
            # the algorithm ignores stray flags, but this keeps the log clean.
            params[f'{key.upper()}_CATEGORICAL'] = (
                bool(layer) and self._raster_cat_cbs[key].isChecked()
            )

        extra = self._covariates.checked_layers()
        if extra:
            params['EXTRA_RASTERS'] = extra

        val_csv = self._val_le.text().strip()
        if val_csv:
            params['VALIDATION_CSV'] = val_csv
            params['VAL_X_FIELD'] = self._x_field.text()
            params['VAL_Y_FIELD'] = self._y_field.text()
            params['VAL_VALUE_FIELD'] = self._val_field.text().strip() or 'observed'

        out_unc = self._out_unc_le.text().strip()
        if out_unc:
            params['OUTPUT_UNCERTAINTY'] = out_unc
        out_aoa = self._out_aoa_le.text().strip()
        if out_aoa:
            params['OUTPUT_AOA'] = out_aoa

        out_r = self._out_raster_le.text().strip()
        if out_r:
            params['OUTPUT_RASTER'] = out_r
        out_rep = self._out_report_le.text().strip()
        if out_rep:
            params['OUTPUT_REPORT'] = out_rep
        if self._save_model_cb.isChecked():
            out_m = self._out_model_le.text().strip()
            if out_m:
                params['MODEL_FILE'] = out_m

        return params
