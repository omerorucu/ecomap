"""
Density Analysis — Two-Column Dialog
"""

from qgis.PyQt.QtWidgets import (
    QGridLayout, QComboBox, QDoubleSpinBox,
    QCheckBox, QLineEdit, QWidget, QMessageBox
)
from qgis.PyQt.QtCore import Qt, QCoreApplication
from qgis.core import QgsMapLayerProxyModel
from qgis import processing

from .base_algorithm_dialog import (
    BaseAlgorithmDialog, make_layer_combo, make_file_picker,
    make_save_picker, make_label, divider,
    _combo_style, _spin_style, _line_edit_style, _checkbox_style,
    ACCENT_COLOR
)


class DensityAnalysisDialog(BaseAlgorithmDialog):

    def __init__(self, parent=None):
        super().__init__(
            parent,
            title=QCoreApplication.translate(
                'EcoMapDialog', 'Density Analysis — Use Intensity'
            )
        )

    def _build_content(self):
        cl = self._content_layout
        cl.addWidget(self._build_input_group())
        cl.addWidget(self._build_bandwidth_group())
        cl.addWidget(self._build_output_group())

    # ---- 1. Input ------------------------------------------------ #

    def _build_input_group(self):
        grid = QGridLayout()
        grid.setSpacing(10)
        grid.setColumnStretch(1, 3)
        grid.setColumnStretch(4, 3)
        grid.setColumnMinimumWidth(2, 20)

        # CSV (full width)
        grid.addWidget(make_label(self.tr("CSV File"), bold=True), 0, 0)
        self._csv_row, self._csv_le = make_file_picker(
            self.tr("Survey data (.csv)"), self.tr("CSV files (*.csv)")
        )
        w = QWidget(); w.setLayout(self._csv_row)
        grid.addWidget(w, 0, 1, 1, 4)

        # X field | Y field
        grid.addWidget(make_label(self.tr("X Field Name"), bold=True), 1, 0)
        self._x_field = QLineEdit("X")
        self._x_field.setStyleSheet(_line_edit_style())
        grid.addWidget(self._x_field, 1, 1)

        grid.addWidget(make_label(self.tr("Y Field Name"), bold=True), 1, 3)
        self._y_field = QLineEdit("Y")
        self._y_field.setStyleSheet(_line_edit_style())
        grid.addWidget(self._y_field, 1, 4)

        # Reference raster | cell size
        grid.addWidget(make_label(self.tr("Reference Raster"), bold=True), 2, 0)
        self._ref_raster = make_layer_combo(QgsMapLayerProxyModel.Filter.RasterLayer)
        grid.addWidget(self._ref_raster, 2, 1)

        grid.addWidget(make_label(self.tr("Cell Size (0 = auto)"), bold=True), 2, 3)
        self._cell_size = QDoubleSpinBox()
        self._cell_size.setRange(0, 100000)
        self._cell_size.setValue(0)
        self._cell_size.setStyleSheet(_spin_style())
        grid.addWidget(self._cell_size, 2, 4)

        # Weighting | activity field
        grid.addWidget(make_label(self.tr("Point Weighting"), bold=True), 3, 0)
        self._weight_combo = QComboBox()
        self._weight_combo.setStyleSheet(_combo_style())
        self._weight_combo.addItems([
            self.tr("Unweighted (point count)"),
            self.tr("CICES intensity weighted")
        ])
        grid.addWidget(self._weight_combo, 3, 1)

        grid.addWidget(make_label(self.tr("Activity Field Name"), bold=True), 3, 3)
        self._activity_field = QLineEdit("activity")
        self._activity_field.setStyleSheet(_line_edit_style())
        self._activity_field.setEnabled(False)
        grid.addWidget(self._activity_field, 3, 4)

        self._weight_combo.currentIndexChanged.connect(
            lambda i: self._activity_field.setEnabled(i == 1)
        )

        return self._make_group(self.tr("Input Data"), grid)

    # ---- 2. Bandwidth ------------------------------------------- #

    def _build_bandwidth_group(self):
        grid = QGridLayout()
        grid.setSpacing(10)
        grid.setColumnStretch(1, 2)
        grid.setColumnStretch(4, 2)
        grid.setColumnMinimumWidth(2, 20)

        grid.addWidget(make_label(self.tr("Bandwidth Method"), bold=True), 0, 0)
        self._bw_method = QComboBox()
        self._bw_method.setStyleSheet(_combo_style())
        self._bw_method.addItems([
            self.tr("Auto — Scott (1992)"),
            self.tr("Auto — Silverman (1986)"),
            self.tr("Manual")
        ])
        grid.addWidget(self._bw_method, 0, 1)

        grid.addWidget(make_label(self.tr("Manual Bandwidth"), bold=True), 0, 3)
        self._bw_value = QDoubleSpinBox()
        self._bw_value.setRange(10, 1000000)
        self._bw_value.setValue(1000)
        self._bw_value.setStyleSheet(_spin_style())
        grid.addWidget(self._bw_value, 0, 4)

        # Enable when manual is selected
        self._bw_value.setEnabled(False)
        self._bw_method.currentIndexChanged.connect(
            lambda i: self._bw_value.setEnabled(i == 2)
        )

        note = make_label(self.tr(
            "For a bivariate point pattern the Scott and Silverman factors coincide; "
            "use Manual to set the bandwidth explicitly in map units."
        ))
        note.setStyleSheet("color:#777; font-size:9px; font-style:italic;")
        grid.addWidget(note, 1, 0, 1, 5)

        return self._make_group(self.tr("Bandwidth Settings"), grid)

    # ---- 3. Output ----------------------------------------------- #

    def _build_output_group(self):
        grid = QGridLayout()
        grid.setSpacing(10)
        grid.setColumnStretch(1, 3)
        grid.setColumnStretch(4, 3)
        grid.setColumnMinimumWidth(2, 20)

        grid.addWidget(make_label(self.tr("Density Map"), bold=True), 0, 0)
        self._out_density_row, self._out_density_le = make_save_picker(
            self.tr("Output density map..."), self.tr("GeoTIFF (*.tif)")
        )
        w1 = QWidget(); w1.setLayout(self._out_density_row)
        grid.addWidget(w1, 0, 1)

        grid.addWidget(make_label(self.tr("Relative Hotspot Map (Z-score)"), bold=True), 0, 3)
        self._out_hotspot_row, self._out_hotspot_le = make_save_picker(
            self.tr("Output hotspot map (optional)..."), self.tr("GeoTIFF (*.tif)")
        )
        w2 = QWidget(); w2.setLayout(self._out_hotspot_row)
        grid.addWidget(w2, 0, 4)

        note = make_label(self.tr(
            "The Z-score layer describes relative density only — it is not a test "
            "of statistical significance."
        ))
        note.setStyleSheet("color:#777; font-size:9px; font-style:italic;")
        grid.addWidget(note, 1, 0, 1, 5)

        return self._make_group(self.tr("Outputs"), grid)

    # ---- Run ----------------------------------------------- #

    def _on_run(self):
        csv = self._csv_le.text().strip()
        if not csv:
            QMessageBox.warning(self, self.tr("Missing Input"),
                                self.tr("No CSV file selected."))
            return

        ref_layer = self._ref_raster.currentLayer()
        if ref_layer is None:
            QMessageBox.warning(self, self.tr("Missing Input"),
                                self.tr("Select a reference raster layer."))
            return

        params = {
            'INPUT_CSV':        csv,
            'X_FIELD':          self._x_field.text(),
            'Y_FIELD':          self._y_field.text(),
            'ACTIVITY_FIELD':   self._activity_field.text(),
            'WEIGHT_METHOD':    self._weight_combo.currentIndex(),
            'REFERENCE_RASTER': ref_layer,
            'BANDWIDTH_METHOD': self._bw_method.currentIndex(),
            'BANDWIDTH_VALUE':  self._bw_value.value(),
            'CELL_SIZE':        self._cell_size.value(),
        }
        out_d = self._out_density_le.text().strip()
        if out_d:
            params['OUTPUT_DENSITY'] = out_d
        out_h = self._out_hotspot_le.text().strip()
        if out_h:
            params['OUTPUT_HOTSPOT'] = out_h

        self.accept()
        processing.execAlgorithmDialog('ecomap:density_analysis', params)
