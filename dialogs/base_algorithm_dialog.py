"""
Base Two-Column Algorithm Dialog
==================================
Custom dialog class that displays parameters in two-column groups
instead of QGIS Processing's standard single-column layout.

Base class from which all algorithm dialogs are derived.
"""

from qgis.PyQt.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout,
    QGroupBox, QLabel, QLineEdit, QComboBox, QCheckBox,
    QDoubleSpinBox, QSpinBox, QPushButton, QFileDialog,
    QDialogButtonBox, QScrollArea, QWidget, QSizePolicy,
    QFrame, QToolButton, QMessageBox
)
from qgis.PyQt.QtCore import Qt, QCoreApplication, QSize
from qgis.PyQt.QtGui import QFont, QIcon, QColor, QPalette

from qgis.core import QgsMapLayerProxyModel, QgsProject, QgsRasterLayer
from qgis.gui import QgsFileWidget, QgsMapLayerComboBox as QgsMapLayerCB


# ------------------------------------------------------------------ #
# Color / style constants
# ------------------------------------------------------------------ #
HEADER_COLOR   = "#2c5f2d"
GROUP_BG_COLOR = "#f8fdf8"
ACCENT_COLOR   = "#4a7c59"
BORDER_COLOR   = "#c8e6c9"


def _group_style(header_color=HEADER_COLOR, bg=GROUP_BG_COLOR, border=BORDER_COLOR):
    return f"""
        QGroupBox {{
            font-weight: bold;
            font-size: 11px;
            color: {header_color};
            border: 1px solid {border};
            border-radius: 6px;
            margin-top: 10px;
            padding-top: 6px;
            background-color: {bg};
        }}
        QGroupBox::title {{
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 6px 0 6px;
            background-color: white;
        }}
    """


def _label_style():
    return "color: #333; font-size: 10px;"


def _combo_style():
    return """
        QComboBox {
            border: 1px solid #b0bec5;
            border-radius: 4px;
            padding: 3px 6px;
            background: white;
            min-height: 24px;
        }
        QComboBox:focus { border: 1px solid #4a7c59; }
    """


def _spin_style():
    return """
        QDoubleSpinBox, QSpinBox {
            border: 1px solid #b0bec5;
            border-radius: 4px;
            padding: 2px 4px;
            background: white;
            min-height: 24px;
        }
        QDoubleSpinBox:focus, QSpinBox:focus { border: 1px solid #4a7c59; }
    """


def _line_edit_style():
    return """
        QLineEdit {
            border: 1px solid #b0bec5;
            border-radius: 4px;
            padding: 3px 6px;
            background: white;
            min-height: 24px;
        }
        QLineEdit:focus { border: 1px solid #4a7c59; }
    """


def _checkbox_style():
    return """
        QCheckBox {
            font-size: 10px;
            color: #555;
            spacing: 5px;
        }
        QCheckBox::indicator {
            width: 14px; height: 14px;
            border: 1px solid #b0bec5;
            border-radius: 3px;
            background: white;
        }
        QCheckBox::indicator:checked {
            background-color: #4a7c59;
            border: 1px solid #4a7c59;
        }
    """


def _btn_style_primary():
    return f"""
        QPushButton {{
            background-color: {HEADER_COLOR};
            color: white;
            border: none;
            border-radius: 5px;
            padding: 7px 18px;
            font-size: 11px;
            font-weight: bold;
        }}
        QPushButton:hover {{ background-color: {ACCENT_COLOR}; }}
        QPushButton:pressed {{ background-color: #1b3d1c; }}
    """


def _btn_style_secondary():
    return """
        QPushButton {
            background-color: white;
            color: #333;
            border: 1px solid #b0bec5;
            border-radius: 5px;
            padding: 7px 18px;
            font-size: 11px;
        }
        QPushButton:hover { background-color: #f5f5f5; border-color: #4a7c59; }
    """


# ------------------------------------------------------------------ #
# Helper widget factories
# ------------------------------------------------------------------ #

def make_layer_combo(layer_type=QgsMapLayerProxyModel.Filter.RasterLayer):
    """Raster layer selector combo."""
    cb = QgsMapLayerCB()
    cb.setFilters(layer_type)
    cb.setAllowEmptyLayer(True)
    cb.setStyleSheet(_combo_style())
    return cb


def make_file_picker(label="Select file...", filter="All files (*)"):
    """File picker — QLineEdit + QToolButton."""
    row = QHBoxLayout()
    row.setSpacing(4)
    le = QLineEdit()
    le.setPlaceholderText(label)
    le.setStyleSheet(_line_edit_style())
    btn = QToolButton()
    btn.setText("…")
    btn.setFixedWidth(28)
    btn.setStyleSheet(
        "QToolButton { border:1px solid #b0bec5; border-radius:4px; "
        "background:white; font-weight:bold; }"
        "QToolButton:hover { background:#e8f5e9; }"
    )

    def _browse():
        path, _ = QFileDialog.getOpenFileName(None, label, "", filter)
        if path:
            le.setText(path)

    btn.clicked.connect(_browse)
    row.addWidget(le)
    row.addWidget(btn)
    return row, le


def make_save_picker(label="Save as...", filter="All files (*)"):
    """Save path picker."""
    row = QHBoxLayout()
    row.setSpacing(4)
    le = QLineEdit()
    le.setPlaceholderText(label)
    le.setStyleSheet(_line_edit_style())
    btn = QToolButton()
    btn.setText("…")
    btn.setFixedWidth(28)
    btn.setStyleSheet(
        "QToolButton { border:1px solid #b0bec5; border-radius:4px; "
        "background:white; font-weight:bold; }"
        "QToolButton:hover { background:#e8f5e9; }"
    )

    def _browse():
        path, _ = QFileDialog.getSaveFileName(None, label, "", filter)
        if path:
            le.setText(path)

    btn.clicked.connect(_browse)
    row.addWidget(le)
    row.addWidget(btn)
    return row, le


class LayerCheckList(QWidget):
    """
    Checkbox list of the raster layers currently loaded in the project.

    Used where several layers are selected at once (additional covariates); a
    checkbox per row with Select all / Clear is easier to operate than a
    ctrl-click multi-selection.
    """

    def __init__(self, parent=None, max_height=132):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self._all_btn = QPushButton(QCoreApplication.translate("EcoMapDialog", "Select all"))
        self._none_btn = QPushButton(QCoreApplication.translate("EcoMapDialog", "Clear"))
        for b in (self._all_btn, self._none_btn):
            b.setStyleSheet(_btn_style_secondary())
            b.setFixedHeight(24)
        self._refresh_btn = QPushButton(QCoreApplication.translate("EcoMapDialog", "Refresh"))
        self._refresh_btn.setStyleSheet(_btn_style_secondary())
        self._refresh_btn.setFixedHeight(24)
        btn_row.addWidget(self._all_btn)
        btn_row.addWidget(self._none_btn)
        btn_row.addWidget(self._refresh_btn)
        btn_row.addStretch()
        lay.addLayout(btn_row)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFixedHeight(max_height)
        self._scroll.setStyleSheet(
            "QScrollArea { border: 1px solid #b0bec5; border-radius: 4px; background: white; }")
        self._inner = QWidget()
        self._inner_lay = QVBoxLayout(self._inner)
        self._inner_lay.setContentsMargins(8, 6, 8, 6)
        self._inner_lay.setSpacing(3)
        self._scroll.setWidget(self._inner)
        lay.addWidget(self._scroll)

        self._boxes = []
        self._all_btn.clicked.connect(lambda: self._set_all(True))
        self._none_btn.clicked.connect(lambda: self._set_all(False))
        self._refresh_btn.clicked.connect(self.reload)
        self.reload()

    def _set_all(self, state):
        for cb, _ in self._boxes:
            cb.setChecked(state)

    def reload(self):
        checked = {layer.id() for cb, layer in self._boxes if cb.isChecked()}
        while self._inner_lay.count():
            item = self._inner_lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._boxes = []

        layers = [l for l in QgsProject.instance().mapLayers().values()
                  if isinstance(l, QgsRasterLayer) and l.isValid()]
        if not layers:
            self._inner_lay.addWidget(make_label(QCoreApplication.translate(
                "EcoMapDialog", "No raster layer is loaded in the project.")))
            return
        for layer in sorted(layers, key=lambda l: l.name().lower()):
            cb = QCheckBox(layer.name())
            cb.setStyleSheet(_checkbox_style())
            cb.setChecked(layer.id() in checked)
            self._inner_lay.addWidget(cb)
            self._boxes.append((cb, layer))
        self._inner_lay.addStretch()

    def checked_layers(self):
        return [layer for cb, layer in self._boxes if cb.isChecked()]


def make_label(text, bold=False, color="#333"):
    lbl = QLabel(text)
    style = f"color:{color}; font-size:10px;"
    if bold:
        style += " font-weight:bold;"
    lbl.setStyleSheet(style)
    lbl.setWordWrap(True)
    return lbl


def divider():
    """Horizontal thin divider."""
    line = QFrame()
    line.setFrameShape(QFrame.Shape.HLine)
    line.setStyleSheet("color: #e0e0e0;")
    return line


# ------------------------------------------------------------------ #
# Base Dialog Class
# ------------------------------------------------------------------ #

class BaseAlgorithmDialog(QDialog):
    """
    Two-column QGIS algorithm dialog base class.
    Subclasses must override _build_content().
    """

    def __init__(self, parent=None, title="Algorithm Dialog"):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(780)
        self.setMinimumHeight(600)
        self.resize(860, 700)
        self._setup_ui()

    #: Shared translation context for every EcoMap dialog.
    TR_CONTEXT = 'EcoMapDialog'

    def tr(self, msg):
        return QCoreApplication.translate(self.TR_CONTEXT, msg)

    def _setup_ui(self):
        outer = QVBoxLayout(self)
        outer.setSpacing(0)
        outer.setContentsMargins(0, 0, 0, 0)

        # ---- Header band ---- #
        header = QWidget()
        header.setFixedHeight(54)
        header.setStyleSheet(f"background-color: {HEADER_COLOR};")
        h_row = QHBoxLayout(header)
        h_row.setContentsMargins(16, 0, 16, 0)
        title_lbl = QLabel(self.windowTitle())
        title_lbl.setStyleSheet("color: white; font-size: 14px; font-weight: bold;")
        h_row.addWidget(title_lbl)
        h_row.addStretch()
        outer.addWidget(header)

        # ---- Scrollable content area ---- #
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("background: #fafafa;")

        content_widget = QWidget()
        content_widget.setStyleSheet("background: #fafafa;")
        self._content_layout = QVBoxLayout(content_widget)
        self._content_layout.setContentsMargins(16, 16, 16, 8)
        self._content_layout.setSpacing(12)

        self._build_content()
        self._content_layout.addStretch()

        scroll.setWidget(content_widget)
        outer.addWidget(scroll, 1)

        # ---- Bottom button bar ---- #
        btn_bar = QWidget()
        btn_bar.setFixedHeight(52)
        btn_bar.setStyleSheet(
            "background: white; border-top: 1px solid #e0e0e0;"
        )
        b_row = QHBoxLayout(btn_bar)
        b_row.setContentsMargins(16, 8, 16, 8)
        b_row.addStretch()

        self._cancel_btn = QPushButton(self.tr("Cancel"))
        self._cancel_btn.setStyleSheet(_btn_style_secondary())
        self._cancel_btn.clicked.connect(self.reject)
        b_row.addWidget(self._cancel_btn)

        self._run_btn = QPushButton(self.tr("▶  Run"))
        self._run_btn.setStyleSheet(_btn_style_primary())
        self._run_btn.clicked.connect(self._on_run)
        b_row.addWidget(self._run_btn)

        outer.addWidget(btn_bar)

    def _build_content(self):
        """Subclasses override this method."""
        raise NotImplementedError

    def _on_run(self):
        """Subclasses collect parameters and pass to processing."""
        raise NotImplementedError

    # ---- Helper group builders ---- #

    def _make_group(self, title, layout):
        gb = QGroupBox(title)
        gb.setStyleSheet(_group_style())
        gb.setLayout(layout)
        return gb

    def _two_col_raster_grid(self, rows):
        """
        Places raster rows into a two-column grid.
        rows: list of (label_text, layer_combo_widget, optional_checkbox)
        """
        grid = QGridLayout()
        grid.setSpacing(8)
        grid.setColumnStretch(0, 2)
        grid.setColumnStretch(1, 3)
        grid.setColumnStretch(2, 2)
        grid.setColumnStretch(3, 3)

        # Column headers
        for col, txt in enumerate(
            ["Layer", "Select", "Layer", "Select"], start=0
        ):
            hdr = QLabel(txt)
            hdr.setStyleSheet(
                f"font-weight:bold; font-size:9px; color:{ACCENT_COLOR};"
            )
            grid.addWidget(hdr, 0, col)

        grid.addWidget(divider(), 1, 0, 1, 4)

        left  = [r for i, r in enumerate(rows) if i % 2 == 0]
        right = [r for i, r in enumerate(rows) if i % 2 == 1]

        for r_idx, (l_row, r_row) in enumerate(
            zip(left, right + [None] * (len(left) - len(right))), start=2
        ):
            # Left column
            grid.addWidget(make_label(l_row[0]), r_idx, 0)
            grid.addWidget(l_row[1], r_idx, 1)
            if len(l_row) > 2 and l_row[2]:
                l_row[2].setStyleSheet(_checkbox_style())
                grid.addWidget(l_row[2], r_idx, 1,
                                alignment=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

            # Right column
            if r_row:
                grid.addWidget(make_label(r_row[0]), r_idx, 2)
                grid.addWidget(r_row[1], r_idx, 3)
                if len(r_row) > 2 and r_row[2]:
                    r_row[2].setStyleSheet(_checkbox_style())
                    grid.addWidget(r_row[2], r_idx, 3,
                                   alignment=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        return grid

    def _two_col_param_grid(self, params):
        """
        Places parameter pairs into a two-column grid.
        params: list of (label, widget)
        """
        grid = QGridLayout()
        grid.setSpacing(10)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)

        for i, (lbl, wgt) in enumerate(params):
            row  = i // 2
            col0 = (i % 2) * 2
            grid.addWidget(make_label(lbl, bold=True), row, col0)
            grid.addWidget(wgt, row, col0 + 1)

        return grid
