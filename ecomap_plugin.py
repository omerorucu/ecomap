"""
EcoMap - main QGIS plugin class
"""
import os
from qgis.PyQt.QtCore import QSettings, QTranslator, QCoreApplication
from qgis.PyQt.QtGui import QIcon
from qgis.PyQt.QtWidgets import QAction, QMessageBox
from qgis.core import QgsApplication
from qgis import processing

from . import __version__
from .ecomap_provider import EcoMapProvider


class EcoMapPlugin:

    def __init__(self, iface):
        self.iface = iface
        self.plugin_dir = os.path.dirname(__file__)
        self.provider = None
        self.actions = []
        self.menu = None
        self.toolbar = None
        self.translator = None
        self.locale = None
        self._init_translator()

    def _init_translator(self):
        locale = QSettings().value('locale/userLocale', 'en')[0:2]
        self.locale = locale
        locale_path = os.path.join(
            self.plugin_dir, 'i18n',
            f'ecomap_{locale}.qm'
        )
        if os.path.exists(locale_path):
            self.translator = QTranslator()
            self.translator.load(locale_path)
            QCoreApplication.installTranslator(self.translator)

    def tr(self, message):
        return QCoreApplication.translate('EcoMapPlugin', message)

    def initProcessing(self):
        self.provider = EcoMapProvider()
        QgsApplication.processingRegistry().addProvider(self.provider)

    def _add_action(self, icon_path, text, callback,
                    add_to_toolbar=True, status_tip=None, parent=None):
        icon = QIcon(icon_path) if icon_path else QIcon()
        action = QAction(icon, text, parent or self.iface.mainWindow())
        action.triggered.connect(callback)
        if status_tip:
            action.setStatusTip(status_tip)
        if add_to_toolbar and self.toolbar:
            self.toolbar.addAction(action)
        self.iface.addPluginToRasterMenu(self.menu, action)
        self.actions.append(action)
        return action

    def initGui(self):
        self.initProcessing()
        self.menu = self.tr('Ecosystem Service Analysis')
        self.toolbar = self.iface.addToolBar(self.tr('Ecosystem Service Analysis'))
        self.toolbar.setObjectName('EcoMapToolbar')

        icon_dir = os.path.join(self.plugin_dir, 'icons')

        self._add_action(
            os.path.join(icon_dir, 'potential.svg'),
            self.tr('Ecosystem Service Use Intensity Analysis'),
            self.run_potential_analysis,
            status_tip=self.tr('Model recreational use intensity with ML (CICES v5.1, spatial CV)')
        )
        self._add_action(
            os.path.join(icon_dir, 'density.svg'),
            self.tr('Density Analysis'),
            self.run_density_analysis,
            status_tip=self.tr('KDE-based recreational activity density and hotspot map')
        )
        self._add_action(
            os.path.join(icon_dir, 'prediction.svg'),
            self.tr('Predict Similar Areas'),
            self.run_prediction,
            status_tip=self.tr('Apply trained model to identify similar areas')
        )
        self.toolbar.addSeparator()
        self._add_action(
            os.path.join(icon_dir, 'help.svg'),
            self.tr('Help and Documentation'),
            self.show_help,
            add_to_toolbar=False
        )
        self._add_action(
            None,
            self.tr('About'),
            self.show_about,
            add_to_toolbar=False
        )

    def run_potential_analysis(self):
        from .dialogs.potential_analysis_dialog import PotentialAnalysisDialog
        dlg = PotentialAnalysisDialog(self.iface.mainWindow())
        dlg.exec()

    def run_density_analysis(self):
        from .dialogs.density_dialog import DensityAnalysisDialog
        dlg = DensityAnalysisDialog(self.iface.mainWindow())
        dlg.exec()

    def run_prediction(self):
        from .dialogs.prediction_dialog import PredictionDialog
        dlg = PredictionDialog(self.iface.mainWindow())
        dlg.exec()

    def show_help(self):
        from .dialogs.help_dialog import HelpDialog
        HelpDialog(self.iface.mainWindow(), self.locale).exec()

    def show_about(self):
        QMessageBox.about(
            self.iface.mainWindow(),
            self.tr('About EcoMap'),
            f"""
            <h2>EcoMap</h2>
            <p><b>Version:</b> {__version__}</p>
            <h3>Key References</h3>
            <ul>
                <li>Breiman (2001). Random Forests.</li>
                <li>Chen & Guestrin (2016). XGBoost.</li>
                <li>Roberts et al. (2017). Cross-validation strategies. Ecography.</li>
                <li>Villamagna et al. (2013). Capacity, pressure, demand, flow.
                    Ecological Complexity.</li>
                <li>Haines-Young & Potschin (2018). CICES v5.1.</li>
            </ul>

            <p>GNU GPL v2 | omerorucu@sdu.edu.tr<br>
            GitHub: https://github.com/omerorucu/ecomap</p>
            """
        )

    def unload(self):
        for action in self.actions:
            self.iface.removePluginRasterMenu(self.menu, action)
            if self.toolbar:
                self.toolbar.removeAction(action)
        self.actions = []
        if self.toolbar:
            # `del self.toolbar` only dropped the Python reference; the QToolBar
            # stayed in the main window, so every plugin reload added another one.
            self.iface.mainWindow().removeToolBar(self.toolbar)
            self.toolbar.deleteLater()
            self.toolbar = None
        if self.provider:
            QgsApplication.processingRegistry().removeProvider(self.provider)
        if self.translator:
            QCoreApplication.removeTranslator(self.translator)
