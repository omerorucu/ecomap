"""
EcoMap - help and documentation dialog
"""
import os
from qgis.PyQt.QtWidgets import (QDialog, QVBoxLayout, QTabWidget,
                                  QTextBrowser, QPushButton, QHBoxLayout)
from qgis.PyQt.QtCore import Qt, QUrl, QCoreApplication
from qgis.PyQt.QtGui import QDesktopServices


class HelpDialog(QDialog):

    def __init__(self, parent=None, locale='tr'):
        super().__init__(parent)
        self.locale = locale if locale in ['tr', 'en'] else 'tr'
        self.setWindowTitle(self.tr('EcoMap — Help'))
        self.setMinimumSize(900, 660)
        self._build_ui()

    def tr(self, msg):
        return QCoreApplication.translate('HelpDialog', msg)

    def _build_ui(self):
        layout = QVBoxLayout()
        tabs = QTabWidget()

        for label, html_fn in [
            (self.tr('Overview'),            self._overview_html),
            (self.tr('Quick Start'),         self._quickstart_html),
            (self.tr('Variables'),           self._variables_html),
            (self.tr('Methodology'),         self._methodology_html),
            (self.tr('Troubleshooting'),     self._troubleshooting_html),
        ]:
            browser = QTextBrowser()
            browser.setOpenExternalLinks(True)
            browser.setHtml(html_fn())
            tabs.addTab(browser, label)

        layout.addWidget(tabs)

        btn_row = QHBoxLayout()
        gh_btn = QPushButton(self.tr('Open on GitHub'))
        gh_btn.clicked.connect(lambda: QDesktopServices.openUrl(
            QUrl('https://github.com/omerorucu/ecomap')))
        btn_row.addWidget(gh_btn)
        btn_row.addStretch()
        close_btn = QPushButton(self.tr('Close'))
        close_btn.clicked.connect(self.close)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)
        self.setLayout(layout)

    # ------------------------------------------------------------------ #
    # CSS
    # ------------------------------------------------------------------ #

    def _base_css(self):
        return """
        <style>
            body  { font-family: Arial, sans-serif; line-height: 1.65; padding: 20px;
                    font-size: 13px; color: #333; }
            h1    { color: #2c5f2d; border-bottom: 2px solid #2c5f2d; padding-bottom: 8px; }
            h2    { color: #4a7c59; margin-top: 20px; border-bottom: 1px solid #c8e6c9;
                    padding-bottom: 4px; }
            h3    { color: #5a8c6a; margin-top: 14px; }
            .box  { background: #f0f8f0; padding: 12px 16px; margin: 10px 0;
                    border-radius: 5px; border-left: 4px solid #4a7c59; }
            .warn { background: #fff8e1; padding: 10px 14px; margin: 10px 0;
                    border-left: 4px solid #ffa000; border-radius: 4px; }
            .new  { background: #e8f5e9; padding: 10px 14px; margin: 10px 0;
                    border-left: 4px solid #43a047; border-radius: 4px; }
            .err  { background: #fdecea; padding: 8px 14px; margin: 12px 0 4px;
                    border-left: 4px solid #e53935; border-radius: 4px; font-weight: bold; }
            .ok   { background: #e8f5e9; padding: 8px 14px; margin: 0 0 10px;
                    border-left: 4px solid #43a047; border-radius: 4px; }
            .info { background: #e3f2fd; padding: 10px 14px; margin: 10px 0;
                    border-left: 4px solid #1976d2; border-radius: 4px; }
            code  { background: #eceff1; padding: 2px 6px; border-radius: 3px;
                    font-family: Consolas, monospace; font-size: 12px; }
            pre   { background: #f5f5f5; padding: 12px; border-radius: 5px;
                    overflow-x: auto; font-family: Consolas, monospace; font-size: 12px;
                    border: 1px solid #e0e0e0; }
            table { border-collapse: collapse; width: 100%; margin: 10px 0; }
            th,td { border: 1px solid #cfd8dc; padding: 7px 11px; text-align: left;
                    vertical-align: top; }
            th    { background: #e8f5e9; color: #2c5f2d; font-weight: bold; }
            tr:nth-child(even) td { background: #fafafa; }
            ul, ol { padding-left: 22px; }
            li    { margin-bottom: 4px; }
            .tag  { display: inline-block; background: #e8f5e9; color: #2c5f2d;
                    border: 1px solid #a5d6a7; border-radius: 10px;
                    padding: 1px 8px; font-size: 11px; font-weight: bold; }
            .tag-cat { background: #fff3e0; color: #e65100;
                       border-color: #ffcc80; }
        </style>
        """

    # ------------------------------------------------------------------ #
    # 1. Overview
    # ------------------------------------------------------------------ #

    def _overview_html(self):
        return f"""<html><head>{self._base_css()}</head><body>
        <h1>🌳 EcoMap — v1.0.0</h1>

        <p>This QGIS plugin maps <b>recreational use intensity</b> (Actual Use / Flow)
        spatially using machine learning.
        <b>CICES v5.1</b> is used as the classification framework.</p>

        <div class="new">
            <b>&#10024; What this release does</b>
            <ul>
                <li><b>10 environmental variables</b> plus <b>any number of additional
                    covariate rasters</b> — accessibility variables (roads, trailheads,
                    parking, settlements) are not excluded by a fixed list</li>
                <li><b>Measured response field</b> — use counter readings or visit
                    counts instead of a density of your own survey points</li>
                <li><b>Configurable target radius</b> for the density response</li>
                <li><b>Buffered spatial train/test split</b> sized on the variogram
                    range of the response, plus <b>spatial block cross-validation</b>
                    — Roberts et al. (2017), Valavi et al. (2019)</li>
                <li><b>Model selection on the spatial CV score</b>, with the optimism
                    gap reported explicitly</li>
                <li><b>Permutation importance</b> alongside the biased impurity measure
                    (Strobl et al., 2007)</li>
                <li><b>Moran&#39;s I of out-of-fold residuals</b></li>
                <li><b>Uncertainty surface</b> and <b>Area of Applicability</b> mask
                    (Meyer &amp; Pebesma, 2021)</li>
                <li><b>Independent validation</b> against an external observation set</li>
                <li><b>CICES v5.1 activity classification</b>, with unmatched labels
                    reported and user-supplied weight tables</li>
                <li><b>Median imputation</b> instead of listwise deletion, with a
                    missing-data report</li>
                <li><b>Input validation</b> — grid, CRS and extent of every raster are
                    checked before anything is computed</li>
                <li><b>Qt6 / QGIS 4.x compatibility</b></li>
            </ul>
        </div>

        <div class="warn">
            <b>⚠ Important conceptual note:</b><br>
            This plugin models <b>Actual Use / Flow</b> —
            the observed distribution of recreational activities. This is not biophysical
            supply or capacity. For supply-side modelling,
            <a href="https://naturalcapitalproject.stanford.edu/software/invest">InVEST</a>
            or <a href="https://aries.integratedmodelling.org">ARIES</a>.<br>
            <i>Source: Villamagna et al. (2013). Ecological Complexity, 15, 114–121.</i>
        </div>

        <h2>🔬 Three Analysis Tools</h2>

        <div class="box">
            <h3>1. Ecosystem Service Use Intensity Analysis</h3>
            Spatial cross-validation with Random Forest / XGBoost.
            CICES v5.1 activity classification. Output: use intensity raster.
        </div>
        <div class="box">
            <h3>2. Density Analysis</h3>
            Point density map using KDE (Scott 1992 / Silverman 1986).
            Optional Z-score hotspot output.
        </div>
        <div class="box">
            <h3>3. Predict Similar Areas</h3>
            Applies the trained model to a new spatial extent.
            Threshold method: manual, top percentile, or above standard deviation.
        </div>

        <h2>📚 Key References</h2>
        <ul>
            <li>Breiman (2001). Random Forests. <i>Machine Learning</i>, 45(1), 5–32.</li>
            <li>Chen &amp; Guestrin (2016). XGBoost. <i>KDD'16</i>.</li>
            <li>Roberts et al. (2017). Cross-validation strategies. <i>Ecography</i>, 40(8).</li>
            <li>Rouse et al. (1974). NDVI. <i>NASA/GSFC</i>.</li>
            <li>Scott (1992). <i>Multivariate Density Estimation</i>. Wiley.</li>
            <li>Silverman (1986). <i>Density Estimation</i>. Chapman &amp; Hall.</li>
            <li>Villamagna et al. (2013). <i>Ecological Complexity</i>, 15, 114–121.</li>
            <li>Haines-Young &amp; Potschin (2018). <i>CICES v5.1 Guidance Note</i>.</li>
        </ul>
        </body></html>"""

    # ------------------------------------------------------------------ #
    # 2. Quick Start
    # ------------------------------------------------------------------ #

    def _quickstart_html(self):
        return f"""<html><head>{self._base_css()}</head><body>
        <h1>⚡ Quick Start</h1>

        <h2>Step 1 — Install Python libraries</h2>
        <pre>pip install scikit-learn pandas scipy numpy xgboost pytest</pre>
        <p>You can also run this from the QGIS Python Console:
        <b>Eklentiler → Python Konsolu</b> →
        <code>import subprocess; subprocess.run(["pip", "install", "scikit-learn", "xgboost"])</code></p>

        <h2>Step 2 — Prepare the CSV file</h2>
        <pre>X,Y,activity,date
500000,4200000,hiking,2024-06-15
500100,4200100,camping,2024-06-16
500250,4200300,wildlife_watching,2024-06-17</pre>
        <p>Required columns: <b>X coordinate</b>, <b>Y coordinate</b>, <b>activity type</b>.<br>
        Coordinates must be in a <b>projected CRS</b> (metres, e.g. UTM).</p>

        <h2>Step 3 — Load raster layers or select files</h2>
        <div class="info">
            <b>Two methods:</b>
            <ul>
                <li><b>QGIS layer:</b> Load the raster layer into QGIS first, then select it from the drop-down list.</li>
                <li><b>Disk file:</b> Leave the layer list empty → the <i>"or file:"</i> row opens automatically → use <b>…</b> to select a .tif / .asc / .img file.</li>
            </ul>
            Minimum recommendation: <b>Elevation</b> + <b>Slope</b> +
            <b>Land Cover / Land Use (Land Cover/Use)</b>.<br>
            All rasters must share the same <b>CRS and resolution</b>.
        </div>

        <h2>Step 4 — Run Use Intensity analysis</h2>
        <ol>
            <li>Open <b>Ecosystem Service Use Intensity Analysis</b></li>
            <li>Enter the CSV file and X/Y field names</li>
            <li>Select the desired raster variables</li>
            <li>Keep <b>Spatial Cross-Validation</b> enabled (recommended)</li>
            <li>Choose target concept: <i>Actual Use</i> or <i>Weighted Use</i></li>
            <li>Run; review results in the performance report</li>
        </ol>

        <div class="warn">
            <b>Minimum data:</b> ≥ 30 survey points required for meaningful spatial CV.
            ≥ 100 points recommended for publication-quality results.
        </div>

        <h2>Step 5 — Predict similar areas (optional)</h2>
        <ol>
            <li>Save the .pkl model file from the Use Intensity analysis</li>
            <li>Open <b>Predict Similar Areas</b></li>
            <li>Select the model file and the same raster variables</li>
            <li>Select a threshold method; save the prediction map</li>
        </ol>

        <h2>Step 6 — Run tests (developers)</h2>
        <pre>cd ecomap
pytest tests/ -v</pre>
        </body></html>"""

    # ------------------------------------------------------------------ #
    # 3. Variables
    # ------------------------------------------------------------------ #

    def _variables_html(self):
        return f"""<html><head>{self._base_css()}</head><body>
        <h1>📊 Variables</h1>

        <p>Both main analyses (<b>Use Intensity</b> and <b>Predict Similar Areas</b>)
        use the same raster variables. All variables are optional;
        at least one must be selected.</p>

        <div class="info">
            <b>Categorical variables</b> (🏷) are automatically <b>one-hot encoded</b>.
            Numeric variables require no normalisation (Random Forest /
            XGBoost are tree-based).
        </div>

        <h2>Variable Listesi</h2>
        <table>
            <tr>
                <th>#</th>
                <th>Turkish Name</th>
                <th>English Name</th>
                <th>Parameter Key</th>
                <th>Unit / Type</th>
                <th>Categorical?</th>
                <th>Recommended Source</th>
            </tr>
            <tr>
                <td>1</td>
                <td>Temperature</td>
                <td>Temperature</td>
                <td><code>TEMPERATURE_RASTER</code></td>
                <td>°C (annual mean)</td>
                <td>No</td>
                <td>WorldClim, CHELSA</td>
            </tr>
            <tr>
                <td>2</td>
                <td>Precipitation</td>
                <td>Precipitation</td>
                <td><code>PRECIPITATION_RASTER</code></td>
                <td>mm (annual total)</td>
                <td>No</td>
                <td>WorldClim, CHELSA</td>
            </tr>
            <tr>
                <td>3</td>
                <td>Wind</td>
                <td>Wind</td>
                <td><code>WIND_RASTER</code></td>
                <td>m/s (ortalama)</td>
                <td>No</td>
                <td>ERA5, MERRA-2</td>
            </tr>
            <tr>
                <td>4</td>
                <td>Elevation</td>
                <td>Elevation</td>
                <td><code>ELEVATION_RASTER</code></td>
                <td>m (above sea level)</td>
                <td>No</td>
                <td>SRTM, ASTER GDEM, EU-DEM</td>
            </tr>
            <tr>
                <td>5</td>
                <td>Slope</td>
                <td>Slope</td>
                <td><code>SLOPE_RASTER</code></td>
                <td>degrees (0–90°)</td>
                <td>No</td>
                <td>Derive from DEM in QGIS</td>
            </tr>
            <tr>
                <td>6</td>
                <td>Aspect</td>
                <td>Aspect</td>
                <td><code>ASPECT_RASTER</code></td>
                <td>degrees (0–360°)</td>
                <td>No</td>
                <td>Derive from DEM in QGIS</td>
            </tr>
            <tr>
                <td>7</td>
                <td>Land Cover / Land Use</td>
                <td>Land Cover / Land Use</td>
                <td><code>LAND_RASTER</code></td>
                <td>class code</td>
                <td><b>Yes 🏷</b></td>
                <td>CORINE, ESA CCI</td>
            </tr>
            <tr>
                <td>8</td>
                <td>Water Proximity</td>
                <td>Water Distance</td>
                <td><code>WATER_DISTANCE_RASTER</code></td>
                <td>m (to nearest water body)</td>
                <td>No</td>
                <td>HydroSHEDS, OpenStreetMap</td>
            </tr>
            <tr>
                <td>9</td>
                <td>Global Human Modification</td>
                <td>Global Human Modification Index (gHM)</td>
                <td><code>GHM_RASTER</code></td>
                <td>0 – 1 (dimensionless; 0 = natural, 1 = fully modified)</td>
                <td>No</td>
                <td>Kennedy et al. (2019) — Google Earth Engine: CSP/HM/GlobalHumanModification</td>
            </tr>
            <tr>
                <td>10</td>
                <td>NDVI (Vegetation Density)</td>
                <td>NDVI — Normalized Difference Vegetation Index</td>
                <td><code>NDVI_RASTER</code></td>
                <td>−1 … +1 (boyutsuz)</td>
                <td>No</td>
                <td>Sentinel-2, Landsat (Google Earth Engine)</td>
            </tr>

        </table>

        <h2>Variable Notes</h2>

        <h3>7 — Land Cover / Land Use (Land Cover/Use)</h3>
        <div class="warn">
            <b>Land Cover and Land Use are handled as a single raster</b>.
            Use a classification that includes both (e.g. CORINE Land Cover) if possible.
            Mark as Categorical — numeric class codes are meaningless;
            one-hot encoding is applied automatically.
        </div>

        <h3>10 — NDVI (Normalized Difference Vegetation Index)</h3>
        <div class="box">
            NDVI = (NIR − Red) / (NIR + Red).
            Can be generated in QGIS from Sentinel-2 or Landsat imagery via
            <b>Raster → Raster Calculator</b>.<br>
            Multi-temporal mean NDVI for large areas can be obtained via Google Earth Engine.
            High NDVI → dense vegetation → typically high recreation potential.
            <i>Kaynak: Rouse et al. (1974); Scowen et al. (2021).</i>
        </div>

        <h3>9 — Global Human Modification Index (gHM)</h3>
        <div class="box">
            The gHM raster (0–1) is available on Google Earth Engine: <code>CSP/HM/GlobalHumanModification</code>.<br>
            Reference: Kennedy et al. (2019), Global Ecology and Biogeography.
        </div>

        <h2>Data Compatibility</h2>
        <table>
            <tr><th>Rule</th><th>Description</th></tr>
            <tr><td><b>CRS</b></td>
                <td>All rasters must use the same projected CRS (e.g. EPSG:32636)</td></tr>
            <tr><td><b>Resolution</b></td>
                <td>Ideally identical pixel size. Resample to the coarser if different.</td></tr>
            <tr><td><b>Format</b></td>
                <td>GeoTIFF (.tif) recommended. Set NoData value to −9999 or NaN.</td></tr>
            <tr><td><b>Size</b></td>
                <td>Very large rasters may cause MemoryError. Clip the study area beforehand.</td></tr>
        </table>
        </body></html>"""

    # ------------------------------------------------------------------ #
    # 4. Methodology
    # ------------------------------------------------------------------ #

    def _methodology_html(self):
        return f"""<html><head>{self._base_css()}</head><body>
        <h1>🔬 Methodology</h1>

        <h2>Conceptual Framework</h2>
        <p>According to <b>Villamagna et al. (2013)</b>, ecosystem services comprise four components:</p>
        <table>
            <tr><th>Component</th><th>Definition</th><th>In this plugin</th></tr>
            <tr><td><b>Kapasite (Capacity)</b></td>
                <td>Maksimum biyofiziksel potansiyel</td>
                <td>Not modelled (use InVEST)</td></tr>
            <tr><td><b>Talep (Demand)</b></td>
                <td>Sosyoekonomik istek</td>
                <td>Represented by survey count</td></tr>
            <tr><td><b>Pressure</b></td>
                <td>Human use intensity</td>
                <td>KDE output</td></tr>
            <tr><td><b>Flow / Actual Use</b></td>
                <td>Realised service delivery</td>
                <td><b>ML model output</b></td></tr>
        </table>

        <h2>Activity Classification — CICES v5.1</h2>
        <p>Activities are mapped to <a href="https://cices.eu">CICES v5.1</a> sections:</p>
        <table>
            <tr><th>Activity</th><th>CICES Section</th><th>Sub-class</th></tr>
            <tr><td>hiking, camping, picnic, mountain_biking, swimming</td>
                <td>Cultural</td>
                <td>Physical &amp; Experiential Interactions</td></tr>
            <tr><td>wildlife_watching, photography</td>
                <td>Cultural</td>
                <td>Ruhsal &amp; Sembolik</td></tr>
            <tr><td>fishing</td>
                <td>Provisioning</td>
                <td>Biotic Resource Use</td></tr>
        </table>

        <h2>Spatial Cross-Validation</h2>
        <div class="warn">
            Standard random train/test split creates <b>optimistic bias</b> because
            nearby points share similar environmental conditions (spatial autocorrelation).
            EcoMap therefore uses:
        </div>
        <ul>
            <li><b>Spatial k-fold:</b> Points are grouped into geographic blocks;
                each fold uses spatially disjoint train/test sets</li>
            <li><b>Buffer separation:</b> Test points are excluded from training
                within a buffer radius to prevent data leakage</li>
        </ul>
        <p><i>Source: Roberts et al. (2017). Ecography, 40(8), 913–929.</i></p>

        <h2>Missing Data</h2>
        <p>EcoMap uses <b>median imputation</b> instead of listwise deletion
        (KNN imputation for ≤ 20% missing). A missing data report for each
        feature is written to the QGIS log.</p>

        <h2>Target Variable (Target Variable)</h2>
        <table>
            <tr><th>Option</th><th>Computation</th><th>When to use</th></tr>
            <tr><td><b>Actual Use</b></td>
                <td>Survey point count within the Target Radius</td>
                <td>When raw use intensity is desired</td></tr>
            <tr><td><b>Weighted Use</b></td>
                <td>Sum weighted by CICES intensity weights</td>
                <td>When the relative contribution of different activities matters</td></tr>
        </table>

        <h2>Model Options</h2>
        <table>
            <tr><th>Method</th><th>Advantages</th><th>Disadvantages</th></tr>
            <tr><td><b>Random Forest</b></td>
                <td>Robust to overfitting, interpretable feature importance</td>
                <td>Can be slow on large datasets</td></tr>
            <tr><td><b>XGBoost</b></td>
                <td>Generally higher accuracy, fast</td>
                <td>Requires hyperparameter tuning</td></tr>
            <tr><td><b>Both (Comparative)</b></td>
                <td>Compares both models, reports the best</td>
                <td>Double processing time</td></tr>
        </table>
        </body></html>"""

    # ------------------------------------------------------------------ #
    # 5. Troubleshooting
    # ------------------------------------------------------------------ #

    def _troubleshooting_html(self):
        return f"""<html><head>{self._base_css()}</head><body>
        <h1>🔧 Troubleshooting</h1>

        <div class="err">ImportError: No module named 'sklearn'</div>
        <div class="ok">
            Fix: <code>pip install scikit-learn pandas scipy numpy xgboost</code><br>
            From QGIS Python Console: run the same command via <b>Plugins → Python Console</b>.
        </div>

        <div class="err">ImportError: cannot import name 'QgsMapLayerComboBox' from 'qgis.core'</div>
        <div class="ok">
            <code>QgsMapLayerComboBox</code> is in <b>qgis.gui</b>, not qgis.core.
            Download the latest ZIP and reinstall the plugin.
        </div>

        <div class="err">TypeError: setAlignment — argument has unexpected type 'int'</div>
        <div class="ok">
            Qt6 does not accept raw integer alignment values.
            Download the latest ZIP and reinstall the plugin.
        </div>

        <div class="err">R² score too low (&lt; 0.4)</div>
        <div class="ok">
            <ul>
                <li>Collect more survey points (≥ 100 recommended)</li>
                <li>Add more environmental variables (especially NDVI and gHM)</li>
                <li>If spatial CV R² is much lower than holdout R²,
                    spatial autocorrelation is inflating the score —
                    the spatial CV score is the reliable estimate</li>
            </ul>
        </div>

        <div class="err">Spatial CV R² much lower than holdout R²</div>
        <div class="ok">
            This is expected and correct behaviour — it means your data has strong
            spatial autocorrelation. The spatial CV score is the reliable estimate.
            Roberts et al. (2017) recommend reporting the spatial CV score in publications.
        </div>

        <div class="err">Missing data warnings in log</div>
        <div class="ok">
            EcoMap applies median imputation automatically.
            If &gt; 20% of a feature is missing, consider removing that layer.
        </div>

        <div class="err">Raster not visible in layer list</div>
        <div class="ok">
            Load the layer into QGIS first, or use the <b>…</b> button next to the
            layer list in the Processing dialog to pick a .tif / .asc / .img file
            straight from disk.
        </div>

        <div class="err">MemoryError — large rasters</div>
        <div class="ok">
            Resample rasters to a coarser resolution or clip the study area in advance.
            <b>QGIS → Raster → Projections → Warp (Reproject)</b>
        </div>

        <div class="err">Land Cover and Land Use cannot be loaded separately</div>
        <div class="ok">
            These two variables are handled as <b>one raster (LAND_RASTER)</b>.
            A classification that includes both (e.g. CORINE Land Cover)
            is recommended.
        </div>

        <h2>Running the tests</h2>
        <pre>cd /path/to/ecomap
pytest tests/ -v --tb=short</pre>

        <h2>Support</h2>
        <ul>
            <li>GitHub Issues:
                <a href="https://github.com/omerorucu/ecomap/issues">
                Report an issue</a></li>
            <li>E-mail: omerorucu@sdu.edu.tr</li>
        </ul>
        </body></html>"""
