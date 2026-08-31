# 🌿 EcoMap — Ecosystem Service Use Intensity Mapper

**EcoMap** is a QGIS plugin for mapping recreational ecosystem service **use intensity** (Actual Flow) using machine learning. It is aligned with the [CICES v5.1](https://cices.eu) classification framework and follows best practices for spatial modelling.

> **Version:** 1.0.0 &nbsp;·&nbsp; see [CHANGELOG.md](CHANGELOG.md)  
> **Author:** Ömer K. ÖRÜCÜ — Süleyman Demirel University  
> **Contact:** omerorucu@sdu.edu.tr  
> **License:** GNU GPL v2  
> **QGIS:** 3.28+ (Qt5 & Qt6)

---

## Features

| Tool | Description |
|---|---|
| **Use Intensity Analysis** | Random Forest / XGBoost with spatial cross-validation. Outputs a use intensity raster. |
| **Density Analysis** | KDE-based point density map (Scott 1992 / Silverman 1986). Optional Z-score hotspot layer. |
| **Predict Similar Areas** | Applies a trained model to a new spatial extent; identifies high-potential areas via threshold. |

### Key methodological choices
- **Spatial cross-validation** (Roberts et al., 2017) — prevents optimistic bias from spatial autocorrelation
- **CICES v5.1** activity classification — conceptual consistency between activity types
- **Global Human Modification Index (gHM)** — continuous 0–1 anthropogenic pressure layer (Kennedy et al., 2019)
- **Median imputation** instead of listwise deletion for missing raster values

---

## Installation

1. Download `ecomap-1.0.0.zip`
2. QGIS → **Plugins → Manage and Install Plugins → Install from ZIP**
3. Browse to the downloaded ZIP and click **Install Plugin**

The plugin folder must be named **`ecomap`** — the Processing provider id
(`ecomap:ecosystem_potential`, `ecomap:density_analysis`,
`ecomap:similar_areas_prediction`) is tied to it.

Requires **QGIS 3.28 or newer** (scoped Qt enum API).

### Translations

`.ts` sources live in `i18n/`. Compile them to `.qm` before use:

```bash
python compile_translations.py
```

This needs `lrelease` (Qt Linguist tools; `pip install pyside6-essentials`
provides `pyside6-lrelease`). Without a `.qm` file the interface stays English.

### Python dependencies

```bash
pip install scikit-learn xgboost scipy pandas numpy
```

Or from the QGIS Python Console:

```python
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install",
    "scikit-learn", "xgboost", "scipy", "pandas", "numpy"])
```

---

## Input Data

| # | Variable | Parameter Key | Unit | Source |
|---|---|---|---|---|
| 1 | Temperature | `TEMPERATURE_RASTER` | °C | WorldClim, Copernicus |
| 2 | Precipitation | `PRECIPITATION_RASTER` | mm | WorldClim |
| 3 | Wind | `WIND_RASTER` | m/s | ERA5 |
| 4 | Elevation | `ELEVATION_RASTER` | m | SRTM, Copernicus DEM |
| 5 | Slope | `SLOPE_RASTER` | ° | Derived from DEM |
| 6 | Aspect | `ASPECT_RASTER` | ° | Derived from DEM |
| 7 | Land Cover / Land Use | `LAND_RASTER` | class code | CORINE, ESA CCI |
| 8 | Water Proximity | `WATER_DISTANCE_RASTER` | m | HydroSHEDS, OSM |
| 9 | Global Human Modification | `GHM_RASTER` | 0–1 | Kennedy et al. (2019) — GEE: `CSP/HM/GlobalHumanModification` |
| 10 | NDVI | `NDVI_RASTER` | −1…+1 | Sentinel-2, Landsat (GEE) |

All rasters must share **one grid**: same projected CRS (e.g. EPSG:32636, metres),
same extent and same cell size — use *Raster → Align Rasters* if they do not.
The survey `X`/`Y` coordinates must be in that same CRS; the plugin stops with an
explicit message when fewer than half the points fall inside the raster extent.

---

## Quick Start

1. Prepare a **survey CSV** with columns: `X`, `Y`, `activity`
2. Load or select raster layers for the desired variables
3. Open **EcoMap → Use Intensity Analysis**
4. Keep **Spatial Cross-Validation** enabled (recommended)
5. Set the **Target Radius** to match your survey spacing — it defines the
   response variable (points, or CICES-weighted sum, within that radius)
6. Run — review the performance report; save the `.pkl` model
7. Optionally run **Predict Similar Areas** with the saved model

Minimum: **≥ 30 survey points** for meaningful spatial CV; ≥ 100 for publication-quality results.

### Scientific reporting

EcoMap is built so that the figures a reviewer asks for come out of the run
itself rather than a separate script:

| Output | Answers the question |
|---|---|
| Spatial CV R2 and the gap to hold-out R2 | how much apparent skill was spatial autocorrelation? |
| Moran's I of out-of-fold residuals | is spatial structure left unexplained? |
| Permutation importance | which predictors actually carry signal? |
| Uncertainty raster | where does the model disagree with itself? |
| Area of Applicability mask | where is the model extrapolating? |
| Independent validation block | does the map match observations it never saw? |

Two design choices matter most for defensibility:

- **The response.** By default it is the count (or CICES-weighted sum) of survey
  points within the target radius - a kernel density of the sample, which partly
  encodes where you surveyed. If you have a measured response, name that column
  in *Measured Response Field* and the radius is ignored.
- **Accessibility.** Recreational use is driven by access. Supply distance to
  roads, trailheads, parking and settlements through *Additional Covariate
  Rasters*.

### Validation design

- **Buffered train/test split** — test points are surrounded by a buffer and any
  training point inside it is dropped. The buffer defaults to twice the median
  nearest-neighbour distance, and is **reduced automatically** if it would leave
  less than half of the candidate training points. The applied buffer and the
  number of excluded points are printed in the log and written to the report.
- **Spatial block cross-validation** — points are grouped into a block grid
  (four blocks per fold) and whole blocks are assigned to folds, so the requested
  number of folds is actually produced.
- **Model selection** uses the spatial CV score, not the optimistic hold-out score.
- The **hotspot layer is a Z-score** of the density surface: a descriptive measure
  of relative intensity, *not* a test of statistical significance (use Getis-Ord Gi*
  for that).

---

## Conceptual Framework

Following **Villamagna et al. (2013)**, ecosystem services comprise four components:

| Component | Definition | In EcoMap |
|---|---|---|
| Capacity | Biophysical potential | Not modelled (use InVEST) |
| Demand | User need / willingness | Survey count |
| Pressure | Human use intensity | KDE output |
| **Flow / Actual Use** | Realised service delivery | **ML model output** |

> ⚠ EcoMap models **Actual Use Intensity**, not biophysical supply/capacity.  
> For supply-side modelling combine with [InVEST](https://naturalcapitalproject.stanford.edu/software/invest) or [ARIES](https://aries.integratedmodelling.org).

---

## References

- Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
- Chen & Guestrin (2016). XGBoost. *KDD '16*. doi:10.1145/2939672.2939785
- Haines-Young & Potschin (2018). CICES v5.1. [cices.eu](https://cices.eu)
- Kennedy et al. (2019). Managing the middle: a shift in conservation priorities based on the global human modification gradient. *Global Change Biology*, 25(3), 811–826.
- Meyer, H. & Pebesma, E. (2021). Predicting into unknown space? *Methods in Ecology and Evolution*, 12(9), 1620–1633.
- Roberts et al. (2017). Cross-validation strategies. *Ecography*, 40(8), 913–929.
- Strobl et al. (2007). Bias in random forest variable importance measures. *BMC Bioinformatics*, 8, 25.
- Valavi et al. (2019). blockCV. *Methods in Ecology and Evolution*, 10(2), 225–232.
- Villamagna et al. (2013). Capacity, pressure, demand, and flow. *Ecological Complexity*, 15, 114–121.

---

## Project layout

```
ecomap/
├── __init__.py              # classFactory + __version__
├── ecomap_plugin.py         # EcoMapPlugin  — menu, toolbar, translator
├── ecomap_provider.py       # EcoMapProvider — Processing provider "ecomap"
├── metadata.txt             # QGIS plugin metadata (version lives here too)
├── algorithms/              # the three Processing algorithms
├── dialogs/                 # two-column launcher dialogs + help
├── utils/                   # raster I/O, spatial validation, CICES framework
│   └── diagnostics.py       # Moran's I, variogram, permutation importance, AOA
├── i18n/                    # ecomap_tr.ts / ecomap_en.ts
├── icons/
└── tests/                   # pytest unit tests
```

## License

GNU General Public License v2.0 — see [LICENSE](LICENSE)
