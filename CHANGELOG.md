# Changelog

All notable changes to EcoMap are recorded here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/).

---

## [1.0.0] — 2026-08-29

First public release. Everything before this was local development.

### Tools

- **Ecosystem Service Use Intensity Analysis** (`ecomap:ecosystem_potential`) —
  models recreational use intensity (Actual Flow) from survey points and
  environmental rasters using Random Forest / XGBoost. Outputs a prediction
  raster, an optional uncertainty surface, an optional Area of Applicability
  mask, a performance report and a reusable `.pkl` model.
- **Density Analysis** (`ecomap:density_analysis`) — kernel density estimation of
  the survey points, with an optional relative hotspot (Z-score) layer. Points
  can be weighted by their CICES intensity weight.
- **Predict Similar Areas** (`ecomap:similar_areas_prediction`) — applies a saved
  model to a new extent, carrying its uncertainty and Area of Applicability
  forward, and optionally extracting the highest-scoring cells as points.

### Response variable

- The response may be a **measured field** of the survey table (counter readings,
  visit counts, track density), or a **neighbourhood density** of the survey
  points within a configurable target radius.
- A density response is a kernel smoother of the sample itself and therefore
  partly encodes the sampling design. The log and the report say which mode was
  used and warn accordingly.
- CICES v5.1 activity classification, with unmatched activity labels reported
  explicitly instead of silently defaulting to weight 1.0. **User-supplied weight
  tables** (`activity,weight` CSV) override the built-in intensity weights, which
  are indicative defaults with no empirical derivation.

### Predictors

- Ten named environmental variables, including NDVI and the Global Human
  Modification index (gHM).
- **Any number of additional covariate rasters.** Recreational use is dominated
  by accessibility, so distance to roads, trailheads, parking and settlements can
  be included. Additional layers are matched by layer name (`x_<layer_name>`)
  when the model is later applied to a new extent.
- Median imputation instead of listwise deletion, with a per-variable
  missing-data report.

### Validation and diagnostics

- **Buffered spatial train/test split** sized on the empirical variogram range of
  the response (pair-weighted exponential fit), rather than on the spacing of the
  survey. Nearest-neighbour, manual and no-buffer rules are also available. The
  buffer is reduced automatically if it would leave too little training data, and
  both the requested and the applied value are reported.
- **Spatial block cross-validation** on a block grid four times finer than the
  fold count, so the requested number of folds is actually produced
  (Roberts et al., 2017; Valavi et al., 2019).
- **Model selection uses the spatial CV score**, not the optimistic hold-out
  score; the gap between the two is reported as an explicit measure of optimism.
- **Permutation importance** on held-out data as the primary variable importance.
  Impurity-based importance is still printed, labelled as biased
  (Strobl et al., 2007).
- **Moran's I of the out-of-fold residuals**, with k-nearest-neighbour weights,
  z-score, p-value and an interpretation line.
- **Effective sample size warnings** when the buffered split leaves too few
  training points for a defensible management product.

### Honest maps

- **Uncertainty surface** from the spread of the individual forest trees.
- **Area of Applicability mask** (Meyer & Pebesma, 2021): cells whose conditions
  are unlike anything in the training data are flagged as extrapolation. The AOA
  reference travels inside the saved model and is applied by default when the
  model is transferred to a new extent.
- **Independent validation** of the prediction surface against an external
  observation set, reporting R², RMSE, MAE and Spearman's rho.
- Scott and Silverman bandwidth rules use the bivariate (d = 2) constants; the
  density output is sampled at pixel centres so it matches its own geotransform.

### Validation of inputs

- All rasters are checked for a shared grid (CRS, extent, cell size) before
  anything is computed.
- Survey coordinates are checked against the raster extent, which catches the
  common case of degree coordinates against a projected raster.
- Categorical flags apply only to rasters that were actually supplied.
- Prediction refuses to run when a variable used in training is missing.
- Empty prediction results, constant target variables and too-small training sets
  all produce explicit messages rather than tracebacks.

### Report

Structured in eight sections — response variable, predictors, validation design,
model performance, spatial diagnostics, variable importance, independent
validation, CICES classification — so that it can be attached to a manuscript as
supplementary material.

### Packaging

- Install folder and Processing provider id are both `ecomap`.
- Requires QGIS 3.28 or newer (scoped Qt enum API); Qt5 and Qt6 both supported.
- Translations: `i18n/ecomap_tr.ts` and `i18n/ecomap_en.ts`. Compile them with
  `python compile_translations.py` — the interface stays English until a `.qm`
  file exists.

### Known limitations

- Hyperparameters are not tuned; there is no nested cross-validation.
- The response is modelled with a regression forest, so a skewed count response
  is handled without a distributional model.
- Sensitivity of the results to the target radius and cell size must be explored
  by running the algorithm several times.
- `.qm` translation binaries are not shipped; they must be compiled locally
  (`lrelease` from Qt Linguist tools, e.g. `pip install pyside6-essentials`).
- The unit tests require `pytest`, which QGIS does not bundle.
- The prediction step holds every required raster in memory at once.
