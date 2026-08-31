"""
Raster Utility Functions
Shared helper functions for raster I/O, value extraction, validation and saving.
Addresses code duplication (DRY) found in all three algorithm files.
"""

import numpy as np
from osgeo import gdal

# Shared raster parameter constants for all algorithms.
# Order matters: it defines the canonical feature order used by every algorithm.
RASTER_PARAMS = {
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

# Geotransform tolerance when comparing grids (fraction of a pixel)
_GT_TOLERANCE = 1e-6


def resolve_raster_source(layer_or_path):
    """
    Normalises parameterValues() output:
      • QgsRasterLayer  → returns directly
      • str (file path)  → loads as QgsRasterLayer
      • None            → returns None

    Parameters
    ----------
    layer_or_path : QgsRasterLayer | str | None

    Returns
    -------
    QgsRasterLayer | None
    """
    if layer_or_path is None:
        return None
    # Already a layer object — return directly
    try:
        from qgis.core import QgsRasterLayer
        if isinstance(layer_or_path, QgsRasterLayer):
            return layer_or_path if layer_or_path.isValid() else None
    except ImportError:
        pass
    # String → load QgsRasterLayer from file path
    if isinstance(layer_or_path, str) and layer_or_path.strip():
        from qgis.core import QgsRasterLayer
        import os
        name = os.path.splitext(os.path.basename(layer_or_path))[0]
        layer = QgsRasterLayer(layer_or_path, name)
        return layer if layer.isValid() else None
    return None


def extract_raster_values(raster_layer, x_coords, y_coords):
    """
    Extract raster values at given coordinates.

    Coordinates are assumed to be in the raster's own CRS; use
    ``check_points_within_raster()`` beforehand to verify this.

    Parameters
    ----------
    raster_layer : QgsRasterLayer
    x_coords : array-like
    y_coords : array-like

    Returns
    -------
    np.ndarray : Values at coordinates (NaN = invalid / outside)
    """
    try:
        dataset = gdal.Open(raster_layer.source())
    except RuntimeError:
        dataset = None
    if dataset is None:
        return np.full(len(x_coords), np.nan)

    band = dataset.GetRasterBand(1)
    gt = dataset.GetGeoTransform()
    nodata = band.GetNoDataValue()
    x_size = dataset.RasterXSize
    y_size = dataset.RasterYSize

    values = []
    for x, y in zip(x_coords, y_coords):
        if not (np.isfinite(x) and np.isfinite(y)):
            values.append(np.nan)
            continue
        # floor(), not int(): int() truncates towards zero, so points just
        # outside the north/west edge (-0.4) would wrongly map to pixel 0.
        px = int(np.floor((x - gt[0]) / gt[1]))
        py = int(np.floor((y - gt[3]) / gt[5]))
        if 0 <= px < x_size and 0 <= py < y_size:
            value = band.ReadAsArray(px, py, 1, 1)[0, 0]
            if nodata is not None and value == nodata:
                value = np.nan
        else:
            value = np.nan
        values.append(value)

    dataset = None
    return np.array(values, dtype=float)


def save_raster(output_path, data, geotransform, projection, description='', nodata=-9999):
    """
    Save a NumPy array as GeoTIFF.

    Parameters
    ----------
    output_path : str
    data : np.ndarray  (2D)
    geotransform : tuple   (gdal geotransform)
    projection : str       (WKT)
    description : str
    nodata : float
    """
    driver = gdal.GetDriverByName('GTiff')
    y_size, x_size = data.shape
    out_ds = driver.Create(output_path, x_size, y_size, 1, gdal.GDT_Float32)
    if out_ds is None:
        raise ValueError(f'Cannot create output raster: {output_path}')
    out_ds.SetGeoTransform(geotransform)
    out_ds.SetProjection(projection)

    band = out_ds.GetRasterBand(1)
    band.WriteArray(data.astype(np.float32))
    band.SetNoDataValue(nodata)
    if description:
        band.SetDescription(description)

    out_ds.FlushCache()
    out_ds = None


def get_raster_info(raster_layer):
    """
    Return basic information from a raster layer.

    Returns
    -------
    dict: keys → gt, proj, x_size, y_size, x_min, y_max, x_max, y_min, cell_size
    """
    try:
        ds = gdal.Open(raster_layer.source())
    except RuntimeError as e:
        raise ValueError(f'Cannot open raster: {e}') from e
    if ds is None:
        raise ValueError(f'Cannot open raster: {raster_layer.source()}')
    gt = ds.GetGeoTransform()
    proj = ds.GetProjection()
    x_size = ds.RasterXSize
    y_size = ds.RasterYSize
    ds = None

    x_min = gt[0]
    y_max = gt[3]
    x_max = x_min + gt[1] * x_size
    y_min = y_max + gt[5] * y_size
    cell_size = abs(gt[1])

    return {
        'gt': gt,
        'proj': proj,
        'x_size': x_size,
        'y_size': y_size,
        'x_min': x_min,
        'y_max': y_max,
        'x_max': x_max,
        'y_min': y_min,
        'cell_size': cell_size,
    }


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #

def describe_grid(info):
    """Short human-readable grid description, for error messages."""
    return (f'{info["x_size"]}x{info["y_size"]} px, '
            f'cell {info["cell_size"]:.4g}, '
            f'origin ({info["gt"][0]:.4g}, {info["gt"][3]:.4g})')


def check_grid_compatible(reference_info, other_info, reference_name, other_name):
    """
    Verify that two rasters share the same grid (size, geotransform, CRS).

    All algorithms stack rasters cell-by-cell, so a mismatch produces either a
    numpy shape error or — worse — silently misaligned predictions.

    Returns
    -------
    str | None : error message, or None when the grids match.
    """
    if (reference_info['x_size'] != other_info['x_size'] or
            reference_info['y_size'] != other_info['y_size']):
        return (f"'{other_name}' grid does not match '{reference_name}': "
                f"{describe_grid(other_info)} vs {describe_grid(reference_info)}")

    for i, (a, b) in enumerate(zip(reference_info['gt'], other_info['gt'])):
        scale = max(abs(reference_info['gt'][1]), abs(reference_info['gt'][5]), 1.0)
        if abs(a - b) > _GT_TOLERANCE * scale:
            return (f"'{other_name}' is not aligned with '{reference_name}' "
                    f"(geotransform element {i}): "
                    f"{describe_grid(other_info)} vs {describe_grid(reference_info)}")

    ref_proj = (reference_info['proj'] or '').strip()
    oth_proj = (other_info['proj'] or '').strip()
    if ref_proj and oth_proj and ref_proj != oth_proj:
        return (f"'{other_name}' has a different CRS than '{reference_name}'. "
                f"Reproject all layers to a common projected CRS first.")

    return None


def check_points_within_raster(info, x_coords, y_coords, min_fraction=0.5):
    """
    Sanity-check that survey coordinates are expressed in the raster CRS.

    Returns
    -------
    (fraction_inside, message_or_None)
    """
    x = np.asarray(x_coords, dtype=float)
    y = np.asarray(y_coords, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    if not finite.any():
        return 0.0, 'Survey coordinates contain no valid numeric values.'

    x, y = x[finite], y[finite]
    x_lo, x_hi = min(info['x_min'], info['x_max']), max(info['x_min'], info['x_max'])
    y_lo, y_hi = min(info['y_min'], info['y_max']), max(info['y_min'], info['y_max'])
    inside = (x >= x_lo) & (x <= x_hi) & (y >= y_lo) & (y <= y_hi)
    fraction = float(inside.mean())

    if fraction < min_fraction:
        return fraction, (
            f'Only {fraction:.0%} of the survey points fall inside the raster extent '
            f'(X {x_lo:.6g}…{x_hi:.6g}, Y {y_lo:.6g}…{y_hi:.6g}). '
            f'Survey X/Y are most likely in a different CRS than the rasters, or the '
            f'X/Y field names are swapped. Reproject the survey coordinates to the '
            f'raster CRS before running.'
        )
    return fraction, None


# --------------------------------------------------------------------------- #
# Shared raster stack loader
# --------------------------------------------------------------------------- #

def read_raster_array(raster_layer):
    """Read band 1 as float32 with nodata converted to NaN. Returns None on failure."""
    try:
        ds = gdal.Open(raster_layer.source())
    except RuntimeError:
        ds = None
    if ds is None:
        return None
    band = ds.GetRasterBand(1)
    arr = band.ReadAsArray()
    if arr is None:
        ds = None
        return None
    arr = arr.astype(np.float32)
    nodata = band.GetNoDataValue()
    if nodata is not None:
        arr[arr == nodata] = np.nan
    ds = None
    return arr


def load_raster_stack(layers_by_name, feature_order, feedback=None):
    """
    Load a set of rasters into one aligned (n_features, rows, cols) stack.

    This is the single implementation shared by every algorithm; it guarantees
    that ``base_names`` always matches the array order — the earlier per-algorithm
    copies could silently drop a name when the first layer was missing, shifting
    every subsequent feature column.

    Parameters
    ----------
    layers_by_name : dict  {feature_name: QgsRasterLayer | None}
    feature_order : list[str]
        Names to load, in the canonical order. Names absent from
        ``layers_by_name`` (or mapped to None) are reported as missing.
    feedback : QgsProcessingFeedback, optional

    Returns
    -------
    dict with keys:
        stack        : np.ndarray (n_features, y_size, x_size) — NaN plane per missing layer
        base_names   : list[str]  — same length/order as stack's first axis
        missing      : list[str]  — names with no usable raster
        info         : dict       — grid info of the first valid raster
        reference    : QgsRasterLayer — first valid raster

    Raises
    ------
    ValueError : no valid raster at all, or grids not aligned.
    """
    reference = None
    info = None
    reference_name = None
    arrays = {}
    missing = []

    # First pass: read every available raster and validate alignment.
    for name in feature_order:
        layer = layers_by_name.get(name)
        if layer is None:
            missing.append(name)
            if feedback:
                feedback.pushWarning(f'  x {name} (not provided)')
            continue

        this_info = get_raster_info(layer)
        if info is None:
            reference, info, reference_name = layer, this_info, name
        else:
            problem = check_grid_compatible(info, this_info, reference_name, name)
            if problem:
                raise ValueError(problem)

        arr = read_raster_array(layer)
        if arr is None:
            missing.append(name)
            if feedback:
                feedback.pushWarning(f'  x {name} (could not be read)')
            continue

        arrays[name] = arr
        if feedback:
            feedback.pushInfo(f'  + {name}')

    if info is None:
        raise ValueError('At least one raster layer is required.')

    # Second pass: build the stack in canonical order, NaN plane for missing ones.
    stack = []
    base_names = []
    for name in feature_order:
        if name in arrays:
            stack.append(arrays[name])
        else:
            stack.append(np.full((info['y_size'], info['x_size']), np.nan, dtype=np.float32))
        base_names.append(name)

    return {
        'stack': np.stack(stack, axis=0),
        'base_names': base_names,
        'missing': missing,
        'info': info,
        'reference': reference,
    }
