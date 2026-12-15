import xarray as xr

from floodbrief.data.utils import to_db


def get_validity_mask(img: xr.Dataset) -> xr.DataArray:
    mask = None
    for band in img.data_vars:
        band_valid = img[band] > 0
        mask = band_valid if mask is None else mask & band_valid
    return mask


# Equivalent number of looks of Sentinel-1 IW GRD (ESA spec ≈ 4.4).
# It sets how strong the speckle noise is assumed to be.
S1_ENL = 4.4


def _local_mean(arr: xr.DataArray, size: int) -> xr.DataArray:
    """Mean over a size x size window, ignoring NaN (invalid pixels)."""
    return arr.rolling(y=size, x=size, center=True, min_periods=1).mean()


def lee_filter(
    band: xr.DataArray, valid: xr.DataArray, size: int = 5, enl: float = S1_ENL
) -> xr.DataArray:
    """Lee speckle filter on linear backscatter, using valid pixels only.

    Each pixel is pulled towards its local mean, more strongly where the
    window looks homogeneous (variance close to pure speckle).
    """
    x = band.where(valid)  # invalid -> NaN, ignored below
    mean = _local_mean(x, size)
    var = (_local_mean(x**2, size) - mean**2).clip(min=0)

    cu2 = 1.0 / enl  # speckle variation coefficient²
    signal_var = ((var - mean**2 * cu2) / (1 + cu2)).clip(min=0)
    weight = (signal_var / var).where(var > 0, 0.0)  # 0 = full smoothing, 1 = none

    filtered = mean + weight * (x - mean)
    return filtered.where(valid)  # keep invalid pixels as NaN


def median_filter(
    band: xr.DataArray, valid: xr.DataArray, size: int = 5
) -> xr.DataArray:
    """Simpler alternative: local median of the valid pixels."""
    x = band.where(valid)
    return x.rolling(y=size, x=size, center=True, min_periods=1).median().where(valid)


def no_filter(band: xr.DataArray, valid: xr.DataArray) -> xr.DataArray:
    """No speckle reduction: only blank out the invalid pixels."""
    return band.where(valid)


# Filters selectable by name (e.g. from a config file).
SPECKLE_FILTERS = {
    "none": no_filter,
    "lee": lee_filter,
    "median": median_filter,
}


def despeckle(
    img: xr.Dataset, valid: xr.DataArray, method: str = "lee", **params
) -> xr.Dataset:
    """Apply a speckle filter to every band of the dataset.

    `method` is a key of SPECKLE_FILTERS; `params` (e.g. size=5, enl=4.4)
    are passed on to the chosen filter.
    """
    try:
        speckle_filter = SPECKLE_FILTERS[method]
    except KeyError:
        raise ValueError(
            f"Unknown speckle filter {method!r}, expected one of {list(SPECKLE_FILTERS)}"
        ) from None
    return img.map(lambda band: speckle_filter(band, valid, **params))


def run_preprocessing(
    img: xr.Dataset, method: str = "lee", **params
) -> tuple[xr.Dataset, xr.DataArray]:
    """Validity mask -> speckle filter (linear) -> dB.

    `method="none"` skips the speckle filter (raw image in dB).
    Returns the image in dB (NaN on invalid pixels) and the validity mask.
    """
    valid_mask = get_validity_mask(img)
    filtered_img = despeckle(img, valid_mask, method, **params)
    return to_db(filtered_img), valid_mask
