import numpy as np
import xarray as xr


def to_db(linear: xr.DataArray) -> xr.DataArray:
    """Convert linear backscatter (power) to decibels.

    Non-positive values (nodata, zeros) have no logarithm: they become NaN.
    """
    return 10 * np.log10(linear.where(linear > 0))
