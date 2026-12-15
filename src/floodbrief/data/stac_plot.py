import matplotlib.pyplot as plt
import xarray as xr

from floodbrief.data.stac_import import ImagePair

# Same display range for "before" and "after": otherwise the comparison is meaningless
DB_RANGE = {"vv": (-25.0, 0.0), "vh": (-30.0, -5.0)}
DIFF_RANGE = 10.0  # dB, symmetric around 0


def plot_pair(
    before: xr.Dataset,
    after: xr.Dataset,
    pair: ImagePair,
    title: str,
) -> plt.Figure:
    """2 x 3 grid: for VV and VH, the before image, the after image and their difference.

    Images are expected in dB (see preprocessing.run_preprocessing).
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)

    for row, band in zip(axes, ("vv", "vh"), strict=True):
        before_db = before[band]
        after_db = after[band]
        vmin, vmax = DB_RANGE[band]
        name = band.upper()
        panels = [
            (before_db, f"{name} before ({pair.before.date})", "gray", vmin, vmax),
            (after_db, f"{name} after ({pair.after.date})", "gray", vmin, vmax),
            # Red = candidate new water
            (
                after_db - before_db,
                f"{name} after - before",
                "RdBu",
                -DIFF_RANGE,
                DIFF_RANGE,
            ),
        ]
        for ax, (data, label, cmap, lo, hi) in zip(row, panels, strict=True):
            data.plot.imshow(
                ax=ax, cmap=cmap, vmin=lo, vmax=hi, cbar_kwargs={"label": "dB"}
            )
            ax.set_title(label)
            ax.set_aspect("equal")
            ax.ticklabel_format(style="plain", useOffset=False)  # UTM metres
            ax.set_xlabel("")
            ax.set_ylabel("")

    orbit = f"{pair.after.orbit_state} orbit {pair.after.relative_orbit}"
    fig.suptitle(f"{title} - Sentinel-1 RTC, {orbit}")
    return fig
