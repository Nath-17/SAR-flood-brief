import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import ListedColormap

from floodbrief.data.stac_import import ImagePair
from floodbrief.models.base import NODATA, WATER, DetectionResult, Scene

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


MASK_CMAP = ListedColormap(["tan", "royalblue"])  # 0 = dry, 1 = water
NODATA_COLOR = "lightgray"


def plot_detection(
    before: tuple[Scene, DetectionResult],
    after: tuple[Scene, DetectionResult],
    pair: ImagePair,
    title: str,
) -> plt.Figure:
    """2 x 3 grid: for the before and after images, VH in dB, the VH histogram
    with the detection threshold, and the water mask (gray = invalid).
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    vmin, vmax = DB_RANGE["vh"]

    rows = [("before", pair.before.date, *before), ("after", pair.after.date, *after)]
    for (ax_img, ax_hist, ax_mask), (label, day, scene, result) in zip(
        axes, rows, strict=True
    ):
        scene.vh_db.plot.imshow(
            ax=ax_img, cmap="gray", vmin=vmin, vmax=vmax, cbar_kwargs={"label": "dB"}
        )
        ax_img.set_title(f"VH {label} ({day})")

        threshold = result.diagnostics.get("threshold_db")
        values = scene.vh_db.values[scene.valid.values]
        values = values[np.isfinite(values)]
        ax_hist.hist(values, bins=200, range=(vmin, vmax), color="gray")
        if threshold is not None:
            ax_hist.axvline(threshold, color="royalblue", lw=2)
            ax_hist.set_title(f"VH histogram, {result.detector} = {threshold:.2f} dB")
        ax_hist.set_xlabel("dB")

        mask = result.mask
        n_valid = int((mask != NODATA).sum())
        water_pct = 100 * int((mask == WATER).sum()) / max(n_valid, 1)
        mask.where(mask != NODATA).plot.imshow(
            ax=ax_mask, cmap=MASK_CMAP, vmin=0, vmax=1, add_colorbar=False
        )
        ax_mask.set_facecolor(NODATA_COLOR)
        ax_mask.set_title(f"{result.detector} mask {label}: {water_pct:.1f} % water")

        for ax in (ax_img, ax_mask):
            ax.set_aspect("equal")
            ax.ticklabel_format(style="plain", useOffset=False)  # UTM metres
            ax.set_xlabel("")
            ax.set_ylabel("")

    orbit = f"{pair.after.orbit_state} orbit {pair.after.relative_orbit}"
    fig.suptitle(f"{title} - Sentinel-1 RTC, {orbit}")
    return fig
