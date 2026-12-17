import numpy as np

from floodbrief.models.base import (
    DRY,
    MASK_DTYPE,
    NODATA,
    WATER,
    DetectionResult,
    FloodDetector,
    Scene,
)

DEFAULT_MIN_THRESHOLD_DB = -26.0
DEFAULT_MAX_THRESHOLD_DB = -16.0
DEFAULT_FALLBACK_THRESHOLD_DB = -20.0


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    """Otsu threshold of a 1-D array of finite values (here VH in dB)."""
    counts, edges = np.histogram(values, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2

    # split k: class 0 = bins [0, k], class 1 = bins [k+1, end]
    w0 = np.cumsum(counts)[:-1]
    w1 = counts.sum() - w0
    sum0 = np.cumsum(counts * centers)[:-1]
    sum1 = (counts * centers).sum() - sum0

    with np.errstate(divide="ignore", invalid="ignore"):
        between = w0 * w1 * (sum0 / w0 - sum1 / w1) ** 2
    between = np.nan_to_num(between, nan=-1.0)  # empty class: never chosen

    k = int(np.argmax(between))
    return float(edges[k + 1])  # boundary between bin k and bin k+1


class OtsuDetector(FloodDetector):
    """Water = valid pixels whose VH (dB) is below the image's Otsu threshold.
    The reference scene is substracted from result.
    """

    name = "otsu"

    def __init__(
        self,
        min_threshold_db: float = DEFAULT_MIN_THRESHOLD_DB,
        max_threshold_db: float = DEFAULT_MAX_THRESHOLD_DB,
        fallback_threshold_db: float = DEFAULT_FALLBACK_THRESHOLD_DB,
        bins: int = 256,
    ):
        self.min_threshold_db = min_threshold_db
        self.max_threshold_db = max_threshold_db
        self.fallback_threshold_db = fallback_threshold_db
        self.bins = bins

    def detect(self, scene: Scene, reference: Scene | None = None) -> DetectionResult:
        vh = scene.vh_db.values
        valid = scene.valid.values & np.isfinite(vh)

        codes = np.full(vh.shape, NODATA, dtype=MASK_DTYPE)
        otsu_db: float | None = None
        threshold: float | None = None
        fallback_used = False
        warnings: tuple[str, ...] = ()
        if valid.any():
            otsu_db = otsu_threshold(vh[valid], bins=self.bins)
            in_bounds = self.min_threshold_db <= otsu_db <= self.max_threshold_db
            threshold = self.fallback_threshold_db if (not in_bounds) else otsu_db
            if fallback_used:
                warnings = (
                    f"Otsu threshold {otsu_db:.2f} dB outside "
                    f"[{self.min_threshold_db}, {self.max_threshold_db}] dB: "
                    f"fallback {self.fallback_threshold_db} dB used",
                )
            codes[valid] = np.where(vh[valid] < threshold, WATER, DRY)

        return DetectionResult(
            mask=scene.vh_db.copy(data=codes).rename("water_mask"),
            detector=self.name,
            params={
                "min_threshold_db": self.min_threshold_db,
                "max_threshold_db": self.max_threshold_db,
                "fallback_threshold_db": self.fallback_threshold_db,
                "bins": self.bins,
            },
            diagnostics={
                "threshold_db": threshold,
                "otsu_threshold_db": otsu_db,
                "fallback_used": fallback_used,
                "n_valid": int(valid.sum()),
            },
            warnings=warnings,
        )
