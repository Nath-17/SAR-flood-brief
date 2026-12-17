from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import xarray as xr

# Mask encoding, fixed once and for all (post-processing, API, evaluation).
DRY = 0
WATER = 1
NODATA = 255  # no measurement: must never be counted as dry
MASK_DTYPE = np.uint8


@dataclass(frozen=True)
class Scene:
    """Output of the preprocessing step, as seen by a detector."""

    vh_db: xr.DataArray
    valid: xr.DataArray

    @classmethod
    def from_preprocessing(
        cls, img_db: xr.Dataset, valid: xr.DataArray, band: str = "vh"
    ) -> "Scene":
        """Build a Scene from the output of `run_preprocessing`."""
        return cls(vh_db=img_db[band], valid=valid)


@dataclass(frozen=True)
class DetectionResult:
    """Mask produced by a detector, plus where it comes from."""

    mask: xr.DataArray
    detector: str
    params: Mapping[str, Any] = field(default_factory=dict)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()


class FloodDetector(ABC):
    """Base class of flood detectors."""

    name: str

    @abstractmethod
    def detect(
        self, scene: Scene, reference: Scene | None = None
    ) -> DetectionResult: ...
