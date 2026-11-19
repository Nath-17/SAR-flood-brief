from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta

import odc.stac
import planetary_computer
import pystac
import pystac_client
import xarray as xr
from shapely.geometry import Polygon, box, shape
from shapely.ops import unary_union

CATALOG_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-1-rtc"
DEFAULT_BANDS = ("vv", "vh")

# lon_min, lat_min, lon_max, lat_max (EPSG:4326)
BBox = tuple[float, float, float, float]


class NoPairFoundError(Exception):
    """No valid before/after pair for the given AOI and date."""


@dataclass(frozen=True)
class Acquisition:
    """Items of one satellite pass over the AOI."""

    orbit_state: str
    relative_orbit: int
    date: date
    items: tuple[pystac.Item, ...]
    coverage: float  # fraction of the AOI covered by the union of footprints


@dataclass(frozen=True)
class ImagePair:
    before: Acquisition
    after: Acquisition


def search_s1(bbox: BBox, start: date, end: date) -> list[pystac.Item]:
    """Search items intersecting the AOI between two dates."""
    catalog = pystac_client.Client.open(
        CATALOG_URL,
        modifier=planetary_computer.sign_inplace,
    )
    search = catalog.search(
        collections=[COLLECTION],
        bbox=bbox,
        datetime=f"{start.isoformat()}/{end.isoformat()}",
    )
    return list(search.items())


def load_acquisition(
    acq: Acquisition,
    bbox: BBox,
    resolution: float = 10.0,
    bands: tuple[str, ...] = DEFAULT_BANDS,
) -> xr.Dataset:
    """Load the AOI pixels of one acquisition.

    Slices of the same pass are mosaicked into one image. Values are
    gamma0 backscatter in linear power, in the native UTM CRS of the items.
    """
    ds = odc.stac.load(
        list(acq.items),
        bands=list(bands),
        bbox=bbox,
        resolution=resolution,
        groupby="solar_day",  # mosaic the slices of the same pass
        patch_url=planetary_computer.sign,  # (re)sign URLs: SAS tokens expire
    )
    if ds.sizes["time"] != 1:
        raise ValueError(f"Expected a single pass, got {ds.sizes['time']} dates")
    return ds.isel(time=0)


def _coverage(items: list[pystac.Item], aoi: Polygon) -> float:
    union = unary_union([shape(item.geometry) for item in items])
    return union.intersection(aoi).area / aoi.area


def group_acquisitions(items: list[pystac.Item], bbox: BBox) -> list[Acquisition]:
    """Group items by (orbit_state, relative_orbit, date) and compute AOI coverage."""
    # Grouping by UTC date assumes a pass never crosses midnight UTC.
    # True over France: passes happen around 06:00 and 17:30 UTC.
    aoi = box(*bbox)

    groups: dict[tuple[str, int, date], list[pystac.Item]] = defaultdict(list)
    for item in items:
        key = (
            item.properties["sat:orbit_state"],
            item.properties["sat:relative_orbit"],
            item.datetime.date(),
        )
        groups[key].append(item)

    acquisitions = [
        Acquisition(
            orbit_state=orbit_state,
            relative_orbit=relative_orbit,
            date=day,
            items=tuple(group),
            coverage=_coverage(group, aoi),
        )
        for (orbit_state, relative_orbit, day), group in groups.items()
    ]
    return sorted(acquisitions, key=lambda acq: acq.date)


def select_pair(
    acquisitions: list[Acquisition],
    event_date: date,
    min_coverage: float = 0.95,
    max_delay_days: int = 12,
) -> ImagePair:
    """Pick the before/after pair whose 'after' image is closest to event_date.

    Both images must come from the same orbit (same viewing geometry) and
    cover at least `min_coverage` of the AOI.
    """
    valid = [acq for acq in acquisitions if acq.coverage >= min_coverage]

    by_orbit: dict[tuple[str, int], list[Acquisition]] = defaultdict(list)
    for acq in valid:
        by_orbit[(acq.orbit_state, acq.relative_orbit)].append(acq)

    latest_after = event_date + timedelta(days=max_delay_days)
    candidates: list[ImagePair] = []
    for orbit_acqs in by_orbit.values():
        orbit_acqs.sort(key=lambda acq: acq.date)
        befores = [acq for acq in orbit_acqs if acq.date < event_date]
        afters = [acq for acq in orbit_acqs if event_date <= acq.date <= latest_after]
        if befores and afters:
            candidates.append(ImagePair(before=befores[-1], after=afters[0]))

    if not candidates:
        raise NoPairFoundError(
            f"No Sentinel-1 pair covering >= {min_coverage:.0%} of the AOI "
            f"within {max_delay_days} days after {event_date}"
        )

    # smallest delay after the event, ties broken by best coverage
    return min(
        candidates,
        key=lambda pair: (pair.after.date - event_date, -pair.after.coverage),
    )
