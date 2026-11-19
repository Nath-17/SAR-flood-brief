"""Manual check: which before/after pair does select_pair pick for our AOI?"""

import json
from datetime import date
from pathlib import Path

from shapely.geometry import box, shape

from floodbrief.data.stac_import import group_acquisitions, search_s1, select_pair

BBOX = (1.69, 50.634374, 1.770859, 50.737873)
EVENT_DATE = date(2023, 11, 7)

items = search_s1(BBOX, start=date(2023, 10, 1), end=date(2023, 11, 20))
print(f"{len(items)} items found\n")

acquisitions = group_acquisitions(items, BBOX)
for acq in acquisitions:
    print(
        f"{acq.date}  {acq.orbit_state:<10} orbit {acq.relative_orbit:>3}  "
        f"{len(acq.items)} slice(s)  coverage {acq.coverage:.2f}"
    )

pair = select_pair(acquisitions, EVENT_DATE)
print(f"\nBEFORE: {pair.before.date}  orbit {pair.before.relative_orbit}")
print(f"AFTER:  {pair.after.date}  orbit {pair.after.relative_orbit}")


target = next(
    acq for acq in acquisitions if acq.relative_orbit == 110 and acq.date == EVENT_DATE
)
footprint = shape(target.items[0].geometry)
covered = footprint.intersection(box(*BBOX))

print(f"\nOrbit 110 footprint bounds:   {footprint.bounds}")
print(f"Covered part of AOI (bounds): {covered.bounds}")

# Export the footprint to open it in QGIS next to the EMSR706 AOI
out = Path("data/footprint_orbit110_20231107.geojson")
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(target.items[0].geometry))
print(f"Footprint saved to {out}")
