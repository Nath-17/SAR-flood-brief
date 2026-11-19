from dataclasses import dataclass
from datetime import date
from pathlib import Path

from floodbrief.data.stac_import import (
    BBox,
    group_acquisitions,
    load_acquisition,
    search_s1,
    select_pair,
)
from floodbrief.data.stac_plot import plot_pair


@dataclass(frozen=True)
class CaseStudy:
    name: str
    bbox: BBox
    event_date: date  # date of the reference (ground truth) image
    search_start: date
    search_end: date


PAS_DE_CALAIS_2023 = CaseStudy(
    name="EMSR706 - Liane valley, Pas-de-Calais",
    # TODO: replace with the final AOI (inside the orbit 110 swath and EMSR706 AOI)
    bbox=(1.69, 50.634374, 1.770859, 50.737873),
    event_date=date(2023, 11, 7),  # EMSR706 source image date
    search_start=date(2023, 10, 1),
    search_end=date(2023, 11, 20),
)

CASE = PAS_DE_CALAIS_2023

OUTPUT = Path("data/plots/s1_before_after.png")


def main() -> None:
    items = search_s1(CASE.bbox, CASE.search_start, CASE.search_end)
    pair = select_pair(group_acquisitions(items, CASE.bbox), CASE.event_date)
    print(
        f"Pair: {pair.before.date} -> {pair.after.date} (orbit {pair.after.relative_orbit})"
    )

    before = load_acquisition(pair.before, CASE.bbox)
    after = load_acquisition(pair.after, CASE.bbox)
    print(f"Loaded {before.sizes['x']} x {before.sizes['y']} px, CRS {before.odc.crs}")

    fig = plot_pair(before, after, pair, CASE.name)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=120)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
