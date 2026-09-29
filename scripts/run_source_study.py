#!/usr/bin/env python3
"""
Role: Entry point that measures the error introduced by interpolating the source.
Description: Withholds each magnetic observatory in turn, predicts its field from
the rest of the network with spherical elementary current systems, and compares
the prediction with what was recorded. The result is the only measurement of
interpolation error for which ground truth exists. It is reported on its own
terms, with the distance from each withheld station to its nearest remaining
neighbour and the distance from each MT site to its nearest observatory,
because the two are not equally isolated. The comparison of this term with the
ground term in one quantity is made by scripts/run_budget_study.py, which
passes both through the same measured tensors.
Author: Dennies Bor
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from mt_tl.logging_config import get_logger  # noqa: E402
from mt_tl.observatory import load_storm  # noqa: E402
from mt_tl.source import SourceGrid, great_circle_km, leave_one_out  # noqa: E402

log = get_logger(__name__)

GANNON_DAYS = ["20240510", "20240511"]
"""The storm of 10 and 11 May 2024, the largest of the current solar cycle to
date over North America."""


def storm_rows(study_csv: Path) -> list[dict[str, str]]:
    """Return the MT sites with finite errors for the recorded-storm comparison."""
    with study_csv.open() as handle:
        rows = list(csv.DictReader(handle))
    keys = ("storm_peak_relative_error", "storm_waveform_relative_error")
    if not rows or any(key not in rows[0] for key in keys):
        raise RuntimeError(f"{study_csv} lacks recorded-storm results. Run the MT study with the storm enabled.")
    retained = []
    for row in rows:
        finite = all(np.isfinite(float(row[key])) for key in keys)
        if row.get("storm_usable", "True") == "True" and not finite:
            raise ValueError(f"Nonfinite recorded-storm result for {row['site']}")
        if finite:
            retained.append(row)
    if not retained:
        raise RuntimeError(f"No sites in {study_csv} support the recorded-storm comparison")
    return retained


def site_distances(stack, study_csv: Path) -> np.ndarray:
    """Distance from each magnetotelluric site to its nearest observatory, in km."""
    if not study_csv.is_file():
        raise FileNotFoundError(
            f"{study_csv} not found. Run scripts/run_emtf_study.py first, so the "
            "two error terms are measured over the same set of sites."
        )
    rows = storm_rows(study_csv)
    latitude = np.array([float(r["latitude"]) for r in rows])
    longitude = np.array([float(r["longitude"]) for r in rows])
    return np.array([
        great_circle_km(a, b, stack.location[:, 0], stack.location[:, 1]).min()
        for a, b in zip(latitude, longitude)
    ])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--days", nargs="*", default=GANNON_DAYS)
    parser.add_argument("--epsilon", type=float, default=0.05,
                        help="singular value truncation of the source fit")
    parser.add_argument("--study-csv", type=Path,
                        default=REPOSITORY / "data" / "emtf_study.csv")
    parser.add_argument("--csv", type=Path,
                        default=REPOSITORY / "data" / "source_study.csv")
    arguments = parser.parse_args()

    stack = load_storm(arguments.year, arguments.days)
    grid = SourceGrid.north_america()
    results = leave_one_out(stack, grid=grid, epsilon=arguments.epsilon)

    site_km = site_distances(stack, arguments.study_csv)
    observatory_km = np.array([r.nearest_neighbour_km for r in results])

    arguments.csv.parent.mkdir(parents=True, exist_ok=True)
    # The full station list is written beside the results so the numbers the
    # manuscript quotes can be regenerated without the observatory archive.
    with (arguments.csv.parent / "observatories.csv").open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(["code", "latitude", "longitude", "gap_fraction"])
        for code, (latitude, longitude), gap in zip(
                stack.codes, stack.location, stack.gap_fraction):
            writer.writerow([code, latitude, longitude, gap])

    with arguments.csv.open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(["code", "latitude", "longitude", "nearest_neighbour_km",
                         "observed_peak_nt", "predicted_peak_nt", "relative_rms",
                         "relative_peak_error"])
        for r in results:
            writer.writerow([r.code, r.latitude, r.longitude, r.nearest_neighbour_km,
                             r.observed_peak_nt, r.predicted_peak_nt,
                             r.relative_rms, r.relative_peak_error])

    source_peak = np.array([r.relative_peak_error for r in results])
    source_rms = np.array([r.relative_rms for r in results])

    print(f"storm                        {arguments.year} {' '.join(arguments.days)}")
    print(f"observatories used           {stack.n_stations}")
    print(f"tested by leaving one out    {len(results)}")
    print(f"elementary systems           {grid.n_systems}")
    print()
    print(f"median peak error            {np.median(source_peak):.2f}")
    print(f"median vector error          {np.median(source_rms):.2f}")
    print()
    print(f"withheld observatory sits    {np.median(observatory_km):.0f} km from the network")
    print(f"a magnetotelluric site sits  {np.median(site_km):.0f} km from the network")
    print(f"so the source test runs at   {np.median(observatory_km) / np.median(site_km):.2f} "
          "times the distance")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
