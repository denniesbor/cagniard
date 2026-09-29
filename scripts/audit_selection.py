#!/usr/bin/env python3
"""
Role: Entry point that records how the archived MT periods pass each selection screen.
Description: Reads every EMTF XML file named in data/emtf_provenance.json and
counts, over all sites, the archived period estimates, those inside the study
band, those removed because a tensor entry or variance is not finite and
positive, and those removed by the relative error screen on (Zxy - Zyx)/2. It
also records which archive bundles supplied the files, the sign convention and
impedance unit each file declares, and the retained period range of every site
excluded from a recorded storm comparison, so the manuscript can state why each
was excluded. Writes data/selection_audit.json. Needs the
EMTF archive. Nothing here changes the selection itself, which lives in
mt_tl.emtf.usable_band.
Author: Dennies Bor
"""

import collections
import csv
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from mt_tl.emtf import inventory_root, load_site, usable_band  # noqa: E402

MIN_PERIOD_S = 10.0
MAX_PERIOD_S = 10000.0


def main() -> int:
    provenance = json.loads((REPOSITORY / "data" / "emtf_provenance.json").read_text())
    with (REPOSITORY / "data" / "emtf_study.csv").open() as handle:
        study = {row["site"]: row for row in csv.DictReader(handle)}

    counts = dict(archived=0, in_band=0, not_finite=0, imprecise=0, retained=0)
    bundles = collections.Counter()
    conventions = collections.Counter()
    units = collections.Counter()
    excluded = {}
    for source in provenance["sources"]:
        path = inventory_root() / source["path"]
        bundles[path.parts[-3]] += 1
        root = ET.parse(path).getroot()
        conventions[(root.findtext(".//SignConvention") or "missing").strip()] += 1
        first = root.find(".//Data/Period/Z")
        units[first.get("units") if first is not None else "missing"] += 1
        site = load_site(path)
        if site is None:
            raise ValueError(f"unreadable archive file {path}")
        periods = site.periods
        inside = (periods >= MIN_PERIOD_S) & (periods <= MAX_PERIOD_S)
        finite = (np.all(np.isfinite(site.impedance), axis=0)
                  & np.all(np.isfinite(site.variance), axis=0)
                  & np.all(site.variance > 0.0, axis=0))
        mask = usable_band(site)
        counts["archived"] += int(periods.size)
        counts["in_band"] += int(inside.sum())
        counts["not_finite"] += int((inside & ~finite).sum())
        counts["imprecise"] += int((inside & finite & ~mask).sum())
        counts["retained"] += int(mask.sum())
        row = study[site.name]
        for prefix in ("storm", "storm300"):
            if not np.isfinite(float(row[f"{prefix}_vector_relative_error"])):
                excluded.setdefault(prefix, []).append(dict(
                    site=site.name, shortest_retained_s=float(periods[mask].min()),
                    longest_retained_s=float(periods[mask].max())))

    if counts["in_band"] - counts["not_finite"] - counts["imprecise"] != counts["retained"]:
        raise RuntimeError("period screens do not account for every period in the band")
    if counts["retained"] != sum(int(r["n_bands"]) for r in study.values()):
        raise RuntimeError("retained period count differs from data/emtf_study.csv")

    summary = dict(sites=len(provenance["sources"]), band_s=[MIN_PERIOD_S, MAX_PERIOD_S],
                   periods=counts, bundles=dict(sorted(bundles.items())),
                   sign_conventions=dict(conventions), impedance_units=dict(units),
                   storm_excluded=excluded)
    out = REPOSITORY / "data" / "selection_audit.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
