#!/usr/bin/env python3
"""
Role: Entry point that records the provenance of each observatory record used.
Description: Reads the IAGA-2002 header of every file that load_storm would read
for the storm of 10 and 11 May 2024, for the stations listed in
data/observatories.csv, and records the data type, the source, and the file
name. The data type matters because the records mix definitive,
quasi-definitive, provisional, and variation data, and the manuscript must say
which. Writes data/observatory_audit.json. Needs the observatory archive.
Author: Dennies Bor
"""

import collections
import csv
import json
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from mt_tl.observatory import observatory_root  # noqa: E402

DAYS = ("20240510", "20240511")


def header(path: Path) -> dict[str, str]:
    fields = {}
    with path.open() as handle:
        for line in handle:
            if line.startswith("DATE"):
                break
            if line.startswith(" #"):
                continue
            key, value = line[:24].strip(), line[24:69].strip()
            if key:
                fields[key] = value
    return fields


def main() -> int:
    with (REPOSITORY / "data" / "observatories.csv").open() as handle:
        codes = [row["code"] for row in csv.DictReader(handle)]
    root = observatory_root() / "2024"
    stations = []
    for code in codes:
        entries = []
        for day in DAYS:
            files = sorted((root / code).glob(f"{code.lower()}{day}*.min"))
            if len(files) != 1:
                raise ValueError(f"expected one file for {code} on {day}, found {len(files)}")
            fields = header(files[0])
            entries.append(dict(file=files[0].name, data_type=fields["Data Type"],
                                source=fields["Source of Data"]))
        stations.append(dict(code=code, days=entries))
    types = collections.Counter(
        "/".join(sorted({e["data_type"].lower() for e in s["days"]})) for s in stations)
    summary = dict(days=list(DAYS), stations=stations, data_types=dict(sorted(types.items())))
    out = REPOSITORY / "data" / "observatory_audit.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["data_types"], indent=2))
    for station in stations:
        print(station["code"], [(e["data_type"], e["source"]) for e in station["days"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
