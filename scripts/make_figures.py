#!/usr/bin/env python3
"""
Role: Entry point that renders every manuscript figure.
Description: Applies the paper style once, then calls each figure builder in
turn and writes PDF into the manuscript figure directory. Computed figures
are vector graphics. The geometry schematic embeds its raster image. Running
this script is the only supported way to regenerate the figures, so the
document never contains a panel whose source is unknown.
Author: Dennies Bor
"""

import argparse
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from mt_tl import figures  # noqa: E402
from mt_tl.logging_config import get_logger  # noqa: E402
from mt_tl.plotting import use_paper_style  # noqa: E402

log = get_logger(__name__)

STUDY_CSV = REPOSITORY / "data" / "emtf_study.csv"
SOURCE_CSV = REPOSITORY / "data" / "source_study.csv"

BUILDERS = {
    "geometry": figures.figure_geometry,
    "skin_depth": figures.figure_skin_depth,
    "responses": figures.figure_responses,
    "field_profile": figures.figure_field_profile,
    "c_response": figures.figure_c_response,
    "time_domain": figures.figure_time_domain,
    "verification": figures.figure_verification,
}

# Study figures read the CSVs and exported arrays. Neither archive is opened
# during a normal build. Missing or stale exported inputs stop the build.
STUDY_BUILDERS = {
    "emtf_sites": lambda outdir: figures.figure_emtf_sites(outdir, STUDY_CSV),
    "emtf_fit": lambda outdir: figures.figure_emtf_fit(outdir, STUDY_CSV),
    "emtf_consequence": lambda outdir: figures.figure_emtf_consequence(
        outdir, STUDY_CSV),
    "kriging_regional": figures.figure_kriging_regional,
    "source": lambda outdir: figures.figure_source(
        outdir, SOURCE_CSV, STUDY_CSV),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path,
                        default=REPOSITORY / "manuscript" / "figures",
                        help="directory that receives the rendered figures")
    parser.add_argument("--only", nargs="*",
                        choices=sorted(BUILDERS) + sorted(STUDY_BUILDERS),
                        help="render only the named figures")
    parser.add_argument("--skip-archive", action="store_true",
                        help="render only the analytical figures (legacy option name)")
    arguments = parser.parse_args()

    arguments.outdir.mkdir(parents=True, exist_ok=True)
    use_paper_style()

    available = dict(BUILDERS)
    if not arguments.skip_archive:
        available.update(STUDY_BUILDERS)

    selected = arguments.only or sorted(available)
    written = []
    for name in selected:
        if name not in available:
            raise SystemExit(f"{name} is a study figure. Drop --skip-archive")
        written.extend(available[name](arguments.outdir))

    print(f"{len(written)} figure files written to {arguments.outdir}")
    for path in written:
        print(f"  {Path(path).name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
