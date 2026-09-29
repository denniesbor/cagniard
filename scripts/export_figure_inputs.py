#!/usr/bin/env python3
"""
Role: Export the archive inputs needed by the manuscript figures.
Description: Materialises the two displayed fits and one withheld waveform.
The study selection and fitting settings are unchanged. This command requires
both external archives and is deliberately separate from the paper build.
Author: Dennies Bor
"""

import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from mt_tl.emtf import emtf_root, inventory_root, load_site, usable_band
from mt_tl.figure_inputs import INPUT_FILES, load_figure_inputs
from mt_tl.figures_emtf import _site_path, read_study
from mt_tl.inversion import fit_layered_model
from mt_tl.logging_config import get_logger
from mt_tl.observatory import load_storm, observatory_root
from mt_tl.source import SourceGrid, predict_field

log = get_logger(__name__)


def main() -> int:
    """Export figure inputs, including hashes and physical units."""
    study = read_study(REPOSITORY / "data/emtf_study.csv")
    source = read_study(REPOSITORY / "data/source_study.csv")
    by_site = {row["site"]: row for row in study}
    selected = [by_site[name] for name in ("WYL18", "WYI21")]
    arrays = {}
    external = {}
    for index, entry in enumerate(selected):
        path = _site_path(entry["site"], emtf_root())
        external["emtf/" + str(path.relative_to(inventory_root()))] = hashlib.sha256(path.read_bytes()).hexdigest()
        site = load_site(path)
        mask = usable_band(site)
        result = fit_layered_model(site.periods[mask], site.berdichevsky()[mask],
                                   site.berdichevsky_variance()[mask])
        if not result.converged:
            raise RuntimeError(f"displayed fit did not converge for {site.name}")
        if not np.isclose(result.rms, entry["fit_rms"], rtol=1e-6, atol=1e-10):
            raise RuntimeError(f"displayed fit differs from the study for {entry['site']}")
        prefix = f"fit{index}_"
        arrays.update({prefix + "site": np.array(entry["site"]),
                       prefix + "period_s": site.periods[mask],
                       prefix + "zxy_ohm": site.zxy[mask],
                       prefix + "zyx_ohm": site.zyx[mask],
                       prefix + "rho_ohm_m": result.model.resistivities,
                       prefix + "thickness_m": result.model.thicknesses})
        log.info("exported displayed fit %s", entry["site"])

    days = ["20240510", "20240511"]
    stack = load_storm(2024, days)
    observatories = read_study(REPOSITORY / "data/observatories.csv")
    if stack.codes != [row["code"] for row in observatories]:
        raise RuntimeError("observatory selection differs from data/observatories.csv")
    selected_station = max(source, key=lambda row: row["observed_peak_nt"])
    index = stack.codes.index(selected_station["code"])
    reduced, truth = stack.without(index)
    predicted = predict_field(reduced, stack.location[index:index + 1],
                              grid=SourceGrid.north_america())[:, 0, :]
    scale = np.sqrt(np.mean(truth[:, :2] ** 2))
    relative_rms = np.sqrt(np.mean((predicted[:, :2] - truth[:, :2]) ** 2)) / scale
    if not np.isclose(relative_rms, selected_station["relative_rms"], rtol=1e-6):
        raise RuntimeError("displayed waveform differs from the source study")
    arrays.update({"source_code": np.array(selected_station["code"]),
                   "source_elapsed_s": (stack.times - stack.times[0]) / np.timedelta64(1, "s"),
                   "source_observed_nt": truth,
                   "source_predicted_nt": predicted})
    for directory in sorted((observatory_root() / "2024").iterdir()):
        if directory.is_dir():
            for day in days:
                matches = sorted(directory.glob(f"*{day}*"))
                if matches:
                    path = matches[0]
                    key = "geomag/" + str(path.relative_to(observatory_root()))
                    external[key] = hashlib.sha256(path.read_bytes()).hexdigest()

    destination = REPOSITORY / "data/figure_inputs.npz"
    np.savez_compressed(destination, **arrays)
    manifest = {
        "schema": 1,
        "generator": "python3 scripts/export_figure_inputs.py",
        "artifact_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "inputs_sha256": {name: hashlib.sha256((REPOSITORY / name).read_bytes()).hexdigest()
                          for name in INPUT_FILES},
        "external_sha256": external,
        "external_roots": {"emtf": "MT_TL_EMTF_INVENTORY_ROOT", "geomag": "MT_TL_GEOMAG_ROOT"},
        "versions": {name: importlib.metadata.version(name)
                     for name in ["numpy", "scipy", "bezpy"]},
        "units": {"period_s": "s", "zxy_ohm": "ohm", "zyx_ohm": "ohm",
                  "rho_ohm_m": "ohm m", "thickness_m": "m", "source_elapsed_s": "s",
                  "source_observed_nt": "nT", "source_predicted_nt": "nT"},
        "scope": "Two displayed fits and one withheld waveform, not a rerun of either study.",
        "time_basis": "Recorded IAGA UTC timestamps aligned to the requested minute grid before gap handling.",
    }
    destination.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    load_figure_inputs(REPOSITORY / "data")
    log.info("wrote %s", destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
