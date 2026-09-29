#!/usr/bin/env python3
"""
Role: Entry point that compares the magnetic and ground errors in one quantity.
Description: At each observatory withheld from the source fit, the recorded and
the reconstructed magnetic fields are passed through the same measured MT
tensors, and the recorded field is also passed through the layered model fitted
to each tensor. Every electric field is compared with the one from the recorded
field and the measured tensor, over the same band and with the same vector
metric, so the two error terms and their combination are measured on one
scale. As in run_emtf_study, the band window is applied again on the padded
transform grid, so no tensor multiplies signal outside its band. The tensors are not located at the observatories. They serve as a common
set of measured ground responses, which is what makes the two terms comparable.
Reads the observatory and EMTF archives and data/emtf_fits.npz. Writes
data/budget_study.json and data/budget_study.csv.
Author: Dennies Bor
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))
sys.path.insert(0, str(REPOSITORY / "scripts"))

from mt_tl.logging_config import get_logger  # noqa: E402

log = get_logger(__name__)

STORM_DAYS = ["20240510", "20240511"]
MIN_PERIOD_S = 150.0


def _vector(a: np.ndarray, b: np.ndarray, scale: float) -> float:
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=0))) / scale)


def _peak(a: np.ndarray, b: np.ndarray) -> float:
    pa, pb = float(np.max(np.hypot(*a))), float(np.max(np.hypot(*b)))
    return abs(pa - pb) / pb


def site_terms(job: tuple) -> dict:
    """Both error terms and the combined calculation for one tensor and every observatory."""
    from bezpy.mt import Site1d

    from run_emtf_study import _as_site3d, band_limited, electric_field, padded_spectra

    name, periods, impedance, variance, rho, thickness, observed, reconstructed, dt = job
    lower, upper = max(float(periods.min()), MIN_PERIOD_S), float(periods.max())
    measured = _as_site3d(name, periods, impedance, variance)
    layered = Site1d(name="fitted", thicknesses=list(thickness), resistivities=list(rho))
    out = {key: [] for key in ("magnetic", "ground", "chain", "magnetic_peak", "ground_peak",
                               "chain_peak")}
    z_measured = z_layered = None
    for obs, rec in zip(observed, reconstructed):
        b_obs = [band_limited(obs[:, k], dt, lower, upper) for k in (0, 1)]
        b_rec = [band_limited(rec[:, k], dt, lower, upper) for k in (0, 1)]
        freqs, obs_x, obs_y, n0 = padded_spectra(*b_obs, dt, lower, upper)
        _, rec_x, rec_y, _ = padded_spectra(*b_rec, dt, lower, upper)
        if z_measured is None:
            z_measured = measured.calcZ(freqs)
            z_layered = np.asarray(layered.calcZ(freqs)).reshape(4, -1)
        reference = electric_field(z_measured, obs_x, obs_y, n0)
        from_reconstruction = electric_field(z_measured, rec_x, rec_y, n0)
        from_layers = electric_field(z_layered, obs_x, obs_y, n0)
        chain = electric_field(z_layered, rec_x, rec_y, n0)
        scale = float(np.sqrt(np.mean(np.sum(reference ** 2, axis=0))))
        out["magnetic"].append(_vector(from_reconstruction, reference, scale))
        out["ground"].append(_vector(from_layers, reference, scale))
        out["chain"].append(_vector(chain, reference, scale))
        out["magnetic_peak"].append(_peak(from_reconstruction, reference))
        out["ground_peak"].append(_peak(from_layers, reference))
        out["chain_peak"].append(_peak(chain, reference))
    return dict(site=name, **out)


def main() -> int:
    from mt_tl.emtf import select_inventory_sites, usable_band
    from mt_tl.observatory import load_storm
    from mt_tl.source import SourceGrid, predict_field

    from run_emtf_study import band_limited

    stack = load_storm(2024, STORM_DAYS)
    grid = SourceGrid.north_america()
    dt = stack.sample_interval_s
    tested = [i for i in range(stack.n_stations)
              if grid.contains(stack.location[i:i + 1, 0], stack.location[i:i + 1, 1])[0]]
    observed, reconstructed, magnetic_band = [], [], []
    for i in tested:
        reduced, truth = stack.without(i)
        predicted = predict_field(reduced, stack.location[i:i + 1], grid=grid)[:, 0, :]
        observed.append(truth[:, :2])
        reconstructed.append(predicted[:, :2])
        b_obs = np.vstack([band_limited(truth[:, k], dt, MIN_PERIOD_S, 10000.0) for k in (0, 1)])
        b_rec = np.vstack([band_limited(predicted[:, k], dt, MIN_PERIOD_S, 10000.0) for k in (0, 1)])
        magnetic_band.append(_vector(b_rec, b_obs, float(np.sqrt(np.mean(np.sum(b_obs ** 2, axis=0))))))
    log.info("reconstructed %d withheld observatories", len(tested))

    fits = np.load(REPOSITORY / "data" / "emtf_fits.npz")
    index = {str(s): k for k, s in enumerate(fits["sites"])}
    sites, _ = select_inventory_sites()
    jobs = []
    for site in sites:
        mask = usable_band(site)
        periods = site.periods[mask]
        if float(periods.max()) < 4.0 * max(float(periods.min()), MIN_PERIOD_S):
            continue
        k = index[site.name]
        jobs.append((site.name, periods, site.impedance[:, mask], site.variance[:, mask],
                     fits["resistivities_ohm_m"][k], fits["thicknesses_m"],
                     observed, reconstructed, dt))
    with ProcessPoolExecutor(max_workers=10) as pool:
        rows = list(pool.map(site_terms, jobs, chunksize=4))

    terms = {key: np.array([r[key] for r in rows]) for key in
             ("magnetic", "ground", "chain", "magnetic_peak", "ground_peak", "chain_peak")}
    codes = [stack.codes[i] for i in tested]

    def quartiles(values):
        return [float(v) for v in np.percentile(values, [25, 50, 75])]

    summary = dict(
        observatories=codes, tensors=len(rows), pairs=int(terms["magnetic"].size),
        band_s=[MIN_PERIOD_S, "maximum retained period of each tensor"],
        vector_quartiles={k: quartiles(terms[k]) for k in ("magnetic", "ground", "chain")},
        peak_quartiles={k: quartiles(terms[k + "_peak"]) for k in ("magnetic", "ground", "chain")},
        magnetic_exceeds_ground_fraction=float(np.mean(terms["magnetic"] > terms["ground"])),
        magnetic_field_vector_error_150s_band=dict(zip(codes, magnetic_band)),
        magnetic_field_vector_error_150s_band_median=float(np.median(magnetic_band)),
    )
    (REPOSITORY / "data" / "budget_study.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (REPOSITORY / "data" / "budget_study.csv").open("w") as handle:
        handle.write("observatory,median_magnetic,median_ground,median_chain,"
                     "median_magnetic_peak,median_ground_peak,median_chain_peak,"
                     "magnetic_field_vector_error_150s\n")
        for k, code in enumerate(codes):
            handle.write(",".join([code] + [f"{np.median(terms[t][:, k]):.6g}" for t in
                                            ("magnetic", "ground", "chain", "magnetic_peak",
                                             "ground_peak", "chain_peak")]
                                  + [f"{magnetic_band[k]:.6g}"]) + "\n")
    print(json.dumps({k: v for k, v in summary.items()
                      if k != "magnetic_field_vector_error_150s_band"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
