#!/usr/bin/env python3
"""
Role: Entry point that checks two properties of the Fourier processing at every MT site.
Description: The field from a tensor known at discrete periods is computed by
bezpy, which smooths each entry separately and pads the magnetic record before
the transform. Two statements in the manuscript depend on how that behaves.
First, the projected tensor is built antisymmetric, with off diagonal entries s
and -s, but each entry is smoothed with its own weights, so after interpolation
the two entries may no longer be exact negatives. Second, the magnetic input is
band limited before padding, so on the padded transform grid some of its
spectrum may fall outside the band, where bezpy continues the tensor. For both
the synthetic disturbance and the recorded storm, this script measures how large
each effect is on the transform grid and on the electric field, relative to the
field from the measured tensor. Reads the committed site data and fits, and the
observatory archive for the storm. Writes data/processing_audit.json.
Author: Dennies Bor
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.fft

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))
sys.path.insert(0, str(REPOSITORY / "scripts"))

from mt_tl.logging_config import get_logger  # noqa: E402

log = get_logger(__name__)

STORM_DAYS = ["20240510", "20240511"]


def transform(site, bx: np.ndarray, by: np.ndarray, dt: float):
    """The padded grid, tensor, and magnetic spectra that bezpy's convolve_fft uses."""
    n0 = bx.size
    n = 2 ** (int(np.log2(n0)) + 2)
    freqs = scipy.fft.rfftfreq(n, d=dt)
    return freqs, site.calcZ(freqs), scipy.fft.rfft(bx, n=n), scipy.fft.rfft(by, n=n), n0


def field(z: np.ndarray, spec_x: np.ndarray, spec_y: np.ndarray, n0: int) -> np.ndarray:
    return np.vstack([scipy.fft.irfft(z[0] * spec_x + z[1] * spec_y)[:n0],
                      scipy.fft.irfft(z[2] * spec_x + z[3] * spec_y)[:n0]])


def checks(site_data, bx: np.ndarray, by: np.ndarray, dt: float,
           lower: float, upper: float) -> dict[str, float]:
    from run_emtf_study import _as_site3d, _layered_tensor

    from mt_tl.impedance import surface_impedance

    name, periods, impedance, variance, model = site_data
    scalar = 0.5 * (impedance[1] - impedance[2])
    full = _as_site3d(name, periods, impedance, variance)
    freqs, z_full, spec_x, spec_y, n0 = transform(full, bx, by, dt)
    reference = field(z_full, spec_x, spec_y, n0)
    direct = np.vstack(full.convolve_fft(bx, by, dt=dt))
    scale = float(np.sqrt(np.mean(np.sum(reference ** 2, axis=0))))
    if np.max(np.abs(direct - reference)) > 1e-9 * np.max(np.abs(reference)):
        raise RuntimeError(f"{name}: the reimplemented transform differs from bezpy")

    def vector(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=0))) / scale)

    band = (freqs >= 1.0 / upper) & (freqs <= 1.0 / lower)
    out = {}
    for label, values in (("projected", scalar),
                          ("sampled", surface_impedance(model, periods))):
        site = _as_site3d(name, periods, _layered_tensor(periods, values), variance)
        _, z, _, _, _ = transform(site, bx, by, dt)
        odd = 0.5 * (z[1] - z[2])
        exact = np.array([z[0], odd, -odd, z[3]])
        out[f"{label}_antisymmetry"] = float(np.linalg.norm((z[1] + z[2])[band])
                                             / np.linalg.norm(z[1][band]))
        out[f"{label}_antisymmetry_field"] = vector(field(z, spec_x, spec_y, n0),
                                                    field(exact, spec_x, spec_y, n0))
    power = np.abs(spec_x) ** 2 + np.abs(spec_y) ** 2
    out["outside_band_energy"] = float(power[~band].sum() / power.sum())
    z_zero = np.where(band[None, :], z_full, 0.0)
    out["outside_band_field"] = vector(field(z_zero, spec_x, spec_y, n0), reference)
    return out


def site_checks(job: tuple) -> dict:
    from run_emtf_study import (STORM_MIN_PERIOD_FACTOR, band_limited,
                                band_limited_drive)

    site_data, storm_x, storm_y, storm_dt = job
    periods = site_data[1]
    lower, upper = float(periods.min()), float(periods.max())
    bx, by = band_limited_drive(2 ** 14, 10.0, lower, upper, seed=20260914)
    row = {"site": site_data[0]}
    row.update({f"synthetic_{k}": v for k, v in checks(site_data, bx, by, 10.0,
                                                        lower, upper).items()})
    storm_lower = max(lower, STORM_MIN_PERIOD_FACTOR * storm_dt)
    if upper >= 4.0 * storm_lower:
        sx = band_limited(storm_x, storm_dt, storm_lower, upper)
        sy = band_limited(storm_y, storm_dt, storm_lower, upper)
        row.update({f"storm_{k}": v for k, v in checks(site_data, sx, sy, storm_dt,
                                                        storm_lower, upper).items()})
    return row


def summary(values: list[float]) -> dict[str, float]:
    values = np.asarray(values)
    return dict(sites=int(values.size), median=float(np.median(values)),
                p90=float(np.percentile(values, 90)), max=float(values.max()))


def main() -> int:
    import csv

    from mt_tl.model import LayeredEarth
    from mt_tl.observatory import load_storm
    from mt_tl.source import SourceGrid, predict_field

    with np.load(REPOSITORY / "scripts/conductivity_kriging/data/native_observations.npz") as data:
        observed = {key: data[key] for key in data.files}
    fits = np.load(REPOSITORY / "data" / "emtf_fits.npz")
    with (REPOSITORY / "data" / "emtf_study.csv").open() as handle:
        study = {row["site"]: row for row in csv.DictReader(handle)}
    names = [str(s) for s in fits["sites"]]

    stack = load_storm(2024, STORM_DAYS)
    targets = np.array([[float(study[n]["latitude"]), float(study[n]["longitude"])]
                        for n in names])
    storm = predict_field(stack, targets, grid=SourceGrid.north_america())
    log.info("recorded storm reconstructed at %d sites", len(names))

    jobs = []
    for k, name in enumerate(names):
        model = LayeredEarth(resistivities=fits["resistivities_ohm_m"][k],
                             thicknesses=fits["thicknesses_m"])
        site_data = (name, observed[name + "__periods"], observed[name + "__impedance"],
                     observed[name + "__variance"], model)
        jobs.append((site_data, storm[:, k, 0], storm[:, k, 1], stack.sample_interval_s))
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(site_checks, jobs, chunksize=8))

    keys = sorted({key for row in rows for key in row if key != "site"})
    result = {key: summary([row[key] for row in rows if key in row]) for key in keys}
    result["definitions"] = {
        "antisymmetry": "norm of (Zxy + Zyx) over norm of Zxy after smoothing, on the "
                        "padded transform grid inside the band",
        "antisymmetry_field": "vector difference between the field from the smoothed "
                              "tensor and from its antisymmetric part, over the RMS "
                              "field from the measured tensor",
        "outside_band_energy": "share of the energy of the padded magnetic spectrum "
                               "outside the retained band",
        "outside_band_field": "vector difference between the reference field and the "
                              "field with the tensor set to zero outside the band, over "
                              "the RMS reference field",
        "smoothing": "scipy UnivariateSpline with s equal to the number of retained "
                     "periods and weights 1/sqrt(reported variance), per entry and part",
    }
    out = REPOSITORY / "data" / "processing_audit.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
