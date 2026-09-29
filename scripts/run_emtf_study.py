#!/usr/bin/env python3
"""
Role: Entry point that measures how well one dimension describes real ground.
Description: Fits a layered profile to each archived transfer function, then
measures three things: how far the site departs from a layered Earth, how well
the fitted profile reproduces each off diagonal impedance separately, and how
much the geoelectric field changes when the fitted profile is used in place of
the measured tensor. That change is separated into the dimensional reduction to
(Zxy - Zyx)/2, the misfit of the fitted profile, and the processing. Results are
written as a table of every site, with the fitted profiles beside it. The
manuscript table is generated from that file by scripts/write_numbers.py.
Nothing here modifies the archive.
Author: Dennies Bor
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
import sys
from pathlib import Path

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from mt_tl.emtf import (  # noqa: E402
    MeasuredSite,
    off_diagonal_asymmetry,
    select_sites,
    select_inventory_sites,
    swift_skew,
    usable_band,
)
from mt_tl.inversion import fit_layered_model, tensor_misfit  # noqa: E402
from mt_tl.logging_config import get_logger  # noqa: E402
from mt_tl.synthetic import StormParameters, synthetic_storm  # noqa: E402

log = get_logger(__name__)


STORM_DAYS = ["20240510", "20240511"]
"""The storm of 10 and 11 May 2024, the same record the source study uses, so the
two error terms are measured on one disturbance rather than two."""

STORM_MIN_PERIOD_FACTOR = 2.5
"""Shortest period tested with a recorded storm, as a multiple of its sample
interval. The Nyquist period is twice the interval, and the extra margin keeps
the raised cosine taper clear of it."""


def band_window(n_samples: int, sample_interval: float, min_period: float,
                max_period: float, edge: float = 0.15) -> np.ndarray:
    """Raised cosine window in log period over the positive rfft frequencies.

    Band limiting matters because a measured tensor is known only where it was
    measured. Outside that band any comparison would be testing the
    extrapolation rule rather than the ground model. edge is the width of each
    taper in decades of period.
    """
    frequency = np.fft.rfftfreq(n_samples, d=sample_interval)
    window = np.zeros(frequency.size)
    inside = frequency > 0.0
    period = np.zeros(frequency.size)
    period[inside] = 1.0 / frequency[inside]

    window[inside & (period >= min_period) & (period <= max_period)] = 1.0
    low = inside & (period >= min_period) & (period < min_period * 10.0 ** edge)
    high = inside & (period <= max_period) & (period > max_period / 10.0 ** edge)
    window[low] = 0.5 * (1.0 - np.cos(np.pi * np.log10(period[low] / min_period) / edge))
    window[high] = 0.5 * (1.0 - np.cos(np.pi * np.log10(max_period / period[high]) / edge))
    return window


def band_limited(series: np.ndarray, sample_interval: float, min_period: float,
                 max_period: float) -> np.ndarray:
    """A series with its mean removed and its content restricted to one band."""
    series = np.asarray(series, dtype=float)
    series = series - series.mean()
    window = band_window(series.size, sample_interval, min_period, max_period)
    return np.fft.irfft(np.fft.rfft(series) * window, n=series.size)


def band_limited_drive(n_samples: int, sample_interval: float,
                       min_period: float, max_period: float,
                       seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Two synthetic horizontal components restricted to one period band."""
    duration = n_samples * sample_interval
    storm_x = synthetic_storm(StormParameters(
        duration_s=duration, sample_interval_s=sample_interval, seed=seed))
    storm_y = synthetic_storm(StormParameters(
        duration_s=duration, sample_interval_s=sample_interval, seed=seed + 1))
    return (band_limited(storm_x["magnetic_nt"], sample_interval, min_period, max_period),
            band_limited(storm_y["magnetic_nt"], sample_interval, min_period, max_period))


def _as_site3d(name: str, periods: np.ndarray, impedance: np.ndarray,
               variance: np.ndarray):
    """A bezpy tensor site in the archive units, from arrays in ohm and ohm squared."""
    from bezpy.mt import Site3d

    to_field_units = 1.0e3 * 4.0e-7 * np.pi
    site = Site3d(name=name)
    site.periods = periods
    site.Z = impedance / to_field_units
    site.Z_var = variance / to_field_units ** 2
    return site


def _layered_tensor(periods: np.ndarray, scalar: np.ndarray) -> np.ndarray:
    """Tensor of a layered Earth, zero diagonal and off diagonal pair s and -s."""
    tensor = np.zeros((4, periods.size), dtype=complex)
    tensor[1] = scalar
    tensor[2] = -scalar
    return tensor


def padded_spectra(magnetic_x: np.ndarray, magnetic_y: np.ndarray, sample_interval: float,
                   min_period: float, max_period: float
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Magnetic spectra on the padded transform grid, band limited on that grid.

    The padding is that of bezpy's convolve_fft, to the power of two between two
    and four times the record. A record band limited on its own grid leaks outside
    the band once it is padded, and bezpy continues a tensor beyond its measured
    periods, so the band window is applied again here, immediately before the
    tensor multiplies the spectrum. The tensor then multiplies no signal outside
    the band.
    """
    n0 = magnetic_x.size
    n = 2 ** (int(np.log2(n0)) + 2)
    window = band_window(n, sample_interval, min_period, max_period)
    return (np.fft.rfftfreq(n, d=sample_interval), np.fft.rfft(magnetic_x, n=n) * window,
            np.fft.rfft(magnetic_y, n=n) * window, n0)


def electric_field(tensor: np.ndarray, spectrum_x: np.ndarray, spectrum_y: np.ndarray,
                   n0: int) -> np.ndarray:
    """Both horizontal electric components from a tensor on the transform grid."""
    return np.vstack([np.fft.irfft(tensor[0] * spectrum_x + tensor[1] * spectrum_y)[:n0],
                      np.fft.irfft(tensor[2] * spectrum_x + tensor[3] * spectrum_y)[:n0]])


def antisymmetric(tensor: np.ndarray) -> np.ndarray:
    """The antisymmetric part (Z - Z^T)/2, with off diagonal entries s and -s."""
    odd = 0.5 * (tensor[1] - tensor[2])
    return np.array([np.zeros_like(odd), odd, -odd, np.zeros_like(odd)])


def _field_error(site: MeasuredSite, mask: np.ndarray, model,
                 magnetic_x: np.ndarray, magnetic_y: np.ndarray, sample_interval: float,
                 min_period: float, max_period: float) -> dict[str, float]:
    """Discrepancies in the geoelectric field between four ground responses.

    The reference is the measured tensor, interpolated by bezpy to the transform
    frequencies. Three further responses separate the total discrepancy into
    successive steps. The projected response is the antisymmetric part of that
    interpolated tensor, so the first step is the dimensional reduction alone.
    The sampled fit is a tensor with zero diagonal and off diagonal pair Z_fit and
    -Z_fit at the retained periods, interpolated with the reported variances of
    the measured entries and then projected, so the second step is the inversion
    misfit. The directly evaluated layered response
    is computed at every transform frequency, so the third step is the
    interpolation between periods. Taking the projection after interpolation
    keeps it exactly antisymmetric, which separate smoothing of the two off
    diagonal entries would not. Every vector error is normalised by the root mean
    square of the reference field, so the steps share one scale.
    """
    from bezpy.mt import Site1d

    from mt_tl.impedance import surface_impedance

    periods = site.periods[mask]
    impedance = site.impedance[:, mask]
    variance = site.variance[:, mask]
    freqs, spectrum_x, spectrum_y, n0 = padded_spectra(magnetic_x, magnetic_y, sample_interval,
                                                       min_period, max_period)
    measured = _as_site3d(site.name, periods, impedance, variance).calcZ(freqs)
    sampled = _as_site3d(site.name, periods,
                         _layered_tensor(periods, surface_impedance(model, periods)),
                         variance).calcZ(freqs)
    exact = np.asarray(Site1d(name="fitted", thicknesses=list(model.thicknesses),
                              resistivities=list(model.resistivities)).calcZ(freqs)).reshape(4, -1)
    tensors = {"full": measured, "projected": antisymmetric(measured),
               "sampled": antisymmetric(sampled), "exact": exact}
    fields = {key: electric_field(value, spectrum_x, spectrum_y, n0)
              for key, value in tensors.items()}

    reference = fields["full"]
    scale = float(np.sqrt(np.mean(np.sum(reference ** 2, axis=0))))
    if scale <= 0.0:
        raise RuntimeError(f"site {site.name} produced a zero electric field")

    def vector(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=0))) / scale)

    magnitude = {key: np.hypot(*value) for key, value in fields.items()}
    peak = {key: float(np.max(value)) for key, value in magnitude.items()}

    return {
        "peak_measured_mv_per_km": peak["full"],
        "peak_fitted_mv_per_km": peak["exact"],
        "peak_ratio": peak["exact"] / peak["full"],
        "peak_relative_error": abs(peak["exact"] - peak["full"]) / peak["full"],
        "waveform_relative_error": float(
            np.sqrt(np.mean((magnitude["exact"] - magnitude["full"]) ** 2))
            / np.sqrt(np.mean(magnitude["full"] ** 2))),
        "vector_relative_error": vector(fields["exact"], fields["full"]),
        "reduction_vector_error": vector(fields["projected"], fields["full"]),
        "misfit_vector_error": vector(fields["sampled"], fields["projected"]),
        "processing_vector_error": vector(fields["exact"], fields["sampled"]),
        "processing_peak_error": abs(peak["exact"] - peak["sampled"]) / peak["sampled"],
    }


def electric_field_error(site: MeasuredSite, mask: np.ndarray, model,
                         n_samples: int = 2 ** 14,
                         sample_interval: float = 10.0,
                         seed: int = 20260914) -> dict[str, float]:
    """Field error under a synthetic drive spanning the whole usable band."""
    periods = site.periods[mask]
    magnetic_x, magnetic_y = band_limited_drive(
        n_samples, sample_interval, float(periods.min()), float(periods.max()), seed)
    return _field_error(site, mask, model, magnetic_x, magnetic_y, sample_interval,
                        float(periods.min()), float(periods.max()))


def storm_field_error(site: MeasuredSite, mask: np.ndarray, model,
                      storm_x: np.ndarray, storm_y: np.ndarray,
                      sample_interval: float) -> dict[str, float]:
    """Field error under the recorded storm, interpolated to this site.

    The recorded field is sampled once a minute, so periods shorter than
    STORM_MIN_PERIOD_FACTOR times the interval cannot be tested and the band
    starts there rather than at the shortest measured period. Keys carry a
    storm_ prefix so they sit beside the synthetic result rather than replace it.
    """
    periods = site.periods[mask]
    min_period = max(float(periods.min()), STORM_MIN_PERIOD_FACTOR * sample_interval)
    max_period = float(periods.max())
    if max_period < 4.0 * min_period:
        raise ValueError(
            f"site {site.name} spans too little of the band a one minute record "
            f"can test ({min_period:.0f} to {max_period:.0f} s)")

    magnetic_x = band_limited(storm_x, sample_interval, min_period, max_period)
    magnetic_y = band_limited(storm_y, sample_interval, min_period, max_period)
    metrics = _field_error(site, mask, model, magnetic_x, magnetic_y, sample_interval,
                           min_period, max_period)
    out = {f"storm_{key}": value for key, value in metrics.items()}
    out["storm_band_min_s"] = min_period
    return out


STORM_SENSITIVITY_MIN_PERIOD_S = 300.0
"""Alternative lower period for the recorded storm, used only to test how much
the storm comparison depends on the choice of 150 s."""


def storm_cutoff_sensitivity(site: MeasuredSite, mask: np.ndarray, model,
                             storm_x: np.ndarray, storm_y: np.ndarray,
                             sample_interval: float) -> dict[str, float]:
    """The storm comparison repeated from STORM_SENSITIVITY_MIN_PERIOD_S upward."""
    periods = site.periods[mask]
    min_period = max(float(periods.min()), STORM_SENSITIVITY_MIN_PERIOD_S)
    max_period = float(periods.max())
    if max_period < 4.0 * min_period:
        raise ValueError(f"site {site.name} spans too little band above "
                         f"{STORM_SENSITIVITY_MIN_PERIOD_S:.0f} s")
    magnetic_x = band_limited(storm_x, sample_interval, min_period, max_period)
    magnetic_y = band_limited(storm_y, sample_interval, min_period, max_period)
    metrics = _field_error(site, mask, model, magnetic_x, magnetic_y, sample_interval,
                           min_period, max_period)
    return {f"storm300_{key}": value for key, value in metrics.items()}


def fit_site(item: tuple) -> dict:
    """Fit one MT site and keep storm coverage distinct from tensor coverage."""
    site, target_rms, storm_x, storm_y, dt = item
    mask = usable_band(site)
    periods = site.periods[mask]
    result = fit_layered_model(periods, site.berdichevsky()[mask],
                               site.berdichevsky_variance()[mask], target_rms=target_rms)
    misfit = tensor_misfit(site.impedance[:, mask], site.variance[:, mask], periods, result.model)
    field = electric_field_error(site, mask, result.model)
    storm_usable = False
    if storm_x is not None:
        synthetic_keys = list(field)
        lower = max(float(periods.min()), STORM_MIN_PERIOD_FACTOR * dt)
        storm_usable = float(periods.max()) >= 4.0 * lower
        field.update({f"storm_{key}": float("nan") for key in synthetic_keys})
        field["storm_band_min_s"] = lower
        if storm_usable:
            field.update(storm_field_error(site, mask, result.model, storm_x, storm_y, dt))
        field.update({f"storm300_{key}": float("nan") for key in synthetic_keys})
        lower300 = max(float(periods.min()), STORM_SENSITIVITY_MIN_PERIOD_S)
        if float(periods.max()) >= 4.0 * lower300:
            field.update(storm_cutoff_sensitivity(site, mask, result.model, storm_x, storm_y, dt))
    in_range = (site.periods >= 10.0) & (site.periods <= 10000.0)
    return dict(site=site.name, latitude=site.latitude, longitude=site.longitude,
                n_bands=int(mask.sum()), n_periods_in_band=int(in_range.sum()),
                n_periods_archived=int(site.periods.size),
                _resistivities=[float(v) for v in result.model.resistivities],
                _thicknesses=[float(v) for v in result.model.thicknesses],
                swift_skew=float(np.median(swift_skew(site, mask))),
                asymmetry=float(np.median(off_diagonal_asymmetry(site, mask))),
                fit_rms=result.rms, fit_achieved_target=result.rms <= target_rms,
                fit_converged=result.converged, storm_usable=storm_usable, **misfit, **field)


def study(limit: int | None = None, target_rms: float = 1.0,
          storm_days: list[str] | None = None,
          storm_year: int = 2024, workers: int = 4) -> tuple[list[dict], dict]:
    """Evaluate the full MT inventory and record storm-specific exclusions."""
    sites, counts = select_inventory_sites() if limit is None else select_sites(limit=limit)
    storm = None
    if storm_days:
        from mt_tl.observatory import load_storm
        from mt_tl.source import SourceGrid, predict_field
        stack = load_storm(storm_year, storm_days)
        grid = SourceGrid.north_america()
        targets = np.array([[s.latitude, s.longitude] for s in sites])
        if not grid.contains(targets[:, 0], targets[:, 1]).all():
            raise RuntimeError("An MT inventory site lies outside the magnetic source grid")
        storm = predict_field(stack, targets, grid=grid)
        log.info("recorded storm interpolated to %d sites", len(sites))
    jobs = [(site, target_rms, None if storm is None else storm[:, i, 0],
             None if storm is None else storm[:, i, 1],
             None if storm is None else stack.sample_interval_s) for i, site in enumerate(sites)]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, row in enumerate(pool.map(fit_site, jobs, chunksize=2), start=1):
            rows.append(row)
            if index % 25 == 0:
                log.info("fitted %d of %d sites", index, len(sites))
    counts["refused_after_selection"] = 0
    counts["refused_names"] = []
    counts["storm_accepted"] = sum(row["storm_usable"] for row in rows)
    counts["storm_excluded_names"] = [row["site"] for row in rows if not row["storm_usable"]] if storm_days else []
    counts["numerically_converged"] = sum(row["fit_converged"] for row in rows)
    return rows, counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=int, default=None,
                        help="optional limited legacy-bundle run, defaults to the complete USGS inventory")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--csv", type=Path,
                        default=REPOSITORY / "data" / "emtf_study.csv")
    parser.add_argument("--no-storm", action="store_true",
                        help="skip the recorded storm drive, which needs the "
                             "observatory archive")
    arguments = parser.parse_args()

    rows, counts = study(arguments.sites,
                         storm_days=None if arguments.no_storm else STORM_DAYS, workers=arguments.workers)
    if not rows:
        print("no sites produced a result", file=sys.stderr)
        return 1

    arguments.csv.parent.mkdir(parents=True, exist_ok=True)
    # Fitted profiles go to their own file so the matched error budget in
    # scripts/run_budget_study.py can reuse them without refitting.
    np.savez_compressed(
        arguments.csv.parent / "emtf_fits.npz",
        sites=np.array([row["site"] for row in rows]),
        resistivities_ohm_m=np.array([row.pop("_resistivities") for row in rows]),
        thicknesses_m=np.array(rows[0].pop("_thicknesses")))
    for row in rows[1:]:
        row.pop("_thicknesses")
    keys = list(rows[0])
    with arguments.csv.open("w") as handle:
        handle.write(",".join(keys) + "\n")
        for row in rows:
            handle.write(",".join(str(row[k]) for k in keys) + "\n")

    with (arguments.csv.parent / "emtf_selection.csv").open("w") as handle:
        handle.write("quantity,value\n")
        for key in ("files", "unreadable", "rating_filter_applied", "minimum_rating", "low_rating", "too_few_bands", "accepted", "storm_accepted", "numerically_converged"):
            if key not in counts:
                continue
            handle.write(f"{key},{counts[key] if counts[key] is not None else ''}\n")
        handle.write(f"fitted,{len(rows)}\n")
        handle.write(f"refused_after_selection,{counts.get('refused_after_selection', 0)}\n")
        handle.write(f"refused_names,{' '.join(counts.get('refused_names', []))}\n")

    (arguments.csv.parent / "emtf_provenance.json").write_text(
        json.dumps(counts, indent=2, allow_nan=False) + "\n")

    asymmetry = np.array([r["asymmetry"] for r in rows])
    peak = np.array([r["peak_relative_error"] for r in rows])
    fitted_ok = sum(1 for r in rows if r["fit_achieved_target"])

    print(f"archive files              {counts['files']}")
    print(f"sites fitted               {len(rows)}")
    print(f"reached target misfit      {fitted_ok} of {len(rows)}")
    print(f"median asymmetry           {np.median(asymmetry):.3f}")
    print(f"sites with asymmetry < 0.2 {(asymmetry < 0.2).sum()} of {len(rows)}")
    print(f"median peak field error    {np.median(peak) * 100:.1f} per cent  (synthetic)")
    print(f"90th percentile            {np.percentile(peak, 90) * 100:.1f} per cent")
    if "storm_peak_relative_error" in rows[0]:
        storm_peak = np.array([r["storm_peak_relative_error"] for r in rows])
        storm_wave = np.array([r["storm_waveform_relative_error"] for r in rows])
        print(f"median peak field error    {np.nanmedian(storm_peak) * 100:.1f} per cent  (recorded storm)")
        print(f"median waveform error      {np.nanmedian(storm_wave) * 100:.1f} per cent  (recorded storm)")
    def shown(path: Path) -> str:
        try:
            return str(path.relative_to(REPOSITORY))
        except ValueError:
            return str(path)

    # The manuscript table is written by scripts/write_numbers.py from this
    # CSV, so it can be regenerated without the archive.
    print(f"\nwrote {shown(arguments.csv)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
