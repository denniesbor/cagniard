#!/usr/bin/env python3
"""
Role: Entry point that writes every result quoted in the manuscript prose as a macro.
Description: Reads the study output under data/ and the conductivity results
under scripts/conductivity_kriging/results, and writes a file of LaTeX
commands, one per number the text quotes, together with the tables of study
results. It reads only committed files, never an archive, so the document
builds on a machine that holds neither archive. The prose then uses the command
rather than the digits, so a rerun that changes a result changes the sentence
with it, and no number in the document can drift from the data behind it.
Author: Dennies Bor
"""

import csv
import inspect
import json
import sys
from pathlib import Path

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from mt_tl.figure_inputs import load_figure_inputs  # noqa: E402
from mt_tl.kriging_results import load_kriging_results  # noqa: E402
from mt_tl.logging_config import get_logger  # noqa: E402

log = get_logger(__name__)

TABLES = REPOSITORY / "manuscript" / "tables"
KRIGING_RESULTS = REPOSITORY / "scripts" / "conductivity_kriging" / "results"

STORM_LOWER_S = 150.0
"""Lower period of the recorded storm comparison, from run_emtf_study."""

STORM_LATE_LOWER_S = 300.0
"""Lower period of the sensitivity repeat, from run_emtf_study."""

STORM_SPAN_FACTOR = 4.0
"""Ratio of the longest retained period to the lower limit that a site needs."""

TEXT_KEYS = ("withheldCode", "farCode", "refusalClause", "lateRefusalClause",
             "emtfBundleDate", "extremeLocalSites", "obsDefinitive", "obsQuasiDefinitive",
             "obsProvisional", "padWord", "nArchiveBundles", "pysecsVersion",
             "covInvalidSites", "covInvalidSiteCount")
"""Macros whose values are words rather than numbers."""


def _rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run the study that writes it")
    with path.open() as handle:
        return list(csv.DictReader(handle))


def _json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run the script that writes it")
    return json.loads(path.read_text())


def _column(rows: list[dict[str, str]], key: str) -> np.ndarray:
    if key not in rows[0]:
        raise KeyError(f"column {key} missing from study output")
    return np.array([float(r[key]) for r in rows])


def _percent(value: float, digits: int = 0) -> str:
    return f"{100.0 * value:.{digits}f}"


def ground_macros(emtf: list[dict[str, str]]) -> dict[str, str]:
    """Results of the comparison of measured tensors with fitted layered models.

    Percentages are whole numbers of per cent, except the inversion misfit and
    processing terms, which are small enough to need one decimal.
    """
    asymmetry = _column(emtf, "asymmetry")
    rms = _column(emtf, "fit_rms")
    storm = np.isfinite(_column(emtf, "storm_vector_relative_error"))
    late = np.isfinite(_column(emtf, "storm300_vector_relative_error"))
    if not storm.any():
        raise ValueError("No MT sites support the recorded-storm comparison")

    def median(key: str, mask: np.ndarray | None = None, digits: int = 0) -> str:
        values = _column(emtf, key)
        return _percent(float(np.median(values if mask is None else values[mask])), digits)

    def ninety(key: str, mask: np.ndarray | None = None, digits: int = 0) -> str:
        values = _column(emtf, key)
        return _percent(float(np.percentile(values if mask is None else values[mask], 90)),
                        digits)

    # The vector error can never fall below the error in horizontal magnitude,
    # and the abstract says so of every site, so every site is counted.
    below = 0
    for prefix, mask in (("", np.ones(len(emtf), dtype=bool)), ("storm_", storm)):
        below += int(np.sum(_column(emtf, prefix + "vector_relative_error")[mask]
                            < _column(emtf, prefix + "waveform_relative_error")[mask]))
    values = {
        "nSites": f"{len(emtf)}",
        "nStormSites": f"{int(storm.sum())}",
        "nLateStormSites": f"{int(late.sum())}",
        "nHighAsymmetry": f"{int((asymmetry >= 0.2).sum())}",
        "nLowAsymmetry": f"{int((asymmetry < 0.2).sum())}",
        "medianAsymmetry": f"{np.median(asymmetry):.2f}",
        "upperAsymmetry": f"{np.percentile(asymmetry, 75):.2f}",
        "nFitTarget": f"{int(np.sum(rms <= 1.0))}",
        "nVectorBelowMagnitude": f"{below}",
        "nFitAboveTwo": f"{int(np.sum(rms > 2.0))}",
        "fitWorstRms": f"{rms.max():.0f}",
        "minRetainedPeriods": f"{int(_column(emtf, 'n_bands').min())}",
        "maxRetainedPeriods": f"{int(_column(emtf, 'n_bands').max())}",
    }
    for prefix, key_prefix, mask in (("synthetic", "", None), ("storm", "storm_", storm),
                                      ("lateStorm", "storm300_", late)):
        values[prefix + "PeakMedian"] = median(key_prefix + "peak_relative_error", mask)
        values[prefix + "PeakNinety"] = ninety(key_prefix + "peak_relative_error", mask)
        values[prefix + "MagnitudeMedian"] = median(key_prefix + "waveform_relative_error", mask)
        values[prefix + "VectorMedian"] = median(key_prefix + "vector_relative_error", mask)
        values[prefix + "VectorNinety"] = ninety(key_prefix + "vector_relative_error", mask)
        values[prefix + "ReductionMedian"] = median(key_prefix + "reduction_vector_error", mask)
        values[prefix + "MisfitMedian"] = median(key_prefix + "misfit_vector_error", mask, 1)
        values[prefix + "ProcessingMedian"] = median(key_prefix + "processing_vector_error",
                                                     mask, 1)
        values[prefix + "ProcessingNinety"] = ninety(key_prefix + "processing_vector_error",
                                                     mask, 1)
        values[prefix + "ProcessingPeakMedian"] = median(key_prefix + "processing_peak_error",
                                                         mask, 1)
    return values


def source_macros(source: list[dict[str, str]], site_km: np.ndarray,
                  budget: dict) -> dict[str, str]:
    """Results of withholding each observatory and reconstructing its record.

    site_km holds the distance from each MT site in the recorded storm
    comparison to its nearest observatory.
    """
    peak = _column(source, "relative_peak_error")
    vector = _column(source, "relative_rms")
    distance = _column(source, "nearest_neighbour_km")
    codes = [r["code"] for r in source]
    band = budget["magnetic_field_vector_error_150s_band"]
    if sorted(band) != sorted(codes):
        raise ValueError("budget_study.json and source_study.csv cover different observatories")
    peaks = _column(source, "observed_peak_nt")
    withheld = int(np.argmax(peaks))
    closest = int(np.argmin(distance))
    farthest = int(np.argmax(distance))
    close_band = distance <= np.percentile(distance, 25)
    return {
        "nObservatoriesTested": f"{len(source)}",
        "withheldCode": codes[withheld],
        "withheldPeak": f"{peaks[withheld]:.0f}",
        "withheldPredictedPeak": f"{_column(source, 'predicted_peak_nt')[withheld]:.0f}",
        "closeKm": f"{distance[closest]:.0f}",
        "closeVectorWorst": _percent(float(vector[close_band].max())),
        "farCode": codes[farthest],
        "farKm": f"{distance[farthest]:.0f}",
        "farVector": _percent(float(vector[farthest])),
        "sourcePeakMedian": _percent(float(np.median(peak))),
        "sourceVectorMedian": _percent(float(np.median(vector))),
        "sourceBandVectorMedian": _percent(float(np.median(list(band.values())))),
        "observatoryKm": f"{np.median(distance):.0f}",
        "siteKm": f"{np.median(site_km):.0f}",
        "isolationRatio": f"{np.median(distance) / np.median(site_km):.1f}",
    }


def budget_macros(budget: dict) -> dict[str, str]:
    """The matched comparison of the magnetic and ground terms."""
    vector, peak = budget["vector_quartiles"], budget["peak_quartiles"]
    values = {
        "budgetTensors": f"{budget['tensors']}",
        "budgetPairs": f"{budget['pairs']}",
        "budgetObservatories": f"{len(budget['observatories'])}",
        "budgetExceedPercent": _percent(budget["magnetic_exceeds_ground_fraction"]),
    }
    for name, key in (("Magnetic", "magnetic"), ("Ground", "ground"), ("Chain", "chain")):
        values[f"budget{name}Median"] = _percent(vector[key][1])
        values[f"budget{name}PeakMedian"] = _percent(peak[key][1])
    return values


def processing_macros() -> dict[str, str]:
    """Parameters of the Fourier processing, read from the code that applies them."""
    import importlib.util

    from mt_tl.timeseries import geoelectric_field

    spec = importlib.util.spec_from_file_location(
        "run_emtf_study", REPOSITORY / "scripts" / "run_emtf_study.py")
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    series = inspect.signature(geoelectric_field).parameters
    drive = inspect.signature(study.electric_field_error).parameters
    words = {2: "twice", 3: "three times", 4: "four times"}
    samples = drive["n_samples"].default
    exponent = int(np.log2(samples))
    if 2 ** exponent != samples:
        raise ValueError("the synthetic drive length is no longer a power of two")
    if study.STORM_MIN_PERIOD_FACTOR * 60.0 != STORM_LOWER_S:
        raise ValueError("the storm lower period no longer matches run_emtf_study")
    return {
        "taperEachPercent": f"{50.0 * series['taper_fraction'].default:g}",
        "padWord": words[series["pad_factor"].default],
        "syntheticExponent": f"{exponent}",
        "syntheticIntervalS": f"{drive['sample_interval'].default:g}",
        "bandEdgeDecades": f"{inspect.signature(study.band_window).parameters['edge'].default:g}",
    }


def processing_audit_macros(audit: dict) -> dict[str, str]:
    """Size of the two effects that the study processing removes."""
    antisymmetry = audit["synthetic_projected_antisymmetry_field"]
    leakage = audit["synthetic_outside_band_field"]
    return {
        "procAntisymMedian": _percent(antisymmetry["median"], 1),
        "procAntisymMax": _percent(antisymmetry["max"]),
        "procLeakMedian": _percent(leakage["median"], 1),
        "procLeakMax": _percent(leakage["max"]),
    }


def secs_macros() -> dict[str, str]:
    """Configuration of the magnetic reconstruction, read from the code that runs it."""
    import importlib.metadata

    from mt_tl.observatory import load_storm
    from mt_tl.source import SourceGrid, predict_field

    grid = SourceGrid.north_america()
    storm = inspect.signature(load_storm).parameters
    predict = inspect.signature(predict_field).parameters
    return {
        "secsLatitudes": f"{grid.latitudes.size}",
        "secsLongitudes": f"{grid.longitudes.size}",
        "secsSystems": f"{grid.n_systems}",
        "secsHeightKm": f"{grid.height_m / 1000.0:.0f}",
        "secsLatMin": f"{grid.latitudes.min():.0f}",
        "secsLatMax": f"{grid.latitudes.max():.0f}",
        "secsLonWest": f"{-grid.longitudes.min():.0f}",
        "secsLonEast": f"{-grid.longitudes.max():.0f}",
        "secsSpacingLat": f"{np.diff(grid.latitudes)[0]:.0f}",
        "secsSpacingLon": f"{np.diff(grid.longitudes)[0]:.0f}",
        "secsEpsilon": f"{predict['epsilon'].default:g}",
        "pysecsVersion": importlib.metadata.version("pysecs"),
        "gapSamples": f"{storm['max_gap_samples'].default}",
        "gapPercent": _percent(storm["max_gap_fraction"].default),
    }


def observatory_macros(audit: dict, stations: list[dict[str, str]]) -> dict[str, str]:
    """How many of the observatory records are of each data type."""
    if [s["code"] for s in audit["stations"]] != [r["code"] for r in stations]:
        raise ValueError("observatory_audit.json and observatories.csv list different stations")
    for station in audit["stations"]:
        if len({day["data_type"].lower() for day in station["days"]}) != 1:
            raise ValueError(f"{station['code']} changes data type between days")
    types = {name: 0 for name in ("definitive", "quasi-definitive", "provisional", "variation")}
    for name, count in audit["data_types"].items():
        if name not in types:
            raise KeyError(f"no macro for observatory data type {name}")
        types[name] = count
    agencies = {"USGS": 0, "GSC": 0}
    for station in audit["stations"]:
        source = station["days"][0]["source"]
        if "Canada" in source:
            agencies["GSC"] += 1
        elif "USGS" in source or "United States Geological Survey" in source:
            agencies["USGS"] += 1
        else:
            raise KeyError(f"no macro for observatory data source {source}")
    return {
        "nObsUSGS": f"{agencies['USGS']}",
        "nObsGSC": f"{agencies['GSC']}",
        "obsDefinitive": SMALL_WORDS.get(types["definitive"], str(types["definitive"])),
        "obsQuasiDefinitive": SMALL_WORDS.get(types["quasi-definitive"],
                                              str(types["quasi-definitive"])),
        "obsProvisional": SMALL_WORDS.get(types["provisional"], str(types["provisional"])),
        "obsVariation": f"{types['variation']}",
    }


def selection_macros(audit: dict, provenance: dict) -> dict[str, str]:
    """Counts by selection stage and the archive bundles that supplied the files."""
    from mt_tl.emtf import select_inventory_sites, usable_band

    dates = {name.split("_")[2].split("T")[0] for name in audit["bundles"]}
    if len(dates) != 1:
        raise ValueError(f"archive bundles span more than one date: {sorted(dates)}")
    year, month, day = (int(part) for part in dates.pop().split("-"))
    months = ("January", "February", "March", "April", "May", "June", "July", "August",
              "September", "October", "November", "December")
    periods = audit["periods"]
    collections = {"USArray": 0, "USMTArray": 0, "USGS": 0}
    for source in provenance["sources"]:
        folder = Path(source["path"]).parts[1].split(".")[0].removeprefix("MT_TF_")
        key = "USGS" if folder.startswith("USGS-") else folder
        if key not in collections:
            raise KeyError(f"no macro for the transfer function collection {folder}")
        collections[key] += 1
    if sum(collections.values()) != audit["sites"]:
        raise ValueError("transfer function collections do not account for every site")
    if audit["sign_conventions"] != {r"exp(+ i\omega t)": audit["sites"]}:
        raise ValueError(f"archive files declare other sign conventions: {audit['sign_conventions']}")
    if audit["impedance_units"] != {"[mV/km]/[nT]": audit["sites"]}:
        raise ValueError(f"archive files declare other impedance units: {audit['impedance_units']}")
    return {
        "nArchiveFiles": f"{provenance['files']}",
        "nSitesUSArray": f"{collections['USArray']}",
        "nSitesUSMTArray": f"{collections['USMTArray']}",
        "nSitesUSGS": f"{collections['USGS']}",
        "nArchiveBundles": SMALL_WORDS[len(audit["bundles"])],
        "emtfBundleDate": f"{day} {months[month - 1]} {year}",
        "nPeriodsArchived": f"{periods['archived']}",
        "nPeriodsInBand": f"{periods['in_band']}",
        "nPeriodsNotFinite": f"{periods['not_finite']}",
        "nPeriodsImprecise": f"{periods['imprecise']}",
        "nPeriodsRetained": f"{periods['retained']}",
        "minimumPeriods": f"{inspect.signature(select_inventory_sites).parameters['min_bands'].default}",
        "errorScreenPercent": _percent(
            inspect.signature(usable_band).parameters["max_relative_error"].default),
    }


def covariance_macros(audit: dict) -> dict[str, str]:
    """How the archived impedance variance is defined and used."""
    cross = audit["cross_covariance_bound_fraction_of_projection_variance"]
    return {
        "covVarianceMismatch": f"{audit['variance_equals_residual_times_inverse_signal_max_relative_difference']:.0e}",
        "covCrossMedian": _percent(cross["median"]),
        "covCrossNinety": _percent(cross["p90"]),
        "covCrossMax": _percent(cross["max"]),
        "covCrossAboveTen": f"{cross['periods_above_0p1']}",
        "covCrossSitesAboveTen": f"{cross['sites_with_any_period_above_0p1']}",
        "covInvalidPeriods": f"{audit['invalid_covariance_periods']}",
        "covInvalidSites": _join(audit["invalid_covariance_sites"]),
        "covInvalidSiteCount": SMALL_WORDS.get(len(audit["invalid_covariance_sites"]),
                                               str(len(audit["invalid_covariance_sites"]))),
        "covKrigingFloor": _percent(audit["kriging_inversion_periods_where_5_percent_floor_sets_error"]),
        "covGroundRhoFloor": _percent(audit["ground_inversion_periods_where_rho_floor_sets_error"]),
        "covGroundPhaseFloor": _percent(audit["ground_inversion_periods_where_phase_floor_sets_error"]),
    }


def kriging_audit_macros(sensitivity: dict, diagnosis: dict) -> dict[str, str]:
    """Sensitivity of the regional predictions, simple baselines, and the extreme cases."""
    by_name = {entry["setting"]: entry for entry in sensitivity["summary"]}
    reference = by_name["baseline"]
    covariance_settings = [e for e in sensitivity["summary"] if "mean_coverage" in e]
    errors = [e["median_scalar_error"] for e in covariance_settings]
    coverage = [e["mean_coverage"] for e in covariance_settings]
    extremes = diagnosis["extremes"]
    prior = diagnosis["prior_influence"]
    ratio = np.array(prior["median_posterior_to_prior_variance"])
    share = np.array(prior["inversion_share_of_spread"])
    above_half = prior["sites_with_ratio_above_half"]
    local_sites = sorted(c["site"] for c in extremes["cases"]
                         if c["local_fit_also_100_at_failing"] > 0)
    return {
        "sensSettings": f"{len(covariance_settings) - 1}",
        "sensReferenceScalar": _percent(reference["median_scalar_error"], 1),
        "sensReferenceCoverage": _percent(reference["mean_coverage"], 1),
        "sensNearestScalar": _percent(by_name["nearest retained profile"]["median_scalar_error"], 1),
        "sensMeanScalar": _percent(by_name["mean of retained profiles"]["median_scalar_error"], 1),
        "sensReferenceHundred": f"{reference['targets_with_factor_100']}",
        "sensNearestHundred": f"{by_name['nearest retained profile']['targets_with_factor_100']}",
        "sensMeanHundred": f"{by_name['mean of retained profiles']['targets_with_factor_100']}",
        "sensErrorLow": _percent(min(errors), 1),
        "sensErrorHigh": _percent(max(errors), 1),
        "sensCoverageLow": _percent(min(coverage), 1),
        "sensCoverageHigh": _percent(max(coverage), 1),
        "sensDeconvolvedScalar": _percent(
            by_name["inversion variance removed from sample covariance"]["median_scalar_error"], 1),
        "sensUnpropagatedCoverage": _percent(
            by_name["inversion covariance not propagated"]["mean_coverage"], 1),
        "sensSeed": f"{sensitivity['seed']}",
        "extremeSites": f"{extremes['sites']}",
        "extremeBandSites": f"{extremes['sites_with_band_of_three_or_more']}",
        "extremeIsolatedSites": f"{extremes['sites_isolated_single_period']}",
        "extremeOver": f"{extremes['failing_overpredicted']}",
        "extremeUnder": f"{extremes['failing_underpredicted']}",
        "extremeLocalAlso": f"{extremes['failing_where_local_fit_also_fails']}",
        "extremeLocalAll": f"{extremes['local_fit_failing_site_periods']}",
        "extremeLocalSites": " and ".join(local_sites),
        "extremeOtherLocalMax": f"{max(c['local_fit_factor_at_failing_median'] for c in extremes['cases'] if c['local_fit_also_100_at_failing'] == 0):.2f}",
        "extremeMeasurementMax": _percent(max(
            c["measurement_relative_error_at_failing_median"] for c in extremes["cases"]), 1),
        "priorRatioLow": f"{ratio.min():.3f}",
        "priorRatioHigh": f"{ratio.max():.2f}",
        "priorTopSites": f"{above_half[0]}",
        "priorBottomSites": f"{above_half[-1]}",
        "priorShareLow": _percent(float(share.min())),
        "priorShareHigh": _percent(float(share.max())),
    }


def site_location_macros(emtf: list[dict[str, str]]) -> dict[str, str]:
    """Coordinates of the displayed sites, checked against archived metadata."""
    inputs = load_figure_inputs(REPOSITORY / "data")
    path = REPOSITORY / "data" / "figure_site_metadata.json"
    metadata = json.loads(path.read_text())
    if metadata["schema"] != 1:
        raise ValueError(f"unsupported site metadata schema in {path}")
    rows = {row["site"]: row for row in emtf}
    thicknesses = inputs["fit0_thickness_m"]
    values = {"fitLayerCount": str(len(thicknesses) + 1),
              "fitShallowInterfaceM": f"{thicknesses[0]:.0f}",
              "fitDeepInterfaceKm": f"{thicknesses.sum() / 1000:.1f}"}
    for index, prefix in enumerate(("fitLow", "fitHigh")):
        code = str(inputs[f"fit{index}_site"])
        if code not in metadata["sites"]:
            raise ValueError(f"missing archived location metadata for MT site {code}")
        site = metadata["sites"][code]
        if site["datum"] != "WGS84":
            raise ValueError(f"MT site {code} has a datum other than the stated WGS84")
        values[prefix + "Site"] = code
        values[prefix + "Name"] = site["name"]
        for coordinate in ("latitude", "longitude"):
            value = float(rows[code][coordinate])
            if not np.isclose(value, site[coordinate], rtol=0.0, atol=1e-9):
                raise ValueError(f"{coordinate} for MT site {code} disagrees with the archive")
            values[prefix + coordinate.capitalize()] = f"{value:.6f}"
    return values


def example_macros() -> dict[str, str]:
    """Values the text quotes for the uniform half space and the displayed sites.

    The half space numbers follow from the constants of the worked example,
    resistivity 100 ohm m and period 100 s, and are computed here rather than
    typed so that a change to either constant changes every sentence that
    quotes them. The period facts of the two displayed sites are read from the
    archived measurements the figure uses, so the caption and the figure cannot
    disagree.
    """
    from mt_tl.constants import MU0
    from mt_tl.impedance import skin_depth

    rho, period = 100.0, 100.0
    omega = 2.0 * np.pi / period
    gain_mv_km_per_nt = np.sqrt(omega * rho / MU0) * 1.0e-3
    delta_m = float(skin_depth(rho, period))
    phase_delay_s = delta_m / (omega * delta_m)
    group_delay_s = phase_delay_s / 2.0

    measured = np.load(REPOSITORY / "data" / "response_measurements.npz")
    periods = [np.asarray(measured[f"fit{i}_period_s"], dtype=float) for i in (0, 1)]
    if periods[0].size != periods[1].size or not np.allclose(periods[0], periods[1]):
        raise ValueError("the two displayed sites do not share one set of periods")
    reference_target = 102.4
    reference = float(periods[0][np.argmin(np.abs(periods[0] - reference_target))])

    return {
        "halfSpaceGain": f"{gain_mv_km_per_nt:.3f}",
        "halfSpaceField": f"{100.0 * gain_mv_km_per_nt:.1f}",
        "exampleSkinDepthKm": f"{delta_m / 1000.0:.3f}",
        "examplePhaseDelay": f"{phase_delay_s:.2f}",
        "exampleGroupDelay": f"{group_delay_s:.2f}",
        "measuredPeriodCount": f"{periods[0].size}",
        "measuredPeriodMin": f"{periods[0].min():.3f}",
        "measuredPeriodMax": f"{periods[0].max():.3f}",
        "measuredReferencePeriod": f"{reference:.1f}",
    }



SMALL_WORDS = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
               6: "six", 7: "seven", 8: "eight", 9: "nine"}


def _join(words: list[str]) -> str:
    if len(words) <= 2:
        return " and ".join(words)
    return ", ".join(words[:-1]) + ", and " + words[-1]


def refusal_clause(excluded: list[dict], lower_s: float) -> str:
    """The clause that names the sites a storm comparison excludes, and why.

    Generated rather than written around a number, because a sentence built as
    "N site ... is excluded" is wrong for every N but one. The stated reason is
    checked against each site's retained periods, so the clause cannot give a
    reason that the data do not support.
    """
    limit = STORM_SPAN_FACTOR * lower_s
    for entry in excluded:
        if entry["shortest_retained_s"] > lower_s or entry["longest_retained_s"] >= limit:
            raise ValueError(f"site {entry['site']} is not excluded by the span requirement "
                             f"above {lower_s:g} s")
    if not excluded:
        return "every site meets this requirement"
    excluded = sorted(excluded, key=lambda entry: entry["site"])
    names = _join([entry["site"] for entry in excluded])
    periods = _join([rf"\SI{{{entry['longest_retained_s']:.0f}}}{{\second}}"
                     for entry in excluded])
    limit_tex = rf"\SI{{{limit:.0f}}}{{\second}}"
    if len(excluded) == 1:
        return (f"one site, {names}, is excluded because its longest retained period, "
                f"{periods}, is shorter than {limit_tex}")
    word = SMALL_WORDS.get(len(excluded), str(len(excluded)))
    return (f"{word} sites, {names}, are excluded because their longest retained periods, "
            f"{periods}, are shorter than {limit_tex}")


def check_claims(values: dict[str, str], floor_storm_percent: float,
                 kriging: dict | None = None) -> list[str]:
    """Qualitative statements the manuscript makes about these numbers.

    A macro keeps a number true after a rerun, but the sentence around it can
    still assert an ordering the new number contradicts. Each entry here is a
    claim the prose makes, tested against the values it rests on. The returned
    list names every claim that no longer holds, and main refuses to write the
    numbers while it is not empty, so the text has to be revised first.
    """
    v = {k: float(x) for k, x in values.items() if k not in TEXT_KEYS}
    failed = []

    def claim(holds: bool, statement: str) -> None:
        if not holds:
            failed.append(statement)

    claim(abs(v["syntheticPeakMedian"] - v["stormPeakMedian"]) <= 5.0,
          "the ground section says the synthetic and recorded drives give similar median "
          "peak errors")
    for drive in ("synthetic", "storm"):
        claim(v[drive + "VectorMedian"] > v[drive + "MagnitudeMedian"],
              "the ground section says the vector error exceeds the error in horizontal "
              "magnitude")
        claim(v[drive + "ReductionMedian"] > max(v[drive + "MisfitMedian"],
                                                 v[drive + "ProcessingMedian"]),
              "the ground section says tensor reduction produces the largest median vector "
              "discrepancy")
        claim(10.0 * max(v[drive + "MisfitMedian"], v[drive + "ProcessingMedian"])
              < v[drive + "ReductionMedian"],
              "the ground section says the misfit and processing terms are an order of "
              "magnitude smaller than the reduction term")
    claim(v["stormPeakMedian"] > 10.0 * floor_storm_percent,
          "the ground section says the median peak error exceeds the control processing "
          "discrepancy")
    claim(abs(v["lateStormVectorMedian"] - v["stormVectorMedian"]) <= 1.0
          and abs(v["lateStormPeakMedian"] - v["stormPeakMedian"]) <= 1.0,
          "the ground section says a lower period of 300 s changes the median errors by at "
          "most one percentage point")
    claim(v["nLowAsymmetry"] < v["nSites"] / 2.0,
          "the ground section says only a minority of sites are near layered")
    claim(v["nFitTarget"] > v["nSites"] / 2.0,
          "the ground section says most layered fits reach the target misfit")

    claim(float(values["withheldPredictedPeak"]) < float(values["withheldPeak"]),
          "the source section says the predicted peak at the most disturbed withheld "
          "station falls short of the recorded peak")
    claim(v["farVector"] < v["closeVectorWorst"],
          "the source section says the most isolated station is reconstructed better than "
          "the worst of the closest")
    claim(v["sourceBandVectorMedian"] > v["sourceVectorMedian"],
          "the source section says restricting the magnetic comparison to periods from "
          "150 s increases the median vector error")
    claim(v["isolationRatio"] > 1.0,
          "the source section says the withheld observatories are more isolated than the "
          "MT sites")
    claim(v["budgetMagneticMedian"] > v["budgetGroundMedian"]
          and v["budgetMagneticPeakMedian"] > v["budgetGroundPeakMedian"],
          "the budget says the magnetic term exceeds the ground term in both medians")
    claim(v["budgetExceedPercent"] > 50.0,
          "the budget says the magnetic term is the larger in most pairs")
    claim(abs(v["budgetChainMedian"] - v["budgetMagneticMedian"])
          < abs(v["budgetChainMedian"] - v["budgetGroundMedian"]),
          "the budget says the combined calculation is closer to the magnetic term than to "
          "the ground term")

    claim(v["covVarianceMismatch"] < 1e-5,
          "the appendix says the archived variance equals the product of the residual and "
          "inverse signal covariance diagonals")
    claim(v["nVectorBelowMagnitude"] == 0,
          "the conclusion says measures of magnitude alone understate the vector "
          "discrepancy, which holds at every site")
    claim(v["covCrossMax"] <= 100.0,
          "the appendix reports a bound capped by the Cauchy-Schwarz limit")
    claim(v["covCrossMedian"] < 10.0,
          "the appendix says the median bound on the omitted cross covariance is below "
          "ten per cent")
    claim(v["covKrigingFloor"] > 50.0 and v["covGroundRhoFloor"] > 50.0,
          "the appendix says the minimum uncertainties set the weights at most periods")

    claim(v["sensReferenceScalar"] < min(v["sensNearestScalar"], v["sensMeanScalar"]),
          "the kriging section says kriging has a lower median error than both baselines")
    claim(v["sensMeanHundred"] < v["sensReferenceHundred"] < v["sensNearestHundred"],
          "the kriging section says the retained mean has fewer extreme targets than "
          "kriging and the nearest profile more")
    claim(v["sensCoverageHigh"] - v["sensCoverageLow"] > v["sensErrorHigh"] - v["sensErrorLow"],
          "the kriging section says coverage is more sensitive to the covariance settings "
          "than the median error")
    claim(v["extremeBandSites"] > v["extremeSites"] / 2.0,
          "the kriging section says most extreme targets fail over a band of periods")
    claim(v["extremeOtherLocalMax"] < 2.0 and v["extremeMeasurementMax"] < 10.0,
          "the kriging section says that at the other extreme targets the local fit agrees "
          "with precise measurements, so the discrepancy arises in the interpolation")
    claim(v["priorRatioHigh"] < 0.25,
          "the appendix says the data reduce the prior variance at least fourfold in the "
          "median at every depth")

    if kriging is not None:
        errors = kriging['validation']
        claim(v["extremeSites"] == v["krigeHundredSites"],
              "the extreme case diagnosis covers the targets the kriging section counts")
        claim(v["extremeLocalAlso"] < v["krigeHundredPeriods"] / 2.0,
              "the kriging section says the local fit already fails at a minority of the "
              "extreme periods")
        claim(v["krigeCoveragePooled"] < 95.0,
              "the kriging section says pooled coverage falls below the nominal 95 per cent")
        claim(errors.scalar_relative_error.median() > errors.loo_scalar_error.median(),
              'regional withholding increases the median impedance prediction error')
        claim(errors.tensor_relative_error.median() > errors.loo_tensor_error.median(),
              'regional withholding increases the median error across all tensor entries')
        claim(errors.nearest_km.median() > errors.loo_nearest_km.median(),
              'regional withholding increases the nearest retained distance')
        claim(kriging['maxima'].rho_factor.ge(100).any(),
              'some apparent resistivity discrepancies span two orders of magnitude')
        claim(kriging['maxima'].rho_factor.lt(10).any(),
              'large apparent resistivity discrepancies are not universal')
    return failed


def _floor_storm_percent() -> float:
    path = TABLES / "validation_numbers.tex"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found; run scripts/run_validation.py before this script")
    for line in path.read_text().splitlines():
        if "\\floorStorm}" in line:
            return float(line.rsplit("{", 1)[1].rstrip("}"))
    raise KeyError("floorStorm missing from validation_numbers.tex")


def write_model_table() -> None:
    """Write the illustrative model parameters from the figure inputs."""
    from mt_tl.model import ILLUSTRATIVE_MODELS

    lines = [
        r"\begin{tabular}{@{}p{0.40\textwidth}ll@{}}",
        r"\toprule",
        r"Model & Resistivity (\si{\ohm\metre}) & Thickness (\si{\kilo\metre}) \\",
        r"\midrule",
    ]
    for model in ILLUSTRATIVE_MODELS.values():
        rho = ";".join(f"{value:g}" for value in model.resistivities)
        thickness = ";".join(f"{value / 1.0e3:g}" for value in model.thicknesses)
        thickness_tex = rf"\numlist{{{thickness}}}" if thickness else "None"
        lines.append(rf"{model.name} & \numlist{{{rho}}} & {thickness_tex} \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    target = TABLES / "model_parameters.tex"
    target.write_text("\n".join(lines) + "\n")
    log.info("wrote %s", target)


def _cells(values: np.ndarray, digits: int, quantiles: tuple[int, ...]) -> str:
    return " & ".join(f"{q:.{digits}f}" for q in np.percentile(values, quantiles))


def ground_table(emtf: list[dict[str, str]]) -> str:
    """Distributions of the tensor diagnostics, the fits, and the field discrepancies."""
    quantiles = (25, 50, 75, 90)

    def row(label: str, key: str, digits: int) -> str:
        values = _column(emtf, key)
        return rf"\quad {label} & {_cells(values[np.isfinite(values)], digits, quantiles)} \\"

    def block(title: str, prefix: str) -> list[str]:
        count = int(np.isfinite(_column(emtf, prefix + "vector_relative_error")).sum())
        return [
            rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{title}, {count} sites}}}} \\",
            row("peak error", prefix + "peak_relative_error", 3),
            row("error in horizontal magnitude", prefix + "waveform_relative_error", 3),
            row("vector error, fitted model against measured tensor",
                prefix + "vector_relative_error", 3),
            row(r"\quad projection against measured tensor",
                prefix + "reduction_vector_error", 3),
            row(r"\quad sampled fit against projection", prefix + "misfit_vector_error", 3),
            row(r"\quad direct evaluation against sampled fit", prefix + "processing_vector_error", 3),
        ]

    lines = [
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"Quantity & 25th & Median & 75th & 90th \\",
        r"\midrule",
        rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{Measured tensors and layered fits, {len(emtf)} sites}}}} \\",
        row("off diagonal magnitude asymmetry", "asymmetry", 2),
        row("Swift skew", "swift_skew", 2),
        row("weighted fit misfit", "fit_rms", 2),
        row(r"relative misfit to $Z_{xy}$", "relative_zxy", 2),
        row(r"relative misfit to $Z_{yx}$", "relative_zyx", 2),
        r"\addlinespace",
        *block("Synthetic disturbance", ""),
        r"\addlinespace",
        *block(rf"Recorded storm, periods from \SI{{{STORM_LOWER_S:.0f}}}{{\second}}", "storm_"),
        r"\addlinespace",
        rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{Recorded storm, periods from "
        rf"\SI{{{STORM_LATE_LOWER_S:.0f}}}{{\second}}, "
        rf"{int(np.isfinite(_column(emtf, 'storm300_vector_relative_error')).sum())} sites}}}} \\",
        row("peak error", "storm300_peak_relative_error", 3),
        row("vector error, fitted model against measured tensor",
            "storm300_vector_relative_error", 3),
        r"\bottomrule",
        r"\end{tabular}",
    ]
    return "\n".join(lines) + "\n"


def selection_table(values: dict[str, str]) -> str:
    """Sites and period estimates remaining after each selection stage."""
    retained_after_finite = int(values["nPeriodsInBand"]) - int(values["nPeriodsNotFinite"])
    rows = [
        ("Sites in the site list, one EMTF file each", values["nSites"], values["nPeriodsArchived"]),
        (r"Periods from \SIrange{10}{10000}{\second}", values["nSites"], values["nPeriodsInBand"]),
        ("Tensor entries and variances finite and positive", values["nSites"],
         f"{retained_after_finite}"),
        (rf"Complex standard error of $s$ at most \SI{{{values['errorScreenPercent']}}}{{\percent}} of $|s|$",
         values["nSites"], values["nPeriodsRetained"]),
        (rf"At least {values['minimumPeriods']} retained periods", values["nSites"],
         values["nPeriodsRetained"]),
        ("Layered fit at or below the target misfit", values["nFitTarget"], ""),
        (rf"Recorded storm, periods from \SI{{{STORM_LOWER_S:.0f}}}{{\second}}",
         values["nStormSites"], ""),
        (rf"Recorded storm, periods from \SI{{{STORM_LATE_LOWER_S:.0f}}}{{\second}}",
         values["nLateStormSites"], ""),
    ]
    lines = [r"\begin{tabular}{@{}lrr@{}}", r"\toprule",
             r"Stage & Sites & Period estimates \\", r"\midrule"]
    lines += [rf"{label} & {sites} & {periods} \\" for label, sites, periods in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def source_table(source: list[dict[str, str]], budget: dict, site_km: np.ndarray) -> str:
    """Magnetic reconstruction at the withheld observatories, on its own terms."""
    codes = [r["code"] for r in source]
    band = np.array([budget["magnetic_field_vector_error_150s_band"][c] for c in codes])
    quantiles = (25, 50, 75)
    lines = [
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        r"& 25th & Median & 75th \\",
        r"\midrule",
        rf"\multicolumn{{4}}{{@{{}}l}}{{\emph{{Magnetic field at {len(source)} withheld observatories}}}} \\",
        rf"\quad peak error & {_cells(_column(source, 'relative_peak_error'), 2, quantiles)} \\",
        rf"\quad vector error, full record & {_cells(_column(source, 'relative_rms'), 2, quantiles)} \\",
        rf"\quad vector error, periods from \SI{{{STORM_LOWER_S:.0f}}}{{\second}} & "
        rf"{_cells(band, 2, quantiles)} \\",
        rf"\quad distance to nearest remaining observatory (\si{{\kilo\metre}}) & "
        rf"{_cells(_column(source, 'nearest_neighbour_km'), 0, quantiles)} \\",
        r"\addlinespace",
        rf"\multicolumn{{4}}{{@{{}}l}}{{\emph{{{site_km.size} MT sites in the recorded storm comparison}}}} \\",
        rf"\quad distance to nearest observatory (\si{{\kilo\metre}}) & {_cells(site_km, 0, quantiles)} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    return "\n".join(lines) + "\n"


def budget_table(budget: dict) -> str:
    """The magnetic and ground terms propagated through the same measured tensors."""
    vector, peak = budget["vector_quartiles"], budget["peak_quartiles"]
    rows = [
        ("magnetic reconstruction", r"reconstructed", "measured tensor", "magnetic"),
        ("conductivity representation", "recorded", "layered fit", "ground"),
        ("both combined", "reconstructed", "layered fit", "chain"),
    ]
    lines = [
        r"\begin{tabular}{@{}lllrrrrrr@{}}",
        r"\toprule",
        r"& & & \multicolumn{3}{c}{Vector error} & \multicolumn{3}{c}{Peak error} \\",
        r"\cmidrule(lr){4-6}\cmidrule(l){7-9}",
        r"Term & Magnetic field & Ground response & 25th & Median & 75th & 25th & Median & 75th \\",
        r"\midrule",
    ]
    for label, field, ground, key in rows:
        cells = " & ".join(f"{q:.2f}" for q in (*vector[key], *peak[key]))
        lines.append(rf"{label} & {field} & {ground} & {cells} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def inversion_table() -> str:
    """The two layered inversions, read from the code and configuration that run them."""
    from mt_tl.inversion import (LOG_RHO_ERROR_FLOOR, PHASE_ERROR_FLOOR_DEG,
                                 REGULARISATION_WEIGHTS, fit_layered_model, layer_boundaries)

    method = _json(KRIGING_RESULTS / "configuration.json")
    interfaces = np.cumsum(layer_boundaries())
    bounds = inspect.signature(fit_layered_model).parameters["bounds_log_rho"].default
    weights = np.log10(REGULARISATION_WEIGHTS)
    kriging_interfaces = ";".join(f"{v / 1000:g}" for v in method["interfaces_m"])
    if method["error_sd"] != "max(sqrt((var_xy+var_yx)/8),0.05*abs((Zxy-Zyx)/2))":
        raise ValueError("the kriging error model differs from the one this table describes")
    rows = [
        ("Data", r"$\log_{10}\rho_a$ and phase of $s$", r"real and imaginary parts of $s$"),
        ("Parameter", r"$\log_{10}\rho$ of each layer, $\rho$ in \si{\ohm\metre}",
         r"$\log_{10}\sigma$ of each layer, $\sigma$ in \si{\siemens\per\metre}"),
        ("Layers", rf"{interfaces.size + 1}, interfaces log spaced from "
                   rf"\SI{{{interfaces[0]:.0f}}}{{\metre}} to \SI{{{interfaces[-1] / 1000:.1f}}}{{\kilo\metre}}",
         rf"{method['layers']}, interfaces at \numlist{{{kriging_interfaces}}}~\si{{\kilo\metre}}"),
        ("Standard error", rf"propagated from $\operatorname{{VAR}}(s)$, at least "
                           rf"\num{{{LOG_RHO_ERROR_FLOOR:g}}} in $\log_{{10}}\rho_a$ and "
                           rf"\SI{{{PHASE_ERROR_FLOOR_DEG:g}}}{{\degree}} in phase",
         r"$\sqrt{\operatorname{VAR}(s)/2}$ for each part, at least \SI{5}{\percent} of $|s|$"),
        ("Penalty", r"first differences of $\log_{10}\rho$",
         rf"Gaussian prior: adjacent differences with standard deviation "
         rf"\num{{{method['prior_adjacent_difference_sd']:g}}}, departures from "
         rf"${method['prior_mean_log10_sigma']:g}$ with standard deviation "
         rf"\num{{{method['prior_independent_sd']:g}}}"),
        ("Penalty weight", rf"largest of {REGULARISATION_WEIGHTS.size} weights from "
                           rf"$10^{{{weights[0]:g}}}$ to $10^{{{weights[-1]:g}}}$ that reaches a "
                           r"misfit of 1, otherwise the lowest misfit",
         "fixed, the same at every site"),
        ("Bounds", rf"${bounds[0]:g}\le\log_{{10}}\rho\le{bounds[1]:g}$", "none"),
        ("Optimiser", "trust region reflective least squares",
         "trust region reflective least squares from two starting profiles"),
        ("Result", "one profile", "profile at the posterior mode and the inverse "
                                  "Gauss--Newton covariance"),
    ]
    lines = [r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.15\textwidth}"
             r"*{2}{>{\raggedright\arraybackslash}p{0.39\textwidth}}@{}}",
             r"\toprule",
             r"& Fit to measured tensors & Fit supplied to kriging \\",
             r"\midrule"]
    lines += [rf"{a} & {b} & {c} \\" for a, b, c in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


SENSITIVITY_LABELS = {
    "baseline": "Settings used in the main text",
    "nugget 0.05": r"Process nugget \num{0.05}",
    "nugget 0.2": r"Process nugget \num{0.2}",
    "sample covariance only": "Sample covariance between depths only",
    "smooth covariance only": "Smooth covariance between depths only",
    "standard deviation floor 0.1": r"Standard deviation floor \num{0.1}",
    "standard deviation floor 0.4": r"Standard deviation floor \num{0.4}",
    "correlation length 100 km only": r"Correlation length fixed at \SI{100}{\kilo\metre}",
    "correlation length 400 km only": r"Correlation length fixed at \SI{400}{\kilo\metre}",
    "inversion variance removed from sample covariance":
        "Mean inversion covariance removed from sample covariance",
    "inversion covariance not propagated": "Inversion covariance omitted",
    "prior adjacent sd 0.5": r"Prior adjacent standard deviation \num{0.5}",
    "prior adjacent sd 1.5": r"Prior adjacent standard deviation \num{1.5}",
    "nearest retained profile": "Baseline: nearest retained profile",
    "mean of retained profiles": "Baseline: mean of the retained profiles",
}


def sensitivity_table(sensitivity: dict) -> str:
    """Regional results under each alternative setting and the two baselines."""
    lines = [
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"& \multicolumn{2}{c}{Median error (\si{\percent})} & Targets & "
        r"\multicolumn{2}{c}{Coverage (\si{\percent})} \\",
        r"\cmidrule(lr){2-3}\cmidrule(l){5-6}",
        r"Setting & $s$ & All entries & factor $\ge100$ & Mean & Regions \\",
        r"\midrule",
    ]
    baselines = ("nearest retained profile", "mean of retained profiles")
    ordered = ([e for e in sensitivity["summary"] if e["setting"] not in baselines]
               + [e for e in sensitivity["summary"] if e["setting"] in baselines])
    for entry in ordered:
        if entry["setting"] not in SENSITIVITY_LABELS:
            raise KeyError(f"no label for sensitivity setting {entry['setting']}")
        if entry["setting"] == baselines[0]:
            lines.append(r"\addlinespace")
        coverage = ""
        if "mean_coverage" in entry:
            coverage = (f"{100 * entry['mean_coverage']:.1f} & "
                        f"{100 * entry['regional_coverage_low']:.1f}--"
                        f"{100 * entry['regional_coverage_high']:.1f}")
        else:
            coverage = " & "
        lines.append(rf"{SENSITIVITY_LABELS[entry['setting']]} & "
                     rf"{100 * entry['median_scalar_error']:.1f} & "
                     rf"{100 * entry['median_tensor_error']:.1f} & "
                     rf"{entry['targets_with_factor_100']} & {coverage} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def extremes_table(diagnosis: dict) -> str:
    """Every regional target with an apparent resistivity factor of 100 or more."""
    lines = [
        r"\begin{tabular}{@{}llrrlrrr@{}}",
        r"\toprule",
        r"& & Periods & Longest & Failing periods & Largest & Local fit & Measurement \\",
        r"Region & Site & failing & run & (\si{\second}) & factor & factor & error (\si{\percent}) \\",
        r"\midrule",
    ]
    for case in diagnosis["extremes"]["cases"]:
        if case["overpredicted"] and case["underpredicted"]:
            raise ValueError(f"mixed direction at {case['site']} needs a column for it")
        low, high = case["failing_period_range_s"]
        span = (rf"\num{{{low:.0f}}}" if f"{low:.0f}" == f"{high:.0f}"
                else rf"\numrange{{{low:.0f}}}{{{high:.0f}}}")
        lines.append(
            rf"{case['region']} & {case['site']} & {case['failing_periods']} of {case['periods']} & "
            rf"{case['longest_failing_run']} & {span} "
            rf"({'over' if case['overpredicted'] else 'under'}) & "
            rf"\num{{{case['max_factor']:.0f}}} & "
            rf"\num{{{case['local_fit_factor_at_failing_median']:.3g}}} & "
            rf"{100 * case['measurement_relative_error_at_failing_median']:.1f} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main() -> int:
    from mt_tl.source import great_circle_km

    emtf = _rows(REPOSITORY / "data" / "emtf_study.csv")
    source = _rows(REPOSITORY / "data" / "source_study.csv")
    stations = _rows(REPOSITORY / "data" / "observatories.csv")
    budget = _json(REPOSITORY / "data" / "budget_study.json")
    selection_audit = _json(REPOSITORY / "data" / "selection_audit.json")
    covariance_audit = _json(REPOSITORY / "data" / "covariance_audit.json")
    provenance = _json(REPOSITORY / "data" / "emtf_provenance.json")
    sensitivity = _json(KRIGING_RESULTS / "regional_withholding" / "sensitivity.json")
    diagnosis = _json(KRIGING_RESULTS / "regional_withholding" / "extremes.json")

    storm = np.isfinite(_column(emtf, "storm_vector_relative_error"))
    station_latitude = _column(stations, "latitude")
    station_longitude = _column(stations, "longitude")
    site_km = np.array([
        great_circle_km(float(r["latitude"]), float(r["longitude"]),
                        station_latitude, station_longitude).min()
        for r in emtf])[storm]

    values = ground_macros(emtf)
    values.update(source_macros(source, site_km, budget))
    values.update(budget_macros(budget))
    values.update(secs_macros())
    values.update(processing_macros())
    values.update(selection_macros(selection_audit, provenance))
    values.update(covariance_macros(covariance_audit))
    values.update(processing_audit_macros(_json(REPOSITORY / "data" / "processing_audit.json")))
    values.update(kriging_audit_macros(sensitivity, diagnosis))
    values["nObservatories"] = f"{len(stations)}"
    values.update(observatory_macros(_json(REPOSITORY / "data" / "observatory_audit.json"),
                                     stations))

    selection = {r["quantity"]: r["value"] for r in _rows(
        REPOSITORY / "data" / "emtf_selection.csv")}
    if int(selection["fitted"]) != len(emtf):
        raise RuntimeError(
            "emtf_selection.csv and emtf_study.csv disagree on the number of "
            "sites; they come from different runs of the study")
    if int(selection["accepted"]) != len(emtf):
        raise RuntimeError("Some selected MT sites are missing from the reported analysis")
    if int(selection["storm_accepted"]) != int(values["nStormSites"]):
        raise RuntimeError("Recorded-storm site counts disagree between study outputs")
    excluded = selection_audit["storm_excluded"]
    if sorted(e["site"] for e in excluded.get("storm", [])) != sorted(
            provenance["storm_excluded_names"]):
        raise RuntimeError("selection_audit.json and emtf_provenance.json name different "
                           "storm exclusions; rerun scripts/audit_selection.py")
    values["refusalClause"] = refusal_clause(excluded.get("storm", []), STORM_LOWER_S)
    values["lateRefusalClause"] = refusal_clause(excluded.get("storm300", []),
                                                 STORM_LATE_LOWER_S)

    kriging = load_kriging_results(REPOSITORY)
    values.update(kriging['values'])
    for region in kriging['configuration']['regions']:
        name = ''.join(part.replace('-', '') for part in region['region'].split())
        values['krige' + name + 'Sites'] = str(len(region['withheld_sites']))
    failed = check_claims(values, _floor_storm_percent(), kriging)
    if failed:
        for claim in failed:
            print(f"claim no longer supported: {claim}", file=sys.stderr)
        print("revise the manuscript, then update check_claims to match it",
              file=sys.stderr)
        return 1

    write_model_table()
    tables = {
        "emtf_study.tex": ground_table(emtf),
        "selection.tex": selection_table(values),
        "source_study.tex": source_table(source, budget, site_km),
        "budget_study.tex": budget_table(budget),
        "inversions.tex": inversion_table(),
        "kriging_sensitivity.tex": sensitivity_table(sensitivity),
        "kriging_extremes.tex": extremes_table(diagnosis),
    }
    for name, text in tables.items():
        (TABLES / name).write_text(text)
    values.update(site_location_macros(emtf))
    values.update(example_macros())
    out = TABLES / "numbers.tex"
    lines = [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in values.items()]
    out.write_text("\n".join(lines) + "\n")

    for name, value in values.items():
        print(f"{name:24s} {value}")
    print(f"\nwrote {out.relative_to(REPOSITORY)} and {len(tables)} tables")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
