#!/usr/bin/env python3
"""
Role: Entry point that verifies the implementation against known results.
Description: Runs every check for which an independent answer exists, either in
closed form or from a second numerical route, and writes the measured deviations
to a LaTeX table the manuscript includes. The document therefore quotes numbers
this script produced rather than numbers typed by hand. A failing check exits
non zero so the build stops.
Author: Dennies Bor
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from mt_tl.constants import MU0, MV_PER_KM_PER_V_PER_M, NT_PER_TESLA  # noqa: E402
from mt_tl.fields import field_profile  # noqa: E402
from mt_tl.impedance import (  # noqa: E402
    apparent_resistivity,
    c_response,
    impedance_phase,
    intrinsic_impedance,
    skin_depth,
    surface_impedance,
    surface_impedance_matrix,
)
from mt_tl.logging_config import get_logger  # noqa: E402
from mt_tl.model import ILLUSTRATIVE_MODELS, LayeredEarth, half_space, two_layer  # noqa: E402

log = get_logger(__name__)

PERIODS = np.logspace(0, 4, 121)

FLOOR_PERIODS = np.logspace(1, 4, 26)
"""Period grid of the constructed site in check_study_floor, typical of the archive."""


@dataclass
class Check:
    """One verification result: what was compared, against what, and by how much."""

    name: str
    reference: str
    measured: float
    tolerance: float

    @property
    def passed(self) -> bool:
        return bool(np.isfinite(self.measured)) and self.measured <= self.tolerance


def check_half_space() -> list[Check]:
    """A uniform half space has a known apparent resistivity, phase, and C response."""
    rho = 137.0
    model = half_space(rho)
    z = surface_impedance(model, PERIODS)
    delta = skin_depth(rho, PERIODS)
    c = c_response(z, PERIODS)
    return [
        Check("Half space apparent resistivity",
              r"$\rho_a=\rho$",
              float(np.max(np.abs(apparent_resistivity(z, PERIODS) - rho) / rho)), 1e-14),
        Check("Half space impedance phase",
              r"$45^\circ$",
              float(np.max(np.abs(impedance_phase(z) - 45.0))), 1e-12),
        Check("Half space C response",
              r"$C=\delta(1-i)/2$",
              float(np.max(np.abs(c - delta * (1.0 - 1.0j) / 2.0) / delta)), 1e-14),
    ]


def check_recursion_against_matrices() -> list[Check]:
    """Wait's recursion and an accumulated product of layer matrices must agree."""
    worst = 0.0
    for model in ILLUSTRATIVE_MODELS.values():
        a = surface_impedance(model, PERIODS)
        b = surface_impedance_matrix(model, PERIODS)
        worst = max(worst, float(np.max(np.abs(a - b) / np.abs(a))))
    return [Check("Recursion against layer matrices", "identical",
                  worst, 1e-12)]


def check_layer_limits() -> list[Check]:
    """A layer that vanishes, that repeats itself, or that swallows the wave."""
    deep = half_space(100.0)
    reference = surface_impedance(deep, PERIODS)

    vanishing = two_layer(3.0, 1.0e-4, 100.0)
    thin = float(np.max(np.abs(surface_impedance(vanishing, PERIODS) - reference)
                        / np.abs(reference)))

    split = LayeredEarth(resistivities=np.array([100.0, 100.0, 100.0]),
                         thicknesses=np.array([4.0e3, 9.0e3]))
    invariance = float(np.max(np.abs(surface_impedance(split, PERIODS) - reference)
                              / np.abs(reference)))

    # The residual of the opaque layer test is bounded below by the wave that
    # does reach the interface, so the tolerance is the size of that term rather
    # than machine precision. At the longest period of the grid the layer is
    # 11.2 skin depths thick and the reflected term is of order exp(-2h/delta).
    thick_model = two_layer(50.0, 4.0e6, 5000.0)
    eta_upper = intrinsic_impedance(2.0 * np.pi / PERIODS, 50.0)
    opaque = float(np.max(np.abs(surface_impedance(thick_model, PERIODS) - eta_upper)
                          / np.abs(eta_upper)))

    return [
        Check("Layer of vanishing thickness", "half space below", thin, 1e-6),
        Check("Uniform layer split in two", "unsplit half space", invariance, 1e-13),
        Check("Layer of 11 skin depths", r"$\eta_1+O(e^{-2h/\delta})$", opaque, 1e-8),
    ]


def check_asymptotes() -> list[Check]:
    """A two layer response approaches the top layer, then the bottom layer.

    The two limits are not equally sharp. At short period the cover is opaque and
    the residual falls exponentially, so the check is tight. At long period the
    cover acts as a thin sheet whose conductance still shunts the basement
    impedance, and the residual falls only as the first power of frequency. The
    long period tolerance is set from that rate, not from machine precision.
    """
    model = two_layer(10.0, 5.0e3, 1000.0)
    short = np.array([1.0e-4])
    long = np.array([1.0e9])
    high = float(abs(apparent_resistivity(surface_impedance(model, short), short)[0]
                     - 10.0) / 10.0)
    low = float(abs(apparent_resistivity(surface_impedance(model, long), long)[0]
                    - 1000.0) / 1000.0)
    return [
        Check("Short period limit", r"$\rho_a\to\rho_1$", high, 1e-9),
        Check("Long period limit", r"$\rho_a\to\rho_N$", low, 1e-2),
    ]


def check_field_profile() -> list[Check]:
    """Downward continuation must reproduce the analytic decay and the surface ratio."""
    rho, period = 100.0, 300.0
    delta = float(skin_depth(rho, period))
    depth = np.linspace(0.0, 4.0 * delta, 400)
    profile = field_profile(half_space(rho), period, depth)
    analytic = np.exp(-(1.0 + 1.0j) * depth / delta)
    decay = float(np.max(np.abs(profile["electric"] / profile["electric"][0] - analytic)))

    model = ILLUSTRATIVE_MODELS["four_layer"]
    depths = np.array([0.0])
    ratio = field_profile(model, period, depths)["impedance"][0]
    direct = surface_impedance(model, np.array([period]))[0]
    surface = float(abs(ratio - direct) / abs(direct))

    boundary = model.interface_depths[1]
    above = field_profile(model, period, np.array([boundary - 1.0e-3]))
    below = field_profile(model, period, np.array([boundary + 1.0e-3]))
    continuity = float(max(
        abs(above["electric"][0] - below["electric"][0]) / abs(above["electric"][0]),
        abs(above["magnetic"][0] - below["magnetic"][0]) / abs(above["magnetic"][0]),
    ))

    return [
        Check("Half space depth profile", r"$e^{-(1+i)z/\delta}$", decay, 1e-13),
        Check("Surface ratio from the profile", "recursion", surface, 1e-13),
        Check("Tangential fields at an interface", "continuous", continuity, 1e-6),
    ]


def check_time_domain() -> list[Check]:
    """A driven sinusoid must return the analytic amplitude and phase of Z."""
    from mt_tl.timeseries import geoelectric_field

    model = ILLUSTRATIVE_MODELS["four_layer"]
    samples_per_cycle = 64
    worst_amplitude, worst_phase = 0.0, 0.0
    for period in np.logspace(1, 4, 13):
        dt = period / samples_per_cycle
        n = 96 * samples_per_cycle
        t = np.arange(n) * dt
        b_nt = 100.0 * np.sin(2.0 * np.pi * t / period)
        e = geoelectric_field(model, b_nt, dt, taper_fraction=0.20,
                              pad_factor=2)["electric_mv_per_km"]
        window = slice(30 * samples_per_cycle, 60 * samples_per_cycle)
        projection = 2.0 * np.mean(e[window]
                                   * np.exp(-2.0j * np.pi * t[window] / period))
        z = surface_impedance(model, np.array([period]))[0]
        expected = np.abs(z) * (100.0 / NT_PER_TESLA / MU0) * MV_PER_KM_PER_V_PER_M
        worst_amplitude = max(worst_amplitude,
                              float(abs(np.abs(projection) - expected) / expected))
        phase = np.angle(projection) + 0.5 * np.pi
        worst_phase = max(worst_phase,
                          float(abs(np.angle(np.exp(1j * (phase - np.angle(z)))))))
    return [
        Check("Driven sinusoid amplitude", r"$|Z|B_0/\mu_0$", worst_amplitude, 1e-7),
        Check("Driven sinusoid phase", r"$\arg Z$", worst_phase, 1e-7),
    ]


def _scientific(value: float) -> str:
    """Math mode rendering of a small positive number, or an exact zero."""
    if value == 0.0:
        return "0"
    exponent = int(np.floor(np.log10(value)))
    mantissa = value / 10.0 ** exponent
    if abs(mantissa - 1.0) < 5e-2:
        return f"10^{{{exponent}}}"
    return f"{mantissa:.1f} \\times 10^{{{exponent}}}"


def latex_table(checks: list[Check]) -> str:
    """Booktabs table body for inclusion in the manuscript."""
    lines = [
        r"\begin{tabular}{@{}llrrl@{}}",
        r"\toprule",
        r"Check & Reference & Tolerance & Deviation & Within tolerance \\",
        r"\midrule",
    ]
    for check in checks:
        lines.append(
            f"{check.name} & {check.reference} & "
            f"${_scientific(check.tolerance)}$ & ${_scientific(check.measured)}$ & "
            f"{'yes' if check.passed else 'no'} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def check_against_bezpy() -> list[Check]:
    """Cross validate against an independent published implementation.

    bezpy is the magnetotelluric package used in United States Geological Survey
    geoelectric hazard work. Its Site1d evaluates the same layered recursion and
    its convolve_fft applies the impedance to a time series. Agreement therefore
    tests this implementation against code written by other people, which the
    layer matrix route cannot do because it is a second path through the same
    reasoning.

    bezpy returns the impedance tensor in mV/km/nT, the convention the EMTF
    datatype definition specifies for archived transfer functions, so the
    conversion to ohm is a factor of 1e3 times the permeability of free space.
    The factor is not inferred here: bezpy applies 1e-3/MU when it emits Site1d
    impedances, which is the same constant inverted. It returns the four tensor
    entries in the order xx, xy, yx, yy, and for a layered earth only the off
    diagonal pair is non zero.

    Both comparisons were checked against bezpy 0.1.1 from the package index and
    against 0.5.0 from the repository, and agree to the same 3e-15. The fixes
    made between those versions are in read_xml, in the Delaunay interpolation
    weights, and in the default extrapolation outside the measured band. None of
    them reach the analytic synthesis of a layered model, so this check does not
    pin a version. Code that reads archived EMTF files does need the newer
    version, because the sign convention correction lives there.
    """
    try:
        from bezpy.mt import Site1d
    except ImportError as error:
        raise RuntimeError(
            "bezpy is required for the external cross validation. "
            "Install it with `pip install bezpy`, or see requirements.txt."
        ) from error

    to_ohm = 1.0e3 * MU0

    worst_impedance = 0.0
    for model in ILLUSTRATIVE_MODELS.values():
        site = Site1d(name="crosscheck",
                      thicknesses=list(model.thicknesses),
                      resistivities=list(model.resistivities))
        external = np.asarray(site.calcZ(1.0 / PERIODS)).reshape(4, -1)[1] * to_ohm
        internal = surface_impedance(model, PERIODS)
        worst_impedance = max(worst_impedance,
                              float(np.max(np.abs(external - internal)
                                           / np.abs(internal))))

    # bezpy pads to the next power of two above twice the record, so a record
    # that is itself a power of two is padded by exactly four. Matching that
    # padding, and disabling the taper and the mean removal that bezpy does not
    # apply, isolates the transfer function from the windowing choices.
    from mt_tl.synthetic import StormParameters, synthetic_storm
    from mt_tl.timeseries import geoelectric_field

    n_samples = 2 ** 13
    storm = synthetic_storm(StormParameters(duration_s=float(n_samples),
                                            sample_interval_s=1.0))
    magnetic = storm["magnetic_nt"] - storm["magnetic_nt"].mean()

    worst_time_domain = 0.0
    for model in ILLUSTRATIVE_MODELS.values():
        site = Site1d(name="crosscheck",
                      thicknesses=list(model.thicknesses),
                      resistivities=list(model.resistivities))
        external, _ = site.convolve_fft(np.zeros_like(magnetic), magnetic, dt=1.0)
        internal = geoelectric_field(model, magnetic, 1.0, taper_fraction=0.0,
                                     pad_factor=4)["electric_mv_per_km"]
        peak = float(np.max(np.abs(external)))
        worst_time_domain = max(worst_time_domain,
                                float(np.max(np.abs(internal - external))) / peak)

    return [
        Check("Impedance comparison", "Independent recursion",
              worst_impedance, 1e-12),
        Check("Time series comparison", "Independent convolution",
              worst_time_domain, 1e-12),
    ]


def check_study_floor() -> list[Check]:
    """The resolution of the archive study, measured on a site with no error.

    A site built to be exactly layered is scored by the same routine the study
    uses, against the model that generated it. The true ground error is zero, so
    whatever comes back is the error of the method itself. It is not zero,
    because the tensor is known only at its sampled periods and is interpolated
    between them while the layered model is exact at every frequency. The site
    carries 26 periods over the study band, which is typical of the archive, and
    both drives are tried: the synthetic one at ten seconds and a storm shaped
    one at the one minute sampling of the observatory records.
    """
    import importlib.util

    from mt_tl.emtf import MeasuredSite
    from mt_tl.synthetic import StormParameters, synthetic_storm

    spec = importlib.util.spec_from_file_location(
        "run_emtf_study", REPOSITORY / "scripts" / "run_emtf_study.py")
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)

    model = ILLUSTRATIVE_MODELS["four_layer"]
    periods = FLOOR_PERIODS
    z = surface_impedance(model, periods)
    tensor = np.zeros((4, periods.size), dtype=complex)
    tensor[1], tensor[2] = z, -z
    site = MeasuredSite(name="layered", latitude=40.0, longitude=-100.0,
                        periods=periods, impedance=tensor,
                        variance=np.full((4, periods.size), (0.01 * np.abs(z)) ** 2),
                        rating=5, source="constructed")
    mask = np.ones(periods.size, dtype=bool)

    synthetic = study.electric_field_error(site, mask, model)["peak_relative_error"]

    record = synthetic_storm(StormParameters(duration_s=2880 * 60.0,
                                             sample_interval_s=60.0))["magnetic_nt"]
    shifted = synthetic_storm(StormParameters(duration_s=2880 * 60.0,
                                              sample_interval_s=60.0,
                                              seed=20260915))["magnetic_nt"]
    storm = study.storm_field_error(site, mask, model, record, shifted,
                                    60.0)["storm_peak_relative_error"]

    return [
        Check("Field conversion, broadband", "identical electric fields",
              float(synthetic), 1e-2),
        Check("Field conversion, 1 min sampling", "identical electric fields",
              float(storm), 1e-2),
    ]


NUMBER_WORDS = {
    10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen",
    15: "fifteen", 16: "sixteen", 17: "seventeen", 18: "eighteen",
    19: "nineteen", 20: "twenty", 21: "twenty one", 22: "twenty two",
    23: "twenty three", 24: "twenty four", 25: "twenty five",
}
"""Counts the prose spells out. A count outside the table raises, so a new
check cannot silently print as a digit in the middle of a sentence."""


def bezpy_commit() -> str:
    """Short hash of the bezpy commit installed, which the paper cites as the build.

    The version string alone does not identify the build, because the package
    index carries an older release than the repository.
    """
    import importlib.metadata
    import json

    record = importlib.metadata.distribution("bezpy").read_text("direct_url.json")
    if record is None or "vcs_info" not in json.loads(record):
        raise RuntimeError("bezpy is not installed from a repository commit. Install the "
                           "locked environment with `pixi install --locked`.")
    return json.loads(record)["vcs_info"]["commit_id"][:7]


def validation_macros(checks: list[Check]) -> str:
    """LaTeX commands for the numbers the prose quotes from this script."""
    if len(checks) not in NUMBER_WORDS:
        raise KeyError(f"no word for {len(checks)} checks; extend NUMBER_WORDS")
    by_name = {c.name: c for c in checks}
    floor_synthetic = by_name["Field conversion, broadband"].measured * 100.0
    floor_storm = by_name["Field conversion, 1 min sampling"].measured * 100.0
    loose = sum(1 for c in checks if c.tolerance > 1e-9)
    if loose not in NUMBER_WORDS and loose > 9:
        raise KeyError(f"no word for {loose} loose checks")
    small = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
             6: "six", 7: "seven", 8: "eight", 9: "nine"}
    import importlib.metadata

    lines = [
        f"\\newcommand{{\\nChecks}}{{{NUMBER_WORDS[len(checks)]}}}",
        f"\\newcommand{{\\bezpyVersion}}{{{importlib.metadata.version('bezpy')}}}",
        f"\\newcommand{{\\bezpyCommit}}{{{bezpy_commit()}}}",
        f"\\newcommand{{\\verifyPeriodCount}}{{{PERIODS.size}}}",
        f"\\newcommand{{\\verifyPeriodMin}}{{{PERIODS.min():g}}}",
        f"\\newcommand{{\\verifyPeriodMax}}{{{PERIODS.max():g}}}",
        f"\\newcommand{{\\floorPeriodCount}}{{{FLOOR_PERIODS.size}}}",
        f"\\newcommand{{\\nLooseChecks}}{{{small.get(loose, NUMBER_WORDS.get(loose))}}}",
        f"\\newcommand{{\\floorSynthetic}}{{{floor_synthetic:.2g}}}",
        f"\\newcommand{{\\floorStorm}}{{{floor_storm:.2g}}}",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path,
                        default=REPOSITORY / "manuscript" / "tables" / "verification.tex",
                        help="path of the generated LaTeX table")
    arguments = parser.parse_args()

    checks: list[Check] = []
    for group in (check_half_space, check_recursion_against_matrices,
                  check_layer_limits, check_asymptotes, check_field_profile,
                  check_time_domain, check_against_bezpy,
                  check_study_floor):
        checks.extend(group())

    width = max(len(c.name) for c in checks)
    print(f"{'check':<{width}}  {'tolerance':>10}  {'measured':>10}  result")
    for check in checks:
        status = "pass" if check.passed else "FAIL"
        print(f"{check.name:<{width}}  {check.tolerance:>10.0e}  "
              f"{check.measured:>10.2e}  {status}")

    arguments.table.parent.mkdir(parents=True, exist_ok=True)
    arguments.table.write_text(latex_table(checks))
    (arguments.table.parent / "validation_numbers.tex").write_text(
        validation_macros(checks))
    print(f"\n{len(checks)} checks, "
          f"{sum(1 for c in checks if c.passed)} passed; table written to "
          f"{arguments.table.relative_to(REPOSITORY)}")

    return 0 if all(c.passed for c in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
