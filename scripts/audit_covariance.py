#!/usr/bin/env python3
"""
Role: Entry point that audits how the reported impedance covariance is used.
Description: Reads every EMTF XML file in the site list and checks three things
the fits depend on. First, that the stored Z.VAR equals the product of the
matching diagonals of Z.RESIDCOV and Z.INVSIGCOV. Second, how large the
covariance between Zxy and Zyx can be, which the fits omit when they assign the
projection (Zxy - Zyx)/2 one quarter of the sum of the two variances. Where both
stored matrices are valid covariances, the bound is the smaller of
2 |RESIDCOV[x,y]| |INVSIGCOV[y,x]|, which holds whatever the conjugation
convention of the product, and the Cauchy-Schwarz limit 2 sqrt(VAR[xy] VAR[yx]).
Where a stored matrix violates the Cauchy-Schwarz inequality, its off diagonal
element justifies no bound, so the limit from the reported variances is used
alone. Those periods are listed. Selection never reads these matrices, so they
remain in both inversions. Third, how
often the minimum uncertainties of each inversion, rather than the reported
variance, set the weight of a period. The
result is written to data/covariance_audit.json. Nothing here modifies the
archive or any fit.
Author: Dennies Bor
"""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from mt_tl.emtf import inventory_root, load_site, usable_band  # noqa: E402
from mt_tl.inversion import LOG_RHO_ERROR_FLOOR, PHASE_ERROR_FLOOR_DEG  # noqa: E402

KRIGING_RELATIVE_FLOOR = 0.05
"""Relative floor written as a literal in scripts/conductivity_kriging/models.py.
It is repeated rather than refactored there because the kriging provenance
hashes that file, and the configuration record states the same value."""

COMPONENTS = {"Ex": 0, "Ey": 1, "Hx": 0, "Hy": 1}


def _complex_matrix(element: ET.Element, rows: tuple[str, str],
                    cols: tuple[str, str]) -> np.ndarray:
    out = np.full((2, 2), np.nan, dtype=complex)
    for value in element:
        real, imag = (float(v) for v in value.text.split())
        # Eight archive files spell the channels in upper case.
        i = rows.index(value.get("output").capitalize())
        j = cols.index(value.get("input").capitalize())
        out[i, j] = real + 1j * imag
    return out


def _variance_matrix(element: ET.Element) -> np.ndarray:
    out = np.full((2, 2), np.nan)
    for value in element:
        i = ("Ex", "Ey").index(value.get("output").capitalize())
        j = ("Hx", "Hy").index(value.get("input").capitalize())
        out[i, j] = float(value.text)
    return out


def audit_site(path: Path) -> dict:
    site = load_site(path)
    if site is None:
        raise ValueError(f"unreadable archive file {path}")
    mask = usable_band(site)
    retained = site.periods[mask]
    root = ET.parse(path).getroot()

    variance_mismatch, cross_bound, n_matched, invalid = [], [], 0, []
    for period in root.iter("Period"):
        value = float(period.get("value"))
        if not np.any(np.isclose(retained, value, rtol=1e-6)):
            continue
        residual = period.find("Z.RESIDCOV")
        inverse_signal = period.find("Z.INVSIGCOV")
        variance = period.find("Z.VAR")
        if residual is None or inverse_signal is None or variance is None:
            raise ValueError(f"{path.name}: period {value} lacks a covariance block")
        s = _complex_matrix(residual, ("Ex", "Ey"), ("Ex", "Ey"))
        t = _complex_matrix(inverse_signal, ("Hx", "Hy"), ("Hx", "Hy"))
        v = _variance_matrix(variance)
        product = np.real(np.outer(np.diag(s), np.diag(t)))
        variance_mismatch.append(float(np.max(np.abs(product - v) / v)))
        # Zxy has output Ex and input Hy, Zyx has output Ey and input Hx. For any
        # valid joint covariance with the reported variances, Cauchy-Schwarz limits
        # the omitted term to 2 sqrt(VAR[xy] VAR[yx]), never more than the variance
        # sum. A stored matrix that breaks the inequality cannot be a covariance, so
        # its off diagonal element is not used to tighten that limit.
        variance_bound = 2.0 * np.sqrt(v[0, 1] * v[1, 0])
        broken = (abs(s[0, 1]) ** 2 > (1 + 1e-9) * s[0, 0].real * s[1, 1].real
                  or abs(t[1, 0]) ** 2 > (1 + 1e-9) * t[0, 0].real * t[1, 1].real)
        if broken:
            bound = variance_bound
            invalid.append(value)
        else:
            bound = min(2.0 * abs(s[0, 1]) * abs(t[1, 0]), variance_bound)
        cross_bound.append(float(bound / (v[0, 1] + v[1, 0])))
        n_matched += 1
    if n_matched != int(mask.sum()):
        raise ValueError(f"{path.name}: matched {n_matched} of {int(mask.sum())} retained periods")

    impedance = site.impedance[:, mask]
    var = site.variance[:, mask]
    scalar = 0.5 * (impedance[1] - impedance[2])
    # Standard error of each part of s: the archived variance is complex.
    scalar_sd = np.sqrt(0.125 * (var[1] + var[2]))
    relative = scalar_sd / np.abs(scalar)
    return dict(
        site=site.name, retained=int(mask.sum()), invalid_covariance_periods=invalid,
        variance_mismatch=max(variance_mismatch),
        cross_bound=cross_bound,
        kriging_floor=float(np.mean(KRIGING_RELATIVE_FLOOR * np.abs(scalar) > scalar_sd)),
        ground_rho_floor=float(np.mean(2.0 * relative / np.log(10.0) < LOG_RHO_ERROR_FLOOR)),
        ground_phase_floor=float(np.mean(np.degrees(relative) < PHASE_ERROR_FLOOR_DEG)),
    )


def main() -> int:
    provenance = json.loads((REPOSITORY / "data" / "emtf_provenance.json").read_text())
    sources = provenance["sources"]
    results = [audit_site(inventory_root() / entry["path"]) for entry in sources]
    bound = np.concatenate([r["cross_bound"] for r in results])
    per_site_max = np.array([max(r["cross_bound"]) for r in results])
    summary = dict(
        sites=len(results),
        retained_periods=int(sum(r["retained"] for r in results)),
        variance_equals_residual_times_inverse_signal_max_relative_difference=float(
            max(r["variance_mismatch"] for r in results)),
        cross_covariance_bound_fraction_of_projection_variance=dict(
            median=float(np.median(bound)), p90=float(np.percentile(bound, 90)),
            p99=float(np.percentile(bound, 99)), max=float(bound.max()),
            periods_above_0p1=int((bound > 0.1).sum()),
            sites_with_any_period_above_0p1=int((per_site_max > 0.1).sum())),
        invalid_covariance_periods=int(sum(len(r["invalid_covariance_periods"])
                                           for r in results)),
        invalid_covariance_sites=sorted(r["site"] for r in results
                                        if r["invalid_covariance_periods"]),
        invalid_covariance_records={r["site"]: r["invalid_covariance_periods"]
                                    for r in results if r["invalid_covariance_periods"]},
        kriging_inversion_periods_where_5_percent_floor_sets_error=float(
            np.average([r["kriging_floor"] for r in results],
                       weights=[r["retained"] for r in results])),
        ground_inversion_periods_where_rho_floor_sets_error=float(
            np.average([r["ground_rho_floor"] for r in results],
                       weights=[r["retained"] for r in results])),
        ground_inversion_periods_where_phase_floor_sets_error=float(
            np.average([r["ground_phase_floor"] for r in results],
                       weights=[r["retained"] for r in results])),
        definition=("cross bound = min(2|RESIDCOV[Ex,Ey]||INVSIGCOV[Hy,Hx]|, "
                    "2 sqrt(VAR[xy] VAR[yx])) / (VAR[xy] + VAR[yx]) where both stored "
                    "matrices are valid covariances, and 2 sqrt(VAR[xy] VAR[yx]) / "
                    "(VAR[xy] + VAR[yx]) where either violates Cauchy-Schwarz, an upper "
                    "bound on |2 Re Cov(Zxy, Zyx)| relative to the variance sum"),
    )
    out = REPOSITORY / "data" / "covariance_audit.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
