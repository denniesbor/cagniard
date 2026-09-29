"""
Role: Figures that confront the layered model with archived transfer functions.
Description: Study figures built from the CSV results and verified local
exports. Rendering does not open an archive or refit a model. The first shows where the sites are and how far they
depart from a layered Earth. The second shows one site the layered model
describes well and one it cannot, with the fitted profile beside each. The third
shows what that failure costs in the geoelectric field. No panel here uses a
number the study script did not produce.
Author: Dennies Bor
"""

import csv
import json
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import LogFormatter

from mt_tl.emtf import (
    apparent_resistivity_of,
)
from mt_tl.impedance import apparent_resistivity, impedance_phase, surface_impedance
from mt_tl.figure_inputs import load_figure_inputs
from mt_tl.model import LayeredEarth
from mt_tl.logging_config import get_logger
from mt_tl.plotting import (
    PALETTE,
    RULE,
    SEQUENCE,
    TEXT_WIDTH_IN,
    setup_map,
    panel_title,
    sequential_cmap,
    save,
)

log = get_logger(__name__)

LAYERED_COLOUR = PALETTE["ink"]


def read_study(path: Path) -> list[dict]:
    """Rows written by scripts/run_emtf_study.py, with numbers parsed."""
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run scripts/run_emtf_study.py before building "
            "the archive figures."
        )
    rows = []
    with path.open() as handle:
        for row in csv.DictReader(handle):
            parsed = {}
            for key, value in row.items():
                if value in ("True", "False"):
                    parsed[key] = value == "True"
                else:
                    try:
                        parsed[key] = float(value)
                    except ValueError:
                        parsed[key] = value
            rows.append(parsed)
    return rows


def figure_emtf_sites(outdir: Path, study_path: Path) -> list[str]:
    """Where the sites are, and how far each departs from a layered Earth."""
    rows = read_study(study_path)
    latitude = np.array([r["latitude"] for r in rows])
    longitude = np.array([r["longitude"] for r in rows])
    asymmetry = np.array([r["asymmetry"] for r in rows])
    skew = np.array([r["swift_skew"] for r in rows])

    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 6.55), layout="none")
    outer = GridSpec(2, 1, figure=fig, height_ratios=[1.55, 1.0],
                     left=0.09, right=0.96, bottom=0.09, top=0.94, hspace=0.34)
    map_row = outer[0].subgridspec(1, 3, width_ratios=[1.0, 0.025, 0.085],
                                    wspace=0.05)
    distributions = outer[1].subgridspec(1, 2, wspace=0.29)
    projection = ccrs.LambertConformal(central_longitude=-98, central_latitude=39.5)
    ax = fig.add_subplot(map_row[0, 0], projection=projection)
    setup_map(ax, (-128.0, -65.0, 24.0, 51.0))
    order = np.argsort(asymmetry)
    scatter = ax.scatter(longitude[order], latitude[order], c=asymmetry[order],
                         s=8, cmap=sequential_cmap(), vmin=0.0, vmax=float(asymmetry.max()),
                         edgecolor=PALETTE["ink"], linewidth=0.25, zorder=3,
                         transform=ccrs.PlateCarree())
    ax.set_anchor("W")
    colour_ax = fig.add_subplot(map_row[0, 1])
    bar = fig.colorbar(scatter, cax=colour_ax)
    bar.set_label("asymmetry (1)", fontsize=8.5, linespacing=1.2)
    bar.ax.tick_params(labelsize=8.5)
    bar.outline.set_linewidth(0.4)
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")
    panel_title(ax, "a", f"{len(rows)} measured MT responses")

    ax = fig.add_subplot(distributions[0, 0])
    counts, _, _ = ax.hist(asymmetry, bins=np.linspace(0.0, 2.0, 33),
                           color=SEQUENCE[1], edgecolor="white", linewidth=0.4)
    top = counts.max() * 1.32
    ax.set_ylim(0.0, top)
    ax.axvline(0.0, color=LAYERED_COLOUR, linewidth=1.4)
    ax.annotate("layered limit", xy=(0.02, top * 0.50),
                xytext=(0.30, top * 0.72), fontsize=8.5, linespacing=1.25,
                arrowprops=dict(arrowstyle="->", linewidth=0.6,
                                color=LAYERED_COLOUR))
    median = float(np.median(asymmetry))
    ax.axvline(median, color=PALETTE["blue"], linewidth=1.0, linestyle=(0, (3, 2)))
    ax.text(0.97, 0.94, f"median {median:.2f}", fontsize=8.5,
            transform=ax.transAxes, ha="right", va="top", color=PALETTE["blue"])
    ax.set_xlabel("off diagonal asymmetry (1)")
    ax.set_ylabel("sites (count)")
    ax.set_xlim(0.0, 2.0)
    panel_title(ax, "b", "off diagonal asymmetry (1)")

    ax = fig.add_subplot(distributions[0, 1])
    skew_max = max(1.0, float(skew.max()))
    skew_bins = np.r_[np.linspace(0.0, 0.1, 9), np.geomspace(0.1, skew_max, 25)[1:]]
    counts, _, _ = ax.hist(skew, bins=skew_bins,
                           color=SEQUENCE[2], edgecolor="white", linewidth=0.4)
    top = counts.max() * 1.32
    ax.set_ylim(0.0, top)
    ax.axvline(0.0, color=LAYERED_COLOUR, linewidth=1.4)
    median = float(np.median(skew))
    ax.axvline(median, color=PALETTE["blue"], linewidth=1.0, linestyle=(0, (3, 2)))
    ax.text(0.97, 0.94, f"median {median:.2f}", fontsize=8.5,
            transform=ax.transAxes, ha="right", va="top", color=PALETTE["blue"])
    ax.set_xlabel(r"$|Z_{xx}+Z_{yy}|\,/\,|Z_{xy}-Z_{yx}|$ (1)")
    ax.set_ylabel("sites (count)")
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xticks([0.0, 0.1, 1.0, 10.0], ["0", "0.1", "1", "10"])
    ax.set_xlim(0.0, skew_max)
    panel_title(ax, "c", "Swift skew")

    return save(fig, outdir / "fig_emtf_sites.pdf")


def _site_path(name: str, root: Path) -> Path:
    matches = sorted(root.glob(f"*/*.{name}.*.xml"))
    if not matches:
        matches = sorted(root.glob(f"*{name}*/*.xml"))
    if not matches:
        raise FileNotFoundError(f"no archive file found for site {name}")
    return matches[0]


def figure_emtf_fit(outdir: Path, study_path: Path) -> list[str]:
    """One site a layered model describes, and one it cannot."""
    rows = read_study(study_path)
    inputs = load_figure_inputs(study_path.parent)
    entries = {row["site"]: row for row in rows}
    best, worst = [entries[str(inputs[f"fit{i}_site"])] for i in range(2)]

    fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH_IN, 5.85),
                             gridspec_kw={"width_ratios": [0.85, 1.0, 1.0],
                                          "wspace": 0.015, "hspace": 0.035})

    for row_index, (entry, letters) in enumerate(
            [(best, "abc"), (worst, "def")]):
        prefix = f"fit{row_index}_"
        periods = inputs[prefix + "period_s"]
        zxy = inputs[prefix + "zxy_ohm"]
        zyx = inputs[prefix + "zyx_ohm"]
        model = LayeredEarth(inputs[prefix + "rho_ohm_m"],
                             inputs[prefix + "thickness_m"])
        fitted = surface_impedance(model, periods)

        ax = axes[row_index, 0]
        depth = np.concatenate([[0.0], np.cumsum(model.thicknesses), [500.0e3]])
        rho = np.repeat(model.resistivities, 2)
        depth_steps = np.repeat(depth, 2)[1:-1]
        ax.plot(rho, depth_steps / 1.0e3, color=PALETTE["blue"], linewidth=1.3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.invert_yaxis()
        ax.set_xlim(0.5, 2.0e4)
        ax.set_ylim(500.0, 0.3)
        ax.set_xlabel(r"$\rho$ ($\Omega$m)")
        ax.set_ylabel("depth (km)")
        panel_title(ax, letters[0], "fitted profile")

        ax = axes[row_index, 1]
        ax.loglog(periods, apparent_resistivity_of(zxy, periods),
                  marker="o", linestyle="none", color=SEQUENCE[0],
                  markersize=2.8, label=r"$Z_{xy}$")
        ax.loglog(periods, apparent_resistivity_of(zyx, periods),
                  marker="s", linestyle="none", color=SEQUENCE[1],
                  markersize=2.8, label=r"$-Z_{yx}$")
        ax.loglog(periods, apparent_resistivity(fitted, periods),
                  color=LAYERED_COLOUR, linewidth=1.3, label="layered fit")
        ax.set_xlabel(r"period $T$ (s)")
        ax.set_ylabel(r"$\rho_a$ ($\Omega$m)")
        if ax.get_ylim()[1] / ax.get_ylim()[0] < 10.0:
            # A range within one decade reads more compactly as 6, 10, 20.
            ax.yaxis.set_major_formatter(LogFormatter())
            ax.yaxis.set_minor_formatter(LogFormatter())
        if row_index == 0:
            fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3, fontsize=8.5)
        panel_title(ax, letters[1], "Apparent resistivity")

        ax = axes[row_index, 2]
        ax.semilogx(periods, impedance_phase(zxy), marker="o",
                    linestyle="none", color=SEQUENCE[0], markersize=2.8)
        ax.semilogx(periods, impedance_phase(-zyx), marker="s",
                    linestyle="none", color=SEQUENCE[1], markersize=2.8)
        ax.semilogx(periods, impedance_phase(fitted), color=LAYERED_COLOUR,
                    linewidth=1.3)
        ax.axhline(45.0, color=RULE, linewidth=0.6, linestyle=(0, (3, 2)))
        ax.set_xlabel(r"period $T$ (s)")
        ax.set_ylabel("phase of $Z_{xy}$, $-Z_{yx}$ (degrees)")
        phase_values = np.concatenate([impedance_phase(zxy), impedance_phase(-zyx),
                                       impedance_phase(fitted)])
        ax.set_ylim(min(0.0, float(phase_values.min()) - 5.0),
                    max(90.0, float(phase_values.max()) + 5.0))
        panel_title(ax, letters[2], "phase")
        ax.text(.96, .055, entry["site"], transform=ax.transAxes,
                ha="right", va="bottom", fontsize=14, fontweight="bold",
                color=PALETTE["ink"])

    return save(fig, outdir / "fig_emtf_fit.pdf")


def figure_emtf_consequence(outdir: Path, study_path: Path) -> list[str]:
    """What replacing the measured tensor with a fitted profile costs."""
    rows = read_study(study_path)
    asymmetry = np.array([r["asymmetry"] for r in rows])
    peak_error = np.array([r["peak_relative_error"] for r in rows]) * 100.0
    magnitude_error = np.array([r["waveform_relative_error"] for r in rows]) * 100.0
    vector_error = np.array([r["vector_relative_error"] for r in rows]) * 100.0
    relative_xy = np.array([r["relative_zxy"] for r in rows])
    relative_yx = np.array([r["relative_zyx"] for r in rows])

    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 3.75),
                             gridspec_kw={"wspace": 0.08})

    ax = axes[0]
    ax.scatter(asymmetry, peak_error, s=11, color=SEQUENCE[1], alpha=0.75,
               edgecolor="none")
    edges = np.percentile(asymmetry, np.linspace(0, 100, 7))
    centres, medians = [], []
    for low, high in zip(edges[:-1], edges[1:]):
        inside = (asymmetry >= low) & (asymmetry <= high)
        if inside.sum() >= 3:
            centres.append(np.median(asymmetry[inside]))
            medians.append(np.median(peak_error[inside]))
    ax.plot(centres, medians, color=PALETTE["ink"], linewidth=1.4, marker="o",
            markersize=3.4, label="binned median")
    ax.set_xlabel("off diagonal asymmetry (1)")
    ax.set_ylabel("peak electric field error (%)")
    ax.set_xlim(0.0, float(asymmetry.max()) * 1.05)
    ax.set_yscale("symlog", linthresh=10.0)
    ax.set_ylim(0.0, float(peak_error.max()) * 1.15)
    ax.legend(loc="lower right")
    panel_title(ax, "a", "Asymmetry and field error")

    ax = axes[1]
    # The peak and magnitude errors ignore direction, the vector error does not,
    # so all three are drawn to show how much the choice of metric matters.
    metrics = [(peak_error, "peak", SEQUENCE[1], "-"),
               (magnitude_error, "magnitude", SEQUENCE[0], "--"),
               (vector_error, "vector", SEQUENCE[2], "-.")]
    largest = 0.0
    for values, label, colour, style in metrics:
        ordered = np.sort(values)
        fraction = np.arange(1, ordered.size + 1) / ordered.size * 100.0
        ax.step(ordered, fraction, where="post", color=colour, linewidth=1.5,
                linestyle=style, label=label)
        largest = max(largest, float(ordered[-1]))
    ax.set_xscale("symlog", linthresh=10.0)
    ax.set_xlim(0.0, largest * 1.15)
    ax.set_ylim(0.0, 102.0)
    ax.set_xlabel("electric field error (%)")
    ax.set_ylabel("cumulative share of sites (%)")
    ax.legend(loc="lower right", fontsize=8)
    panel_title(ax, "b", "Three metrics")

    ax = axes[2]
    limit = float(max(relative_xy.max(), relative_yx.max())) * 1.08
    ax.scatter(relative_xy, relative_yx, s=11, color=SEQUENCE[2], alpha=0.75,
               edgecolor="none")
    ax.plot([0, limit], [0, limit], color=PALETTE["ink"], linewidth=0.8,
            linestyle=(0, (3, 2)))
    ax.text(limit * 0.97, limit * 0.90, "equal misfit", fontsize=8.5,
            ha="right", va="top", rotation=45, color=PALETTE["ink"])
    ax.set_xlabel(r"relative misfit to $Z_{xy}$ (1)")
    ax.set_ylabel(r"relative misfit to $Z_{yx}$ (1)")
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_xlim(0.0, limit)
    ax.set_ylim(0.0, limit)
    panel_title(ax, "c", "Misfit to both components")

    return save(fig, outdir / "fig_emtf_consequence.pdf")


def figure_source(outdir: Path, source_csv: Path, study_csv: Path,
                  year: int = 2024, days: tuple[str, ...] = ("20240510", "20240511")
                  ) -> list[str]:
    """The source stage: how well the field between observatories is known."""
    from mt_tl.source import great_circle_km

    source_rows = read_study(source_csv)
    study_rows = read_study(study_csv)
    if year != 2024 or days != ("20240510", "20240511"):
        raise ValueError("exported figure inputs cover only 10 and 11 May 2024")
    inputs = load_figure_inputs(study_csv.parent)
    observatories = read_study(study_csv.parent / "observatories.csv")
    location = np.array([[row["latitude"], row["longitude"]] for row in observatories])

    fig = plt.figure(figsize=(8., 8.), layout="constrained")
    fig.set_layout_engine("none")
    rows = GridSpec(2, 1, figure=fig, height_ratios=[2.35, 1.0],
                    left=0.083, right=0.985, bottom=0.12, top=0.95, hspace=0.19)
    bottom = rows[1].subgridspec(1, 3, width_ratios=[1.0, 1.0, .94], wspace=0.52)
    projection = ccrs.LambertConformal(central_longitude=-98, central_latitude=39.5)
    ax = fig.add_subplot(rows[0], projection=projection)
    site_latitude = np.array([r["latitude"] for r in study_rows])
    site_longitude = np.array([r["longitude"] for r in study_rows])
    setup_map(ax, (-125.0, -66.0, 24.0, 50.0))
    allocation = rows[0].get_position(fig)
    aspect = allocation.width * fig.get_figwidth() / (allocation.height * fig.get_figheight())
    in_region = ((site_longitude >= -125.0) & (site_longitude <= -66.0)
                 & (site_latitude >= 24.0) & (site_latitude <= 50.0))
    if not in_region.any():
        raise ValueError("No MT sites in the contiguous US map region")
    projected = projection.transform_points(ccrs.PlateCarree(),
                                             site_longitude[in_region], site_latitude[in_region])
    west, east = projected[:, 0].min(), projected[:, 0].max()
    south, north = projected[:, 1].min(), projected[:, 1].max()
    padding = .03 * max(east - west, north - south)
    west, east = west - padding, east + padding
    south, north = south - padding, north + padding
    centre_x, centre_y = (west + east) / 2., (south + north) / 2.
    half_width = max((east - west) / 2., (north - south) * aspect / 2.)
    half_height = half_width / aspect
    ax.set_xlim(centre_x - half_width, centre_x + half_width)
    ax.set_ylim(centre_y - half_height, centre_y + half_height)
    from cartopy.mpl.gridliner import Gridliner
    from matplotlib.ticker import MaxNLocator
    for artist in ax.get_children():
        if isinstance(artist, Gridliner):
            artist.xlocator = MaxNLocator(nbins=6)
            artist.ylocator = MaxNLocator(nbins=4)
            artist.xlabel_style = {"size": 10}
            artist.ylabel_style = {"size": 10}
    ax.scatter(site_longitude, site_latitude, s=3.5, color=SEQUENCE[0], alpha=0.95,
               edgecolor="none", label="MT sites", zorder=2,
               transform=ccrs.PlateCarree())
    ax.scatter(location[:, 1], location[:, 0], s=42,
               color=SEQUENCE[1], marker="^", edgecolor=PALETTE["ink"],
               linewidth=0.4, label="Observatories", zorder=3,
               transform=ccrs.PlateCarree())
    ax.set_anchor("C")
    ax.legend(loc="lower left", bbox_to_anchor=(0.025, 0.025),
              fontsize=11, handlelength=1.4, borderaxespad=0.0)
    ax.set_title("(a) Observatories and MT sites", loc="left", fontsize=14, pad=8)

    ax = fig.add_subplot(bottom[0, 0])
    code = str(inputs["source_code"])
    truth = inputs["source_observed_nt"]
    predicted = inputs["source_predicted_nt"]
    hours = inputs["source_elapsed_s"] / 3600.0
    ax.plot(hours, truth[:, 0], color=PALETTE["ink"], linewidth=0.8,
            label="Recorded")
    ax.plot(hours, predicted[:, 0], color=SEQUENCE[1], linewidth=0.8,
            label="Interpolated")
    ax.set_xlabel("Time from 10 May 2024 (h)")
    ax.set_xticks([0, 24, 48])
    ax.set_ylabel(r"$B_x$ (nT)")
    ax.set_xlim(0, 48)
    extrema = np.concatenate([truth[:, 0], predicted[:, 0]])
    margin = float(np.ptp(extrema)) * 0.10
    ax.set_ylim(float(extrema.min()) - margin, float(extrema.max()) + margin)
    ax.legend(loc="lower left", bbox_to_anchor=(0.025, 0.025),
              fontsize=10, handlelength=1.3, borderaxespad=0.0)
    ax.set_title(f"(b) {code} withheld", loc="left", fontsize=12, pad=7)

    ax = fig.add_subplot(bottom[0, 1])
    distance = np.array([r["nearest_neighbour_km"] for r in source_rows])
    relative = np.array([r["relative_rms"] for r in source_rows]) * 100.0
    ax.scatter(distance, relative, s=22, color=SEQUENCE[1], edgecolor="none")
    labelled = {int(np.argmin(distance)), int(np.argmax(distance)),
                int(np.argmin(relative)), int(np.argmax(relative))}
    labelled.add(next(i for i, row in enumerate(source_rows) if row["code"] == code))
    for index in sorted(labelled):
        row, x, y = source_rows[index], distance[index], relative[index]
        ax.annotate(row["code"], (x, y), fontsize=10, color=PALETTE["ink"],
                    xytext=(3, 3), textcoords="offset points")
    site_distance = np.array([
        great_circle_km(a, b, location[:, 0], location[:, 1]).min()
        for a, b in zip(site_latitude, site_longitude)])
    storm_mask = np.array([np.isfinite(r["storm_peak_relative_error"])
                           and np.isfinite(r["storm_waveform_relative_error"]) for r in study_rows])
    site_distance = site_distance[storm_mask]
    ax.axvline(float(np.median(site_distance)), color=SEQUENCE[0], linewidth=1.0,
               linestyle=(0, (3, 2)))
    ax.text(0.97, 0.94, f"MT median: {np.median(site_distance):.0f} km",
            transform=ax.transAxes, fontsize=10, ha="right", va="top",
            color=SEQUENCE[0])
    ax.set_xlabel("Nearest observatory (km)")
    ax.set_ylabel("Magnetic vector error (%)")
    ax.set_xlim(0.0, float(distance.max()) * 1.08)
    ax.set_title("(c) Observatory spacing", loc="left", fontsize=12, pad=7)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3))

    ax = fig.add_subplot(bottom[0, 2])
    budget = json.loads((study_csv.parent / "budget_study.json").read_text())
    terms = [("magnetic", "magnetic"), ("ground", "ground"), ("chain", "combined")]
    for index, (key, label) in enumerate(terms):
        for quartiles, marker, colour, offset in (
                (budget["vector_quartiles"][key], "o", SEQUENCE[1], -0.13),
                (budget["peak_quartiles"][key], "s", SEQUENCE[0], 0.13)):
            low, median, high = (100.0 * q for q in quartiles)
            ax.errorbar(median, index + offset, xerr=[[median - low], [high - median]],
                        fmt=marker, color=colour, capsize=3.0, linewidth=1.3, markersize=4.0,
                        label=None if index else ("vector" if marker == "o" else "peak"))
    ax.set_yticks(range(len(terms)), [label for _, label in terms])
    ax.invert_yaxis()
    ax.set_xlim(left=0.0)
    ax.set_xlabel("Electric field error (%)")
    ax.legend(loc="center right", fontsize=9, handlelength=1.0, borderaxespad=0.3)
    ax.set_title("(d) Matched comparison", loc="left", fontsize=12, pad=7)
    for axis in fig.axes[1:]:
        axis.tick_params(labelsize=10, pad=2)
        axis.xaxis.label.set_size(11)
        axis.yaxis.label.set_size(11)
    fig.canvas.draw()
    np.testing.assert_allclose(fig.axes[0].get_position().width, rows[0].get_position(fig).width,
                               rtol=1e-10)

    return save(fig, outdir / "fig_source.pdf")
