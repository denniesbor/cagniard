"""
Role: Manuscript figures.
Description: Builds every figure of the magnetotelluric transmission line note.
The schematics are drawn as vector graphics with the same typeface and palette as
the computed panels, so the geometry, the analogy, and the responses read as one
document. Nothing here invents a number: each computed panel calls the impedance,
field, and time series modules directly.
Author: Dennies Bor
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

from mt_tl.constants import MU0, MV_PER_KM_PER_V_PER_M, NT_PER_TESLA
from mt_tl.fields import current_density_profile, field_profile
from mt_tl.impedance import (
    apparent_resistivity,
    c_response,
    impedance_phase,
    skin_depth,
    surface_impedance,
    surface_impedance_matrix,
)
from mt_tl.logging_config import get_logger
from mt_tl.model import ILLUSTRATIVE_MODELS, LayeredEarth, half_space, two_layer
from mt_tl.plotting import (
    PALETTE,
    RULE,
    SEQUENCE,
    TEXT_WIDTH_IN,
    layer_band,
    panel_label,
    panel_title,
    save,
)
from mt_tl.synthetic import StormParameters, synthetic_storm
from mt_tl.timeseries import amplitude_spectrum, geoelectric_field

log = get_logger(__name__)

FIGURE_MODELS = ["half_space_100", "conductive_over_resistive",
                 "resistive_over_conductive", "four_layer"]
MODEL_LABELS = {
    "half_space_100": r"uniform, $100\,\Omega$m",
    "conductive_over_resistive": r"$10$ over $1000\,\Omega$m",
    "resistive_over_conductive": r"$1000$ over $10\,\Omega$m",
    "four_layer": "four layer",
}


def _resistivity_staircase(model: LayeredEarth, max_depth_km: float
                           ) -> tuple[np.ndarray, np.ndarray]:
    """Depth and resistivity arrays that draw a model as a step profile."""
    tops = model.interface_depths / 1.0e3
    depth, rho = [], []
    for n in range(model.n_layers):
        top = tops[n]
        bottom = tops[n + 1] if n < model.n_layers - 1 else max_depth_km
        depth.extend([top, bottom])
        rho.extend([model.resistivities[n], model.resistivities[n]])
    return np.array(depth), np.array(rho)


def figure_geometry(outdir: Path) -> list[str]:
    """Wrap the geometry schematic, a raster image, as the first figure.

    It is the one figure not drawn from code. The image lives at
    manuscript/assets/geometry.png. Every computed figure is vector graphics.
    """
    asset = Path(__file__).resolve().parents[2] / "manuscript/assets/geometry.png"
    if not asset.is_file():
        raise FileNotFoundError(f"geometry image missing: {asset}")
    pixels = plt.imread(asset)
    height = TEXT_WIDTH_IN * pixels.shape[0] / pixels.shape[1]
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, height), layout="none")
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.imshow(pixels, interpolation="none")
    ax.set_axis_off()
    return save(fig, outdir / "fig_geometry.pdf")


def figure_skin_depth(outdir: Path) -> list[str]:
    """Skin depth against period, and the universal decay profile."""
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 3.55),
                             gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.08})

    period = np.logspace(-1, 5, 400)
    ax = axes[0]
    for colour, rho in zip(SEQUENCE, [1.0, 10.0, 100.0, 1000.0, 10000.0]):
        ax.loglog(period, skin_depth(rho, period) / 1.0e3, color=colour,
                  label=rf"$\rho={rho:g}\,\Omega$m")
    ax.set_xlabel(r"period $T$ (s)")
    ax.set_ylabel(r"skin depth $\delta$ (km)")
    ax.set_xlim(period[0], period[-1])
    ax.set_ylim(1e-1, 1e4)
    ax.axvspan(10.0, 10000.0, color=PALETTE["orange"], alpha=0.16, zorder=0, linewidth=0)
    ax.text(300.0, 0.16, "illustrative period band", fontsize=8.5,
            ha="center", color=PALETTE["ink"])
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower left", ncol=3)
    ax.set_title("Skin depth")
    panel_label(ax, "a")

    ax = axes[1]
    zeta = np.linspace(0.0, 4.0, 400)
    envelope = np.exp(-zeta)
    ax.plot(zeta, envelope, color=PALETTE["ink"], linewidth=1.4, label="amplitude")
    ax.plot(zeta, envelope * np.cos(zeta), color=PALETTE["blue"], linewidth=1.1,
            label="in phase part")
    ax.plot(zeta, -envelope, color=PALETTE["ink"], linewidth=0.7, alpha=0.5)
    ax.axhline(0.0, color=RULE, linewidth=0.5)
    for marker in [1.0, 3.0]:
        text = f"{100.0 * np.exp(-marker):.0f}%"
        ax.plot([marker, marker], [0.0, np.exp(-marker)], color=PALETTE["vermillion"],
                linewidth=0.8, linestyle=(0, (3, 2)))
        ax.plot(marker, np.exp(-marker), marker="o", markersize=3.2,
                color=PALETTE["vermillion"], zorder=5)
        ax.text(marker + 0.09, np.exp(-marker) + 0.035, text, fontsize=8.5,
                color=PALETTE["vermillion"])
    ax.set_xlabel(r"normalised depth $z/\delta$ (1)")
    ax.set_ylabel("normalised field (1)")
    ax.set_xlim(0.0, 4.0)
    ax.set_ylim(-0.45, 1.05)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower right", ncol=1)
    ax.set_title("Amplitude and in phase component")
    panel_label(ax, "b")

    return save(fig, outdir / "fig_skin_depth.pdf")


def figure_responses(outdir: Path) -> list[str]:
    """Resistivity profiles and the apparent resistivity and phase they produce."""
    period = np.logspace(0, 4.5, 400)
    max_depth_km = 400.0

    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 3.75),
                             gridspec_kw={"width_ratios": [0.78, 1.0, 1.0],
                                          "wspace": 0.08})

    ax = axes[0]
    for colour, key in zip(SEQUENCE, FIGURE_MODELS):
        model = ILLUSTRATIVE_MODELS[key]
        depth, rho = _resistivity_staircase(model, max_depth_km)
        ax.plot(rho, depth, color=colour, linewidth=1.3, label=MODEL_LABELS[key])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_yaxis()
    ax.set_xlabel(r"resistivity $\rho$ ($\Omega$m)")
    ax.set_ylabel("depth (km)")
    ax.set_xlim(5.0, 4000.0)
    ax.set_ylim(max_depth_km, 0.5)
    panel_title(ax, "a", "models")

    ax = axes[1]
    for colour, key in zip(SEQUENCE, FIGURE_MODELS):
        z = surface_impedance(ILLUSTRATIVE_MODELS[key], period)
        ax.loglog(period, apparent_resistivity(z, period), color=colour,
                  label=MODEL_LABELS[key])
    ax.set_xlabel(r"period $T$ (s)")
    ax.set_ylabel(r"apparent resistivity $\rho_a$ ($\Omega$m)")
    ax.set_xlim(period[0], period[-1])
    ax.set_ylim(5.0, 2000.0)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2)
    panel_title(ax, "b", "Apparent resistivity")

    ax = axes[2]
    for colour, key in zip(SEQUENCE, FIGURE_MODELS):
        z = surface_impedance(ILLUSTRATIVE_MODELS[key], period)
        ax.semilogx(period, impedance_phase(z), color=colour)
    ax.axhline(45.0, color=PALETTE["ink"], linewidth=0.7, linestyle=(0, (3, 2)))
    ax.text(period[-1], 46.0, r"$45^\circ$ uniform ground", fontsize=8.5,
            ha="right", va="bottom")
    ax.set_xlabel(r"period $T$ (s)")
    ax.set_ylabel(r"phase of $Z$ (degrees)")
    ax.set_xlim(period[0], period[-1])
    ax.set_ylim(10.0, 80.0)
    ax.set_yticks([15, 30, 45, 60, 75])
    panel_title(ax, "c", "impedance phase")

    return save(fig, outdir / "fig_responses.pdf")


def figure_field_profile(outdir: Path, model_key: str = "four_layer") -> list[str]:
    """Field amplitude, phase, and induced current density against depth."""
    model = ILLUSTRATIVE_MODELS[model_key]
    periods = [10.0, 100.0, 1000.0, 10000.0]
    max_depth_km = 260.0
    depth = np.linspace(0.0, max_depth_km * 1.0e3, 1400)

    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 3.90),
                             gridspec_kw={"wspace": 0.08})

    rho_min = float(model.resistivities.min())
    rho_max = float(model.resistivities.max())
    for ax in axes:
        tops = model.interface_depths / 1.0e3
        for n in range(model.n_layers):
            top = tops[n]
            bottom = tops[n + 1] if n < model.n_layers - 1 else max_depth_km
            layer_band(ax, -1.0e6, 1.0e6, -top, -bottom, model.resistivities[n],
                       vmin=rho_min, vmax=rho_max, alpha=0.30)
            ax.axhline(-top, color=PALETTE["ink"], linewidth=0.45, zorder=2)

    phase_min = 0.0
    for ax, key, label in zip(
            axes, ["amplitude", "phase", "current"],
            ["electric field amplitude", "electric field phase", "induced current density"]):
        for colour, period in zip(SEQUENCE, periods):
            profile = field_profile(model, period, depth)
            e = profile["electric"]
            if key == "amplitude":
                value = np.abs(e) / np.abs(e[0])
            elif key == "phase":
                value = np.unwrap(np.angle(e) - np.angle(e[0]))
                value = np.degrees(value)
                phase_min = min(phase_min, float(value.min()))
            else:
                j = current_density_profile(model, period, depth)
                value = np.abs(j) / np.abs(j[0])
            ax.plot(value, -depth / 1.0e3, color=colour, linewidth=1.3,
                    label=rf"$T={period:g}$ s", zorder=4)
        ax.set_ylim(-max_depth_km, 0.0)
        ax.set_yticks(np.arange(-250.0, 1.0, 50.0))
        ax.set_yticklabels([f"{int(abs(v))}" for v in np.arange(-250.0, 1.0, 50.0)])
        ax.set_ylabel("depth (km)")

    axes[0].set_xlim(0.0, 1.05)
    axes[0].set_xlabel(r"$|E_x(z)|\,/\,|E_x(0)|$ (1)")
    axes[0].set_ylabel("depth (km)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    panel_title(axes[0], "a", "amplitude")

    axes[1].set_xlim(phase_min * 1.03, 20.0)
    axes[1].set_xlabel(r"$\arg E_x(z)-\arg E_x(0)$ (degrees)")
    panel_title(axes[1], "b", "phase")

    axes[2].set_xlim(0.0, 1.30)
    axes[2].set_xticks([0.0, 0.5, 1.0])
    axes[2].set_xlabel(r"$|J_x(z)|\,/\,|J_x(0)|$ (1)")
    panel_title(axes[2], "c", "induced current density")

    return save(fig, outdir / "fig_field_profile.pdf")


def figure_c_response(outdir: Path) -> list[str]:
    """The C response read as the depth a period is sampling."""
    period = np.logspace(0, 4.5, 400)
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 3.70),
                             gridspec_kw={"wspace": 0.08})

    ax = axes[0]
    for colour, key in zip(SEQUENCE, FIGURE_MODELS):
        c = c_response(surface_impedance(ILLUSTRATIVE_MODELS[key], period), period)
        ax.loglog(period, c.real / 1.0e3, color=colour, label=MODEL_LABELS[key])
    ax.loglog(period, skin_depth(100.0, period) / 2.0e3, color=PALETTE["ink"],
              linewidth=0.8, linestyle=(0, (3, 2)),
              label=r"$\delta/2$, uniform $100\,\Omega$m")
    ax.set_xlabel(r"period $T$ (s)")
    ax.set_ylabel(r"$\mathrm{Re}\,C$ (km)")
    ax.set_xlim(period[0], period[-1])
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3)
    panel_title(ax, "a", "Real part of the C response")

    ax = axes[1]
    model = ILLUSTRATIVE_MODELS["four_layer"]
    c = c_response(surface_impedance(model, period), period)
    depth_km = c.real / 1.0e3
    ax.semilogx(period, depth_km, color=SEQUENCE[3], linewidth=1.6,
                label=r"$\mathrm{Re}\,C$, four layer model", zorder=4)
    for depth_m, name in zip(model.interface_depths[1:],
                             ["sediment base", "crustal boundary", "mantle conductor"]):
        target = depth_m / 1.0e3
        ax.axhline(target, color=PALETTE["ink"], linewidth=0.6, linestyle=(0, (2, 2)))
        ax.text(1.15, target + 2.5, name, fontsize=8.5, ha="left", va="bottom",
                color=PALETTE["ink"])
        crossing = np.interp(target, depth_km, period)
        if period[0] < crossing < period[-1]:
            ax.plot([crossing, crossing], [0.0, target], color=PALETTE["vermillion"],
                    linewidth=0.7, linestyle=(0, (2, 2)), zorder=3)
            ax.plot(crossing, target, marker="o", markersize=3.4,
                    color=PALETTE["vermillion"], zorder=5)
            ax.text(crossing, target * 0.45, f"{crossing:.0f} s", fontsize=8.5,
                    ha="center", va="center", rotation=90,
                    color=PALETTE["vermillion"], zorder=6,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    ax.set_xlabel(r"period $T$ (s)")
    ax.set_ylabel("length or depth (km)")
    ax.set_xlim(period[0], period[-1])
    ax.set_ylim(0.0, 150.0)
    ax.set_xlim(period[0], float(np.interp(150.0, depth_km, period)))
    panel_title(ax, "b", "Comparison with interface depths")

    return save(fig, outdir / "fig_c_response.pdf")


def figure_time_domain(outdir: Path) -> list[str]:
    """A synthetic magnetic disturbance and the geoelectric field it induces."""
    storm = synthetic_storm()
    dt = storm["sample_interval_s"]
    b = storm["magnetic_nt"]
    hours = storm["time"] / 3600.0

    keys = ["resistive_over_conductive", "half_space_100", "conductive_over_resistive"]
    results = {key: geoelectric_field(ILLUSTRATIVE_MODELS[key], b, dt) for key in keys}

    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 6.40))
    gs = GridSpec(3, 1, figure=fig, height_ratios=[1.0, 1.25, 1.05],
                  hspace=0.05)
    # The bottom panels have their own spacing, independent of the full rows.
    bottom = gs[2].subgridspec(1, 2, wspace=0.03)

    ax = fig.add_subplot(gs[0])
    ax.plot(hours, b, color=PALETTE["ink"], linewidth=0.7)
    ax.set_ylabel(r"$B_y$ (nT)")
    ax.set_xlim(hours[0], hours[-1])
    ax.set_xlabel("time (hours)")
    panel_title(ax, "a", "Synthetic magnetic disturbance")

    ax = fig.add_subplot(gs[1])
    for colour, key in zip([SEQUENCE[2], SEQUENCE[0], SEQUENCE[1]], keys):
        e = results[key]["electric_mv_per_km"]
        ax.plot(hours, e, color=colour, linewidth=0.7,
                label=f"{MODEL_LABELS[key]}, peak {np.abs(e).max():.0f} mV/km")
    ax.set_ylabel(r"$E_x$ (mV/km)")
    ax.set_xlim(hours[0], hours[-1])
    ax.set_xlabel("time (hours)")
    legend = fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3, labelspacing=0.22)
    for handle in legend.get_lines():
        handle.set_linewidth(1.4)
    panel_title(ax, "b", "Electric field from three ground models")

    ax = fig.add_subplot(bottom[0])
    spectrum_b = amplitude_spectrum(b, dt)
    positive = spectrum_b["frequency"] > 0.0
    period_axis = 1.0 / spectrum_b["frequency"][positive]
    ax.loglog(period_axis, spectrum_b["amplitude"][positive], color=PALETTE["ink"],
              linewidth=0.5, alpha=0.75)
    ax.set_xlabel(r"period $T$ (s)")
    ax.set_ylabel(r"$|B_y|$ (nT)")
    ax.set_xlim(2.0 * dt, 1.0e4)
    panel_title(ax, "c", "Magnetic field spectrum")

    ax = fig.add_subplot(bottom[1])
    period = np.logspace(0, 4, 300)
    for colour, key in zip([SEQUENCE[2], SEQUENCE[0], SEQUENCE[1]], keys):
        z = surface_impedance(ILLUSTRATIVE_MODELS[key], period)
        gain = np.abs(z) / MU0 / NT_PER_TESLA * MV_PER_KM_PER_V_PER_M
        ax.loglog(period, gain, color=colour, linewidth=1.3)
    ax.set_xlabel(r"period $T$ (s)")
    ax.set_ylabel("gain (mV/km per nT)")
    ax.set_xlim(period[0], period[-1])
    panel_title(ax, "d", "transfer function")

    return save(fig, outdir / "fig_time_domain.pdf")


def figure_verification(outdir: Path) -> list[str]:
    """Three independent checks of the implementation."""
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 3.80),
                             gridspec_kw={"wspace": 0.10})

    period = np.logspace(0, 4, 200)
    ax = axes[0]
    for colour, key in zip(SEQUENCE, FIGURE_MODELS):
        model = ILLUSTRATIVE_MODELS[key]
        z_recursion = surface_impedance(model, period)
        z_matrix = surface_impedance_matrix(model, period)
        relative = np.abs(z_recursion - z_matrix) / np.abs(z_recursion)
        ax.loglog(period, np.maximum(relative, 1.0e-18), color=colour,
                  label=MODEL_LABELS[key], linewidth=1.1)
    ax.axhline(np.finfo(float).eps, color=PALETTE["ink"], linewidth=0.7,
               linestyle=(0, (3, 2)))
    ax.set_xlabel(r"period $T$ (s)")
    ax.set_ylabel("relative difference (1)")
    ax.set_xlim(period[0], period[-1])
    ax.set_ylim(1.0e-18, 1.0e-13)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower left", fontsize=8.5, ncol=2)
    panel_title(ax, "a", "Recursion and matrices")

    ax = axes[1]
    wide_period = np.logspace(-3, 7, 500)
    model = two_layer(10.0, 5.0e3, 1000.0)
    rho_a = apparent_resistivity(surface_impedance(model, wide_period), wide_period)
    ax.loglog(wide_period, rho_a, color=SEQUENCE[1], linewidth=1.4,
              label=r"$\rho_a$, two layer")
    ax.axhline(10.0, color=PALETTE["ink"], linewidth=0.7, linestyle=(0, (3, 2)))
    ax.axhline(1000.0, color=PALETTE["ink"], linewidth=0.7, linestyle=(0, (3, 2)))
    ax.text(1.0e-3, 11.0, r"$\rho_1=10\,\Omega$m", fontsize=8.5, va="bottom")
    ax.text(1.0e7, 880.0, r"$\rho_2=1000\,\Omega$m", fontsize=8.5, va="top", ha="right")
    ax.set_xlabel(r"period $T$ (s)")
    ax.set_ylabel(r"$\rho_a$ ($\Omega$m)")
    ax.set_xlim(wide_period[0], wide_period[-1])
    ax.set_ylim(5.0, 2000.0)
    panel_title(ax, "b", "asymptotic limits")

    ax = axes[2]
    model = ILLUSTRATIVE_MODELS["four_layer"]
    test_periods = np.logspace(1, 4, 13)
    amplitude_error, phase_error = [], []
    samples_per_cycle = 64
    for test_period in test_periods:
        dt = test_period / samples_per_cycle
        n = 96 * samples_per_cycle
        t = np.arange(n) * dt
        b_nt = 100.0 * np.sin(2.0 * np.pi * t / test_period)
        result = geoelectric_field(model, b_nt, dt, taper_fraction=0.20, pad_factor=2)
        e = result["electric_mv_per_km"]

        # Project onto the driving frequency over a whole number of cycles. A
        # window that ends part way through a cycle biases any amplitude
        # estimate by roughly the reciprocal of the cycle count, which would
        # otherwise be mistaken for an error in the transfer function.
        first = 30 * samples_per_cycle
        last = first + 30 * samples_per_cycle
        window = slice(first, last)
        projection = 2.0 * np.mean(
            e[window] * np.exp(-2.0j * np.pi * t[window] / test_period))
        measured_amplitude = np.abs(projection)
        measured_phase = np.angle(projection) + 0.5 * np.pi

        z = surface_impedance(model, np.array([test_period]))[0]
        expected_amplitude = np.abs(z) * (100.0 / NT_PER_TESLA / MU0) * MV_PER_KM_PER_V_PER_M
        expected_phase = np.angle(z)

        amplitude_error.append(
            abs(measured_amplitude - expected_amplitude) / expected_amplitude)
        phase_error.append(
            abs(np.angle(np.exp(1j * (measured_phase - expected_phase)))))

    ax.loglog(test_periods, amplitude_error, color=SEQUENCE[0], marker="o",
              label="amplitude error (1)")
    ax.loglog(test_periods, phase_error, color=SEQUENCE[1], marker="s",
              label="phase error (rad)")
    ax.set_xlabel(r"driving period $T$ (s)")
    ax.set_ylabel("amplitude error (1) / phase error (rad)")
    ax.set_xlim(test_periods[0] / 1.4, test_periods[-1] * 1.4)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower right", ncol=1)
    panel_title(ax, "c", "Sinusoidal response")

    return save(fig, outdir / "fig_verification.pdf")


def figure_emtf_sites(outdir: Path, study_path: Path) -> list[str]:
    """Render the archive locations and departure statistics."""
    from mt_tl.figures_emtf import figure_emtf_sites as build

    return build(outdir, study_path)


def figure_emtf_fit(outdir: Path, study_path: Path) -> list[str]:
    """Render the two fits from verified local exports."""
    from mt_tl.figures_emtf import figure_emtf_fit as build

    return build(outdir, study_path)


def figure_emtf_consequence(outdir: Path, study_path: Path) -> list[str]:
    """Render the effect of using a layered ground response."""
    from mt_tl.figures_emtf import figure_emtf_consequence as build

    return build(outdir, study_path)


def figure_source(outdir: Path, source_csv: Path, study_csv: Path) -> list[str]:
    """Render the magnetic source and electric ground comparisons."""
    from mt_tl.figures_emtf import figure_source as build

    return build(outdir, source_csv, study_csv)


def figure_kriging_performance(outdir: Path, results: dict | None = None,
                               include_preview: bool = True) -> list[str]:
    """Show complete regional error distributions, including extreme failures."""
    from mt_tl.kriging_results import load_kriging_results

    if results is None:
        results = load_kriging_results(Path(__file__).resolve().parents[2])
    validation, maxima = results['validation'], results['maxima']
    fig, axes = plt.subplots(1, 2, figsize=(8., 3.35), sharey=True,
                            layout='constrained')
    curves = [
        [(100*validation.loo_scalar_error, PALETTE['ink'], '--', 'Single site withheld'),
         (100*validation.scalar_relative_error, PALETTE['blue'], '-', 'Region withheld')],
        [(maxima.local_rho_factor, PALETTE['ink'], '--', 'Local fit'),
         (maxima.rho_factor, PALETTE['blue'], '-', 'Kriging prediction')],
    ]
    for ax, series in zip(axes, curves):
        for values, colour, style, label in series:
            x = np.sort(np.asarray(values))
            y = 100*np.arange(1, len(x)+1)/len(x)
            ax.step(np.r_[x[0], x], np.r_[0., y], where='post',
                    color=colour, ls=style, label=label)
        ax.set_xscale('log')
        ax.set_ylim(0, 101)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.legend(loc='lower right', fontsize=10)
        ax.tick_params(labelsize=10)
        ax.grid(axis='y', alpha=.2)
    axes[0].set_title('(a) Impedance prediction error', loc='left', fontsize=12)
    axes[0].set_xlabel('Relative error (%)', fontsize=11)
    axes[0].set_ylabel('Withheld sites at or below value (%)', fontsize=11)
    axes[1].set_title('(b) Apparent resistivity discrepancy', loc='left', fontsize=12)
    axes[1].set_xlabel('Largest ratio over observed periods (1)', fontsize=11)
    axes[1].axvline(100, color=PALETTE['vermillion'], ls=':', lw=1)
    axes[1].text(100, 4, ' 100', color=PALETTE['vermillion'], fontsize=10,
                 rotation=90, va='bottom')
    outdir.mkdir(parents=True, exist_ok=True)
    formats = ('pdf', 'png') if include_preview else ('pdf',)
    return save(fig, outdir / 'fig_kriging_performance', formats=formats)


def figure_kriging_regional(outdir: Path) -> list[str]:
    """Package verified study figures for the main text and regional appendix."""
    import hashlib
    import json
    import shutil

    from mt_tl.kriging_results import load_kriging_results

    repository = Path(__file__).resolve().parents[2]
    results = load_kriging_results(repository)
    regional = repository / 'scripts/conductivity_kriging/results/regional_withholding'
    provenance = json.loads((regional / 'figure_provenance.json').read_text())
    names = ['withheld_regions.pdf']
    names += ['profiles_' + r['region'].lower().replace('-', '_').replace(' ', '_') + '.pdf'
              for r in results['configuration']['regions']]
    written = figure_kriging_performance(outdir, results, include_preview=False)
    for name in names:
        source = regional / 'figures' / name
        if hashlib.sha256(source.read_bytes()).hexdigest() != provenance['figure_sha256'][name]:
            raise ValueError(f'Regional figure changed after generation: {name}')
        target = outdir / ('fig_kriging_' + name)
        shutil.copy2(source, target)
        written.append(str(target))
    results['factors'].to_csv(repository / 'data/kriging_response_discrepancies.csv', index=False)
    return written
