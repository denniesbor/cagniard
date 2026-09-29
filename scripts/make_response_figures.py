#!/usr/bin/env python3
"""
Role: Entry point that renders the three frequency response figures of the manuscript.
Description: Draws the surface response of the four illustrative models, the
diffusion delay in a half space, and the measured responses at two MT sites
with their layered fits, under the exp(+i omega t) convention. Reads saved
measurements and fitted models only, and records its numerical checks and
input hashes under manuscript/.build/response-figures.
Author: Dennies Bor
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mt_tl.constants import MU0
from mt_tl.figure_inputs import load_figure_inputs
from mt_tl.fields import field_profile
from mt_tl.impedance import skin_depth, surface_impedance, surface_impedance_matrix
from mt_tl.model import ILLUSTRATIVE_MODELS, LayeredEarth
from mt_tl.plotting import PALETTE, SEQUENCE, TEXT_WIDTH_IN, use_paper_style

DATA = ROOT / "data"
EXTRA = DATA / "response_measurements.npz"
GAIN_UNIT = 1e-3 / MU0  # ohm -> (mV/km)/nT
GAIN_LABEL = r"$|Z|/\mu_0$ (mV km$^{-1}$ nT$^{-1}$)"
REAL_LABEL = r"Re $(Z/\mu_0)$ (mV km$^{-1}$ nT$^{-1}$)"
IMAG_LABEL = r"Im $(Z/\mu_0)$ (mV km$^{-1}$ nT$^{-1}$)"
MODELS = [
    ("half_space_100", r"$100\ \Omega\,\mathrm{m}$ throughout", SEQUENCE[0], "-"),
    ("conductive_over_resistive", r"5 km of $10\ \Omega\,\mathrm{m}$ over $1000\ \Omega\,\mathrm{m}$", SEQUENCE[1], "--"),
    ("resistive_over_conductive", r"20 km of $1000\ \Omega\,\mathrm{m}$ over $10\ \Omega\,\mathrm{m}$", SEQUENCE[2], "-."),
    ("four_layer", r"$30,\ 500,\ 2000,\ 20\ \Omega\,\mathrm{m}$ (top to bottom)", SEQUENCE[4], ":"),
]
NAMES = ["01_surface_frequency_response", "02_diffusion_phase_delay", "03_measured_frequency_response"]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_measurements(inputs: dict) -> None:
    from mt_tl.emtf import inventory_root, load_site, usable_band
    meta = json.loads((DATA / "figure_site_metadata.json").read_text())
    arrays, sources = {}, {}
    for i in range(2):
        prefix = f"fit{i}_"
        name = str(inputs[prefix + "site"])
        record = meta["sites"][name]
        path = inventory_root() / record["source_xml"]
        if digest(path) != record["source_sha256"]:
            raise ValueError(f"original XML hash differs for {name}")
        site = load_site(path)
        if site is None:
            raise ValueError(f"unreadable measured tensor: {path}")
        mask = usable_band(site)
        np.testing.assert_array_equal(site.periods[mask], inputs[prefix + "period_s"])
        np.testing.assert_array_equal(site.zxy[mask], inputs[prefix + "zxy_ohm"])
        np.testing.assert_array_equal(site.zyx[mask], inputs[prefix + "zyx_ohm"])
        arrays[prefix + "impedance_ohm"] = site.impedance[:, mask]
        arrays[prefix + "variance_ohm2"] = site.variance[:, mask]
        arrays[prefix + "period_s"] = site.periods[mask]
        sources[name] = record
    np.savez_compressed(EXTRA, **arrays)
    EXTRA.with_suffix(".json").write_text(json.dumps({
        "schema": 1, "artifact_sha256": digest(EXTRA), "sources": sources,
        "existing_figure_inputs_sha256": digest(DATA / "figure_inputs.npz"),
        "reader_sha256": digest(ROOT / "src/mt_tl/emtf.py"),
        "description": "Full tensors and reported component variances at exactly the periods already used in the manuscript. No new selection or fitting.",
        "data_citation": "https://doi.org/10.17611/DP/EMTF/USARRAY/TA",
    }, indent=2) + "\n")


def load_measurements(inputs: dict) -> dict:
    meta = json.loads(EXTRA.with_suffix(".json").read_text())
    if meta["schema"] != 1 or digest(EXTRA) != meta["artifact_sha256"]:
        raise ValueError("measurement export failed its integrity check")
    if meta["existing_figure_inputs_sha256"] != digest(DATA / "figure_inputs.npz"):
        raise ValueError("measurement export no longer matches the manuscript figure inputs")
    if meta["reader_sha256"] != digest(ROOT / "src/mt_tl/emtf.py"):
        raise ValueError("MT reader changed since measurement export")
    with np.load(EXTRA, allow_pickle=False) as f:
        out = {k: f[k] for k in f.files}
    for i in range(2):
        prefix = f"fit{i}_"
        np.testing.assert_array_equal(out[prefix + "period_s"], inputs[prefix + "period_s"])
        np.testing.assert_array_equal(out[prefix + "impedance_ohm"][1], inputs[prefix + "zxy_ohm"])
        np.testing.assert_array_equal(out[prefix + "impedance_ohm"][2], inputs[prefix + "zyx_ohm"])
        if not np.all(np.isfinite(out[prefix + "variance_ohm2"])) or not np.all(out[prefix + "variance_ohm2"] > 0):
            raise ValueError("invalid component variance")
    return out


def title(ax, letter: str, text: str) -> None:
    ax.set_title(f"({letter}) {text}", loc="left", fontsize=9, pad=7)


def legend(ax, **kwargs):
    return ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=.94, **kwargs)


def draw_profiles(ax):
    for key, label, color, style in MODELS:
        model = ILLUSTRATIVE_MODELS[key]
        depths = np.r_[model.interface_depths, 125e3] / 1e3
        ax.plot(np.repeat(model.resistivities, 2), np.repeat(depths, 2)[1:-1],
                color=color, ls=style, label=label)
    ax.set(xscale="log", xlabel=r"Resistivity $\rho$ ($\Omega$ m)", ylabel="Depth (km)", ylim=(125, 0))
    ax.set_xticks([10, 100, 1000], labels=["10", "100", "1000"])


def surface_signal_response(model, time_s, period_s=100., amplitude_nt=100.):
    """Steady sinusoidal surface E in mV/km for prescribed B_y in nT."""
    g = surface_impedance(model, np.array([period_s]))[0] * GAIN_UNIT
    return np.real(amplitude_nt * g * np.exp(2j * np.pi * time_s / period_s))


def surface_figure(arrays: dict):
    period = np.geomspace(10, 1e4, 801)
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 7.7), layout="none")
    grid = fig.add_gridspec(3, 2, left=.085, right=.977, bottom=.118, top=.965,
                           wspace=.24, hspace=.44, height_ratios=[1, 1, .92])
    a, b, c, d, e, f = [fig.add_subplot(grid[row, col]) for row in range(3) for col in range(2)]
    handles = [Line2D([], [], color=color, ls=style, label=label)
               for _, label, color, style in MODELS]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.537, .008),
               ncol=2, fontsize=8, frameon=False, columnspacing=1.6,
               handlelength=2.0, borderaxespad=.15)
    draw_profiles(a)
    title(a, "a", "Resistivity versus depth")
    arrays["surface_period_s"] = period
    time = np.linspace(0, 200, 1001)
    input_b = 100. * np.cos(2*np.pi*time/100.)
    arrays["surface_input_time_s"] = time
    arrays["surface_input_by_nt"] = input_b
    arrays["surface_input_period_s"] = np.array(100.)
    arrays["surface_input_amplitude_nt"] = np.array(100.)
    output_max = 0.
    for key, label, color, style in MODELS:
        model = ILLUSTRATIVE_MODELS[key]
        g = surface_impedance(model, period) * GAIN_UNIT
        arrays["surface_" + key + "_gain"] = g
        b.loglog(period, abs(g), color=color, ls=style)
        c.semilogx(period, np.angle(g, deg=True), color=color, ls=style)
        d.plot(g.real, g.imag, color=color, ls=style)
        output = surface_signal_response(model, time)
        arrays["surface_" + key + "_ex_mv_per_km"] = output
        f.plot(time, output, color=color, ls=style)
        output_max = max(output_max, float(np.max(abs(output))))
        for t, marker in [(100, "o"), (1000, "s")]:
            point = (surface_impedance(model, np.array([t])) * GAIN_UNIT)[0]
            for ax, x, y in [(b, t, abs(point)), (c, t, np.angle(point, deg=True)), (d, point.real, point.imag)]:
                ax.plot(x, y, marker=marker, ms=4.4, color=color, mec="white", mew=.4, ls="none", zorder=4)
    title(b, "b", r"Amplitude ratio $|E_x|/|B_y|$")
    b.set(xlabel="Period $T$ (s)", ylabel=GAIN_LABEL, xlim=(10, 1e4))
    title(c, "c", r"Electric phase relative to $B_y$")
    c.set(xlabel="Period $T$ (s)", ylabel="Phase (degrees)", xlim=(10, 1e4), ylim=(0, 90))
    c.set_yticks([0, 30, 45, 60, 90])
    c.axhline(45, color=".4", ls=":", lw=.6, zorder=0)
    title(d, "d", r"Complex ratio $E_x/B_y=Z/\mu_0$")
    vals = np.concatenate([arrays["surface_" + k + "_gain"] for k, *_ in MODELS])
    lim = 1.08 * max(vals.real.max(), vals.imag.max())
    # Fill the allocated rectangle while retaining equal real/imaginary units.
    # Setting identical numerical limits on unequal rectangles shrinks the axes.
    pos = d.get_position()
    width_over_height = pos.width*fig.get_figwidth()/(pos.height*fig.get_figheight())
    lower = -.02*lim
    upper_x = lower + (lim-lower)*width_over_height
    d.set(xlabel=REAL_LABEL, ylabel=IMAG_LABEL, xlim=(lower, upper_x), ylim=(lower, lim))
    d.set_aspect("equal", adjustable="box")
    d.plot([0, lim], [0, lim], color=".65", lw=.6, ls=":", zorder=0)
    marks = [Line2D([], [], color=".25", marker=m, ls="none", label=f"{t} s")
             for t,m in [(100,"o"),(1000,"s")]]
    legend(d, handles=marks, loc="lower right", fontsize=7.8, title=r"Period $T$", title_fontsize=7.8)
    e.plot(time, input_b, color=PALETTE["ink"], lw=1.35)
    e.set(xlabel="Time (s)", ylabel=r"$B_y$ (nT)", xlim=(0, 200), ylim=(-120, 160))
    e.set_yticks([-100, 0, 100])
    e.text(.03, .96, r"$B_y(t)=100\cos(2\pi t/T)$, $T=100$ s",
           transform=e.transAxes, va="top", fontsize=8)
    title(e, "e", "Magnetic input: 100 nT, 100 s")
    f.set(xlabel="Time (s)", ylabel=r"$E_x$ (mV km$^{-1}$)",
          xlim=(0,200), ylim=(-1.14*output_max, 1.6*output_max))
    f.text(.03, .96, r"$E_x(t)=\frac{B_0|Z|}{\mu_0}\cos(2\pi t/T+\arg Z)$",
           transform=f.transAxes, va="top", fontsize=8)
    title(f, "f", r"Surface electric field $E_x(t)$")
    e.set_xticks([0,50,100,150,200])
    f.set_xticks([0,50,100,150,200])
    fig.canvas.draw()
    np.testing.assert_allclose(d.get_position().width, c.get_position().width, rtol=1e-12)
    return fig


def diffusion_figure(arrays: dict):
    model = ILLUSTRATIVE_MODELS["half_space_100"]
    reference_period = 100.
    delta = float(skin_depth(100., reference_period))
    u = np.linspace(0, 4, 801)
    profile = field_profile(model, reference_period, u * delta)
    q = profile["electric"] / profile["electric"][0]
    time = np.linspace(0, 200, 1201)
    fig, axs = plt.subplots(2, 2, figsize=(TEXT_WIDTH_IN, 5.55), layout="constrained")
    fig.get_layout_engine().set(w_pad=.025, h_pad=.025, wspace=.03, hspace=.035)
    a, b, c, d = axs.flat
    a.plot(u, abs(q), color=SEQUENCE[0])
    a.scatter([1], [np.exp(-1)], color=SEQUENCE[1], s=22, zorder=5)
    a.axvline(1, color=".5", ls=":", lw=.7)
    a.axhline(np.exp(-1), color=".5", ls=":", lw=.7)
    a.annotate(r"$e^{-1}=0.368$", (1,np.exp(-1)), xytext=(1.4,.5), fontsize=8,
               arrowprops=dict(arrowstyle="-", lw=.6))
    a.set(xlabel=r"Depth $z/\delta$ (1)", ylabel=r"Amplitude $|Q|$ (1)", xlim=(0,4), ylim=(0,1.05))
    title(a, "a", "Amplitude with depth")
    b.plot(q.real, q.imag, color=SEQUENCE[0])
    angle = np.linspace(0, 2*np.pi, 300)
    b.plot(np.exp(-1)*np.cos(angle), np.exp(-1)*np.sin(angle), color=".7", lw=.6, ls=":")
    b.axhline(0, color=".7", lw=.5)
    b.axvline(0, color=".7", lw=.5)
    for index, color in zip([0,1,2], SEQUENCE[:3]):
        v = np.exp(-(1+1j)*index)
        b.annotate("", (v.real,v.imag), (0,0), arrowprops=dict(arrowstyle="->", lw=1, color=color))
        b.plot(v.real,v.imag, "o", color=color, ms=4)
        b.annotate(f"{index}" + r"$\delta$", (v.real,v.imag), xytext=(( -16 if index == 0 else 5), (9 if index == 0 else -9)), textcoords="offset points", fontsize=8)
    depth_marker = np.exp(-(1+1j)*.6)
    b.annotate("Increasing depth", (depth_marker.real, depth_marker.imag),
               xytext=(.88, .02), textcoords="axes fraction", ha="right", fontsize=8,
               arrowprops=dict(arrowstyle="->", lw=.7, connectionstyle="arc3,rad=.2"))
    b.text(.97,.92,r"$Q=e^{-z/\delta}e^{-iz/\delta}$",ha="right",transform=b.transAxes,fontsize=10)
    b.text(.97,.82,r"$z=\delta$: phase $=-57.3^\circ$",ha="right",transform=b.transAxes,fontsize=8)
    b.set(xlabel=r"Re $Q$ (1)", ylabel=r"Im $Q$ (1)", xlim=(-.42,1.08), ylim=(-.56,.46))
    b.set_aspect("equal", adjustable="box")
    title(b, "b", "Depth response in the complex plane")
    for depth, color, style in zip([0,1,2], SEQUENCE[:3], ["-","--","-."]):
        real = np.real(np.exp(-(1+1j)*depth)*np.exp(2j*np.pi*time/reference_period))
        arrays[f"depth_{depth}delta_e_normalized"] = real
        c.plot(time, real, color=color, ls=style, label=f"$z={depth}"+r"\delta$")
    c.set(xlabel="Time (s)",ylabel=r"$E_x(z,t)/|E_x(0)|$ (1)",xlim=(0,200),ylim=(-1.15,1.15))
    c.set_yticks([-1,-.5,0,.5,1])
    fig.legend(*c.get_legend_handles_labels(), loc="outside lower left", ncol=3, fontsize=8)
    title(c, "c", "A 100 s sinusoid at three depths")
    periods = np.geomspace(10,1e4,801)
    omega = 2*np.pi/periods
    fixed_depth = delta
    continuous_phase = -fixed_depth/skin_depth(100.,periods)
    tau_p = -continuous_phase/omega
    tau_g = tau_p/2
    d.loglog(periods,tau_p,color=SEQUENCE[0],label=r"Phase delay $\tau_{\mathrm{ph}}$")
    d.loglog(periods,tau_g,color=SEQUENCE[1],ls="--",label=r"Group delay $\tau_{\mathrm{gr}}$")
    d.axvline(100,color=".6",ls=":",lw=.7)
    d.plot([100],[100/(2*np.pi)],"o",color=SEQUENCE[0])
    d.plot([100],[100/(4*np.pi)],"o",color=SEQUENCE[1])
    d.set(xlabel="Period $T$ (s)",ylabel="Delay (s)",xlim=(10,1e4),ylim=(1.8,260))
    fig.legend(*d.get_legend_handles_labels(), loc="outside lower right", ncol=2, fontsize=8)
    d.text(.96,.06,r"$\tau_{\mathrm{gr}}=\tau_{\mathrm{ph}}/2$",ha="right",transform=d.transAxes,fontsize=11)
    title(d,"d",f"Fixed depth: {delta/1e3:.1f} km")
    arrays.update(depth_over_delta=u,depth_q=q,depth_time_s=time,delay_period_s=periods,
                  delay_fixed_depth_m=np.array(delta),phase_delay_s=tau_p,group_delay_s=tau_g)
    return fig


def measured_figure(inputs: dict, measured: dict, arrays: dict):
    fig, axs = plt.subplots(3,2,figsize=(TEXT_WIDTH_IN,8.15),layout="constrained",
                            gridspec_kw={"height_ratios":[1,1,1.12]})
    fig.get_layout_engine().set(w_pad=.025,h_pad=.025,wspace=.045,hspace=.035)
    for i in range(2):
        prefix=f"fit{i}_"
        name=str(inputs[prefix+"site"])
        periods=inputs[prefix+"period_s"]
        model=LayeredEarth(inputs[prefix+"rho_ohm_m"],inputs[prefix+"thickness_m"])
        smooth=np.geomspace(periods.min(),periods.max(),801)
        fitted=surface_impedance(model,smooth)*GAIN_UNIT
        native_fit=surface_impedance(model,periods)*GAIN_UNIT
        a,b,c=axs[:,i]
        reference_period = 102.4
        matches = np.flatnonzero(np.isclose(periods, reference_period, rtol=0, atol=1e-7))
        if matches.size != 1:
            raise ValueError(f"{name} must contain the recorded period {reference_period} s")
        ref = int(matches[0])
        highlighted = []
        for component,sign,color,marker,label in [(1,1,SEQUENCE[0],"o",r"$Z_{xy}/\mu_0$"),
                                                  (2,-1,SEQUENCE[1],"s",r"$-Z_{yx}/\mu_0$")]:
            z=sign*measured[prefix+"impedance_ohm"][component]
            g=z*GAIN_UNIT
            # The archived variance is that of the complex value, so the modulus
            # and the phase times the modulus each carry half of it.
            sigma=np.sqrt(measured[prefix+"variance_ohm2"][component]/2)
            arrays[prefix+f"component{component}_gain"]=g
            a.errorbar(periods,abs(g),yerr=sigma*GAIN_UNIT,fmt=marker,ms=3.4,mfc="white",mew=.8,
                       color=color,elinewidth=.6,capsize=1.4,label=label,zorder=4)
            b.errorbar(periods,np.angle(g,deg=True),yerr=np.degrees(sigma/abs(z)),fmt=marker,
                       ms=3.4,mfc="white",mew=.8,color=color,elinewidth=.6,capsize=1.4,zorder=4)
            c.plot(g.real,g.imag,marker,ms=3.5,mfc="white",mew=.8,color=color,zorder=4)
            c.plot(g[ref].real,g[ref].imag,marker,ms=6,mfc=color,mec="white",mew=.6,color=color,zorder=6)
            highlighted.append((g[ref], color))
            a.plot(periods[ref],abs(g[ref]),marker,ms=5,mfc=color,mec="white",mew=.5,color=color,zorder=6)
            b.plot(periods[ref],np.angle(g[ref],deg=True),marker,ms=5,mfc=color,mec="white",mew=.5,color=color,zorder=6)
        a.loglog(smooth,abs(fitted),color=PALETTE["ink"],lw=1.2,label="Layered fit")
        b.semilogx(smooth,np.angle(fitted,deg=True),color=PALETTE["ink"],lw=1.2)
        c.plot(fitted.real,fitted.imag,color=PALETTE["ink"],lw=1.2)
        c.plot(native_fit[ref].real,native_fit[ref].imag,"D",ms=4.6,mfc=PALETTE["ink"],
               mec="white",mew=.6,color=PALETTE["ink"],zorder=7)
        highlighted.append((native_fit[ref], PALETTE["ink"]))
        for ax in (a, b):
            ax.axvline(reference_period, color=".4", ls=":", lw=.8, zorder=1)
            ax.text(reference_period*1.12, .98, r"$T=102.4$ s", transform=ax.get_xaxis_transform(),
                    va="top", ha="left", fontsize=7.8)
        a.set(xlabel="Period $T$ (s)",ylabel=GAIN_LABEL,xlim=(10,1e4),ylim=(.012,30))
        b.set(xlabel="Period $T$ (s)",ylabel="Phase (degrees)",xlim=(10,1e4),ylim=(20,115))
        b.set_yticks([30,45,60,90,110])
        b.axhline(45,color=".55",ls=":",lw=.7)
        title(a,"ab"[i],name+": amplitude response")
        title(b,"cd"[i],name+": phase response")
        title(c,"ef"[i],name+": complex response")
        c.set(xlabel=REAL_LABEL,ylabel=IMAG_LABEL)
        values=np.r_[measured[prefix+"impedance_ohm"][1]*GAIN_UNIT,
                     -measured[prefix+"impedance_ohm"][2]*GAIN_UNIT,fitted]
        hi=max(values.real.max(),values.imag.max())*1.1
        low=min(0,values.real.min(),values.imag.min())-.045*hi
        c.set_xlim(low,hi)
        c.set_ylim(-.045*hi,hi)
        c.set_aspect("equal",adjustable="box")
        c.plot([0,hi],[0,hi],ls=":",lw=.6,color=".65",zorder=0)
        c.axvline(0,color=".7",lw=.5,zorder=0)
        label_position = (.76, .23) if i == 0 else (.76, .31)
        for response, color in highlighted:
            c.annotate(r"$T=102.4$ s", xy=(response.real,response.imag),
                       xytext=label_position, textcoords="axes fraction", ha="center", va="center",
                       fontsize=8, color=PALETTE["ink"], zorder=8,
                       bbox=dict(boxstyle="round,pad=.2", fc="white", ec="none", alpha=1),
                       arrowprops=dict(arrowstyle="->", color=color, lw=.8,
                                       shrinkA=4, shrinkB=4, connectionstyle="arc3,rad=0"))
        arrays[prefix+"fit_period_s"]=smooth
        arrays[prefix+"fitted_gain"]=fitted
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3, fontsize=8)
    return fig


def checks(inputs: dict) -> dict:
    periods=np.geomspace(10,1e4,801)
    errors={}
    for key,_,_,_ in MODELS:
        model=ILLUSTRATIVE_MODELS[key]
        recursive=surface_impedance(model,periods)
        matrix=surface_impedance_matrix(model,periods)
        error=float(np.max(abs(recursive-matrix)/abs(matrix)))
        if error>1e-10: raise AssertionError(f"layer matrices disagree: {key}")
        errors[key]=error
    rho=100.
    omega=2*np.pi/periods
    reference=(1+1j)*np.sqrt(omega*MU0*rho/2)
    np.testing.assert_allclose(surface_impedance(ILLUSTRATIVE_MODELS['half_space_100'],periods),reference,rtol=1e-13)
    delta=float(skin_depth(rho,100.))
    u=np.linspace(0,4,801)
    f=field_profile(ILLUSTRATIVE_MODELS['half_space_100'],100.,u*delta)
    q=f['electric']/f['electric'][0]
    np.testing.assert_allclose(q,np.exp(-(1+1j)*u),rtol=1e-12,atol=1e-14)
    # Differentiate independently at fixed physical depth, not fixed z/delta.
    phase=lambda w: -delta*np.sqrt(w*MU0/(2*rho))
    eps=1e-4
    numerical=-(phase(omega*(1+eps))-phase(omega*(1-eps)))/(2*omega*eps)
    exact=delta/(2*omega*skin_depth(rho,periods))
    np.testing.assert_allclose(numerical,exact,rtol=1e-8)
    delay_error=float(np.max(abs(numerical-exact)/exact))
    # One nT through a 1 ohm E/H response, converted directly from SI.
    direct=1e-9/MU0*1e6
    np.testing.assert_allclose(direct,GAIN_UNIT,rtol=1e-14)
    # Recover gain from two complete periods of the plotted real waveform.
    # Compare with the independent layer-matrix solution, including units/sign.
    signal_time = np.arange(2000) * .1
    kernel = np.exp(-2j*np.pi*signal_time/100.)
    recovered_errors = {}
    for key, _, _, _ in MODELS:
        model = ILLUSTRATIVE_MODELS[key]
        output = surface_signal_response(model, signal_time)
        recovered = 2*np.mean(output*kernel)/100.
        independent = surface_impedance_matrix(model, np.array([100.]))[0]*GAIN_UNIT
        np.testing.assert_allclose(recovered, independent, rtol=1e-12, atol=1e-14)
        recovered_errors[key] = float(abs(recovered-independent)/abs(independent))
    return {"surface_sinusoid_recovered_gain_relative_error":recovered_errors,
            "layer_matrix_max_relative_error":errors,
            "depth_solution_max_absolute_error":float(np.max(abs(q-np.exp(-(1+1j)*u)))),
            "group_delay_derivative_max_relative_error":delay_error,
            "native_measurement_matches":"exact, both off-diagonal components at both sites",
            "native_period_counts":[int(inputs[f'fit{i}_period_s'].size) for i in range(2)],
            "reference_skin_depth_km":delta/1e3,
            "reference_phase_delay_s":100/(2*np.pi),"reference_group_delay_s":100/(4*np.pi),
            "gain_unit_conversion":"checked against direct SI conversion"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir",type=Path,default=ROOT/"manuscript/figures")
    parser.add_argument("--record-dir",type=Path,default=ROOT/"manuscript/.build/response-figures")
    parser.add_argument("--refresh-measurements",action="store_true",help="Export original XML variances after exact checks against existing inputs")
    args=parser.parse_args()
    outdir=args.outdir.resolve()
    outdir.mkdir(parents=True,exist_ok=True)
    record_dir=args.record_dir.resolve()
    record_dir.mkdir(parents=True,exist_ok=True)
    inputs=load_figure_inputs(DATA)
    if args.refresh_measurements: export_measurements(inputs)
    measured=load_measurements(inputs)
    verification=checks(inputs)
    use_paper_style()
    arrays={}
    builders=[lambda:surface_figure(arrays),lambda:diffusion_figure(arrays),lambda:measured_figure(inputs,measured,arrays)]
    for name,builder in zip(NAMES,builders):
        fig=builder()
        # Keep the explicit layout of each figure when it is saved.
        # Matplotlib otherwise restores a None engine from the global style.
        with matplotlib.rc_context({"figure.constrained_layout.use": False,
                                    "figure.autolayout": False}):
            fig.savefig(outdir/(name+".pdf"))
        plt.close(fig)
    np.savez_compressed(record_dir/"plotted_arrays.npz",**arrays)
    sources=["scripts/make_response_figures.py","src/mt_tl/fields.py","src/mt_tl/impedance.py","src/mt_tl/model.py", "src/mt_tl/constants.py","src/mt_tl/plotting.py","data/figure_inputs.npz","data/figure_inputs.json","data/figure_site_metadata.json","data/response_measurements.npz","data/response_measurements.json"]
    (record_dir/"provenance.json").write_text(json.dumps({
        "schema":1,"convention":"exp(+i omega t). Z=E/H. E/B=Z/mu0", "checks":verification,
        "inputs_sha256":{p:digest(ROOT/p) for p in sources},
        "plotted_arrays_sha256":digest(record_dir/"plotted_arrays.npz"),
        "output_sha256":{p.name:digest(p) for p in sorted(outdir.glob('0[123]_*.pdf'))},
        "new_inversions":0,"measured_tensor_interpolation":False,
    },indent=2)+"\n")
    print(json.dumps(verification,indent=2))
    print(f"response figures written to {outdir}")


if __name__=="__main__":
    main()
