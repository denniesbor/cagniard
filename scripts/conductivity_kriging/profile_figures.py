"""
Role: Draw comparable conductivity profiles and their MT responses.
Description: One site occupies each row of a shared three-column layout.
Profile and response uncertainty retain their distinct definitions.
Author: Dennies Bor
"""
from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter
import numpy as np
import pandas as pd

from models import INTERFACES_M, MU0, response
from mt_tl.plotting import PALETTE

EXAMPLE_SITES = ('WYL18', 'WYI21', 'WAF07', 'KSP30', 'TXB36', 'NHE60')


def profile_steps(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    top = np.r_[0., INTERFACES_M] / 1000
    bottom = np.r_[INTERFACES_M, 500000.] / 1000
    return np.repeat(values, 2), np.column_stack([top, bottom]).ravel()


def profile_comparison(
    names: Sequence[str], predictions: dict, local: dict, sites: pd.DataFrame,
    measurements: dict, keys: Sequence[str], region_label: str,
    withheld_count: int | None = None,
) -> plt.Figure:
    """Compare sites using shared axes and one legend below the panels."""
    count = len(names)
    if count not in (6, 10) or len(keys) != count:
        raise ValueError('The comparison requires six or ten sites with matching prediction keys')
    if not np.array_equal(sites.site.to_numpy(), local['sites']):
        raise ValueError('Site order differs from the saved local profiles')
    height = 9. if count == 10 else 6.4
    fig = plt.figure(figsize=(8., height), layout='constrained')
    fig.set_layout_engine('none')
    grid = fig.add_gridspec(count, 3, left=.077, right=.984,
                          bottom=1.30/height, top=1-.34/height, wspace=.20, hspace=.12)
    axes = np.empty((count, 3), dtype=object)
    for row in range(count):
        axes[row, 0] = fig.add_subplot(grid[row, 0], sharex=axes[0, 0] if row else None,
                                      sharey=axes[0, 0] if row else None)
        for col in (1, 2):
            axes[row, col] = fig.add_subplot(
                grid[row, col], sharex=axes[0, 1] if row or col == 2 else None,
                sharey=axes[0, col] if row else None,
            )
    for col, label in enumerate(('Conductivity profile', r'Apparent resistivity ($\Omega$ m)', 'Phase (degrees)')):
        pos = axes[0, col].get_position()
        fig.text(pos.x0 + pos.width / 2, 1-.20/height, label, ha='center', fontsize=14)
    fig.text(.013, .523, 'Depth (km)', rotation=90, va='center', fontsize=12)
    site_labels = []
    for row, (name, key) in enumerate(zip(names, keys)):
        i = int(np.flatnonzero(sites.site.eq(name).to_numpy())[0])
        periods = measurements[name + '__periods']
        tensor = measurements[name + '__impedance']
        scalar = .5 * (tensor[1] - tensor[2])
        mean = predictions[key + '__mean']
        sd = np.sqrt(np.diag(predictions[key + '__covariance']))
        local_mean = local['mean_log10_sigma'][i]
        local_sd = np.sqrt(np.diag(local['covariance_log10_sigma'][i]))
        ax = axes[row, 0]
        for m, s, color, style in ((local_mean, local_sd, PALETTE['ink'], '--'),
                                   (mean, sd, PALETTE['blue'], '-')):
            centre, depth = profile_steps(10.**m)
            lo, _ = profile_steps(10.**(m - 1.96*s))
            hi, _ = profile_steps(10.**(m + 1.96*s))
            ax.fill_betweenx(depth, lo, hi, color=color, alpha=.13, linewidth=0)
            ax.plot(centre, depth, color=color, ls=style, lw=1.1)
        ax.set(xscale='log', yscale='log', ylim=(500, .15))
        ax.set_yticks([1, 10, 100], labels=['1', '10', '100'])
        central = response(mean, periods)
        local_z = response(local_mean, periods)
        for col, suffix in ((1, '__rho_interval'), (2, '__phase_interval')):
            ax = axes[row, col]
            interval = predictions[key + suffix]
            def convert(z: np.ndarray) -> np.ndarray:
                return abs(z)**2 / (2*np.pi/periods*MU0) if col == 1 else np.angle(z, deg=True)
            ax.fill_between(periods, interval[0], interval[2], color=PALETTE['blue'],
                            alpha=.16, linewidth=0)
            ax.plot(periods, convert(central), color=PALETTE['blue'], lw=1.1)
            ax.plot(periods, convert(local_z), '--', color=PALETTE['ink'], lw=1.1)
            ax.plot(periods, convert(scalar), 'o', color=PALETTE['vermillion'], ms=2.7)
            ax.set_xscale('log')
            if col == 1:
                ax.set_yscale('log')
        phase_axis = axes[row, 2]
        site_labels.append(phase_axis.text(
            .96, .055, f'({chr(97+row)}) {name}', transform=phase_axis.transAxes,
            ha='right', va='bottom', fontsize=14, fontweight='bold',
            color=PALETTE['ink'],
        ))
        for ax in axes[row]:
            ax.tick_params(axis='both', which='major', labelsize=10.5, pad=1.5)
            ax.tick_params(axis='x', which='both', bottom=row == count-1, labelbottom=row == count-1)
            ax.xaxis.set_major_locator(LogLocator(numticks=4))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.label.set_size(11)
    axes[0, 1].yaxis.set_major_locator(LogLocator(numticks=4))
    axes[0, 1].yaxis.set_minor_formatter(NullFormatter())
    axes[0, 2].yaxis.set_major_locator(MaxNLocator(nbins=4))
    axes[-1, 0].set_xlabel(r'Conductivity (S m$^{-1}$)', fontsize=12)
    for ax in axes[-1, 1:]:
        ax.set_xlabel('Period (s)', fontsize=12)
    handles = [
        Line2D([], [], color=PALETTE['blue'], lw=1.2, label='Kriging prediction'),
        Line2D([], [], color=PALETTE['ink'], ls='--', lw=1.2, label='Local fit'),
        Line2D([], [], color=PALETTE['vermillion'], marker='o', ls='none', ms=3,
               label='MT observations'),
        Patch(facecolor=PALETTE['ink'], alpha=.13, edgecolor='none',
              label='Local conductivity (95% interval)'),
        Patch(facecolor=PALETTE['blue'], alpha=.16, edgecolor='none',
              label='Prediction (95% interval)'),
    ]
    fig.legend(handles=handles[:3], loc='lower left', bbox_to_anchor=(.068, .39/height),
               ncol=3, fontsize=10.5, frameon=False, columnspacing=1.2, handlelength=1.7, borderaxespad=0)
    fig.legend(handles=handles[3:], loc='lower left', bbox_to_anchor=(.068, .15/height),
               ncol=2, fontsize=10.5, frameon=False, columnspacing=1.2, handlelength=1.7, borderaxespad=0)
    fig.text(.885, .49/height, region_label, ha='center', va='center',
             fontsize=12, fontweight='bold')
    count_label = f'({withheld_count} withheld)' if withheld_count is not None else f'({count} examples)'
    fig.text(.885, .26/height, count_label, ha='center', va='center', fontsize=11)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    phase_axes = axes[:, 2]
    phase_min = min(ax.dataLim.ymin for ax in phase_axes)
    phase_max = max(ax.dataLim.ymax for ax in phase_axes)
    phase_span = phase_max - phase_min
    if not np.isfinite(phase_span) or phase_span <= 0:
        raise ValueError('Phase limits require a finite, nonzero data range')
    # Reserve the rendered label height below all curves and uncertainty bands.
    reserved = max(
        .055 + (label.get_window_extent(renderer).height + fig.dpi * 4 / 72) / ax.bbox.height
        for ax, label in zip(phase_axes, site_labels)
    )
    phase_top = phase_max + .05 * phase_span
    phase_bottom = phase_top - (phase_top - phase_min) / (1 - reserved)
    phase_axes[0].set_ylim(phase_bottom, phase_top)
    ticks = MaxNLocator(nbins=3).tick_values(phase_min, phase_max)
    phase_axes[0].set_yticks(ticks[(ticks >= phase_min - .05 * phase_span) & (ticks <= phase_top)])
    fig.canvas.draw()
    for ax, label in zip(phase_axes, site_labels):
        if label.get_window_extent(renderer).y1 >= ax.transData.transform((1, ax.dataLim.ymin))[1]:
            raise ValueError('Site label overlaps the phase data')
    lower_panel_edge = min(ax.get_tightbbox(renderer).y0 for ax in axes[-1])
    for entry in fig.legends:
        box = entry.get_window_extent(renderer)
        if box.y1 >= lower_panel_edge or not fig.bbox.contains(box.x0, box.y0) or not fig.bbox.contains(box.x1, box.y1):
            raise ValueError('Legend overlaps the panels or exceeds the figure boundary')
    return fig
