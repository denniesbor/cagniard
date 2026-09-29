"""
Role: Figure style and drawing primitives for the manuscript figures.
Description: Sets a single matplotlib style so every figure in the document
shares one typeface, one palette, and one set of line weights. Times New Roman follows the C-SWIM plotting defaults, with STIX as a
portable fallback. Labels are sized at the final manuscript width. The
palette is the qualitative set of Okabe and Ito, which stays distinguishable
under the common forms of colour vision deficiency. Output is vector PDF.
Author: Dennies Bor
"""

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from textwrap import fill

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.io.shapereader import Reader
from cartopy.mpl.geoaxes import GeoAxes
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, Rectangle

from mt_tl.logging_config import get_logger

log = get_logger(__name__)

TEXT_WIDTH_IN = 7.10
"""Text width of the George Mason proposal layout on US letter, in inches."""

COLUMN_WIDTH_IN = 3.30
"""Width of one column of the two column proposal layout, in inches."""

PALETTE: dict[str, str] = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "ink": "#1A1A1A",
}

SEQUENCE: list[str] = [
    PALETTE["blue"],
    PALETTE["vermillion"],
    PALETTE["green"],
    PALETTE["orange"],
    PALETTE["purple"],
    PALETTE["sky"],
]

RULE = PALETTE["ink"]
"""Weight of an axis spine, a grid line, and a leader line."""


def use_paper_style() -> None:
    """Apply the manuscript style to the global matplotlib state."""
    mpl.rcParams.update({
        "figure.dpi": 140,
        "savefig.dpi": 600,
        "savefig.bbox": None,
        "figure.constrained_layout.use": True,
        "savefig.pad_inches": 0.06,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "pdf.compression": 9,

        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10.0,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,

        "axes.linewidth": 0.6,
        "axes.edgecolor": PALETTE["ink"],
        "axes.labelcolor": PALETTE["ink"],
        "axes.titlelocation": "left",
        "axes.titlepad": 4.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": mpl.cycler(color=SEQUENCE),
        "axes.grid": True,
        "axes.axisbelow": True,

        "grid.color": RULE,
        "grid.linewidth": 0.35,
        "grid.alpha": 0.12,

        "lines.linewidth": 1.35,
        "lines.markersize": 3.2,
        "lines.solid_capstyle": "round",

        "xtick.color": PALETTE["ink"],
        "ytick.color": PALETTE["ink"],
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "xtick.minor.width": 0.45,
        "ytick.minor.width": 0.45,

        "legend.frameon": False,
        "legend.handlelength": 1.7,
        "legend.handletextpad": 0.55,
        "legend.labelspacing": 0.32,
        "legend.borderaxespad": 0.3,

        "text.color": PALETTE["ink"],
    })


def panel_label(ax: plt.Axes, letter: str) -> None:
    """Add a panel identifier to an existing title."""
    panel_title(ax, letter, ax.get_title(loc="left"))


def panel_title(ax: plt.Axes, letter: str, text: str) -> None:
    """Place a concise heading above the axes, with room for two lines."""
    width_in = ax.get_position().width * ax.figure.get_figwidth()
    text = text[:1].upper() + text[1:]
    title = fill(text, width=max(18, int(width_in * 13)))
    ax.set_title(f"({letter}) {title}", loc="left", fontsize=9.0, pad=8.0)


def sequential_cmap(colour: str = PALETTE["blue"]) -> LinearSegmentedColormap:
    """Encode a scalar with tints of one palette colour on the white page."""
    return LinearSegmentedColormap.from_list("paper_tint", ["white", colour])


@lru_cache(maxsize=5)
def _map_feature(stem: str) -> cfeature.ShapelyFeature:
    path = Path(__file__).resolve().parents[2] / "data/cartography" / f"{stem}.shp"
    for suffix in (".shp", ".shx", ".dbf", ".prj"):
        if not path.with_suffix(suffix).is_file():
            raise FileNotFoundError(f"missing Cartopy map input: {path.with_suffix(suffix)}")
    reader = Reader(path)
    try:
        geometry = tuple(reader.geometries())
    finally:
        reader.close()
    return cfeature.ShapelyFeature(geometry, ccrs.PlateCarree())


def setup_map(ax: GeoAxes, extent: tuple[float, float, float, float]) -> None:
    """Apply the C-SWIM Cartopy map conventions using bundled Natural Earth data."""
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.add_feature(_map_feature("ne_110m_land"), facecolor=PALETTE["ink"],
                   edgecolor="none", alpha=0.035, zorder=0)
    for stem, width, alpha in [
            ("ne_110m_coastline", 0.5, 0.65),
            ("ne_110m_admin_0_boundary_lines_land", 0.6, 0.65),
            ("ne_110m_admin_1_states_provinces_lakes", 0.35, 0.40),
            ("ne_110m_lakes", 0.35, 0.40)]:
        ax.add_feature(_map_feature(stem), facecolor="none", edgecolor=PALETTE["ink"],
                       linewidth=width, alpha=alpha, zorder=1)
    grid = ax.gridlines(draw_labels={"bottom": "x", "left": "y"},
                        x_inline=False, y_inline=False,
                        rotate_labels=False, linewidth=0.4, color=PALETTE["ink"],
                        alpha=0.15)
    grid.top_labels = False
    grid.right_labels = False
    grid.xlabel_style = {"size": 8.5}
    grid.ylabel_style = {"size": 8.5}
    ax.spines["geo"].set_linewidth(0.6)
    ax.set_xlabel("longitude (degrees)")
    ax.set_ylabel("latitude (degrees)")


def clean_blank_axes(ax: plt.Axes) -> plt.Axes:
    """Strip an axes down to a blank drawing surface for a schematic."""
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.grid(False)
    ax.set_aspect("equal", adjustable="box")
    return ax


def arrow(ax: plt.Axes, start: Sequence[float], end: Sequence[float],
          color: str = PALETTE["ink"], width: float = 1.1,
          head: float = 5.0, style: str = "-|>", **kwargs) -> FancyArrowPatch:
    """Straight annotated arrow drawn in data coordinates."""
    patch = FancyArrowPatch(
        tuple(start), tuple(end), arrowstyle=f"{style},head_width={head / 2.4},head_length={head / 1.6}",
        mutation_scale=1.0, linewidth=width, color=color,
        shrinkA=0.0, shrinkB=0.0, joinstyle="miter", capstyle="butt", **kwargs,
    )
    ax.add_patch(patch)
    return patch


def layer_band(ax: plt.Axes, x0: float, x1: float, y_top: float, y_bottom: float,
               resistivity: float, vmin: float, vmax: float,
               alpha: float = 0.95) -> Rectangle:
    """Shaded band whose tone encodes the resistivity of a layer.

    A conductive layer is drawn dark and a resistive layer light, which is the
    convention of a resistivity section, so the reader does not have to consult
    the caption to see where the good conductor is.
    """
    cmap = sequential_cmap()
    span = np.log10(vmax) - np.log10(vmin)
    position = 0.0 if span == 0.0 else (np.log10(resistivity) - np.log10(vmin)) / span
    colour = cmap(0.65 - 0.50 * float(np.clip(position, 0.0, 1.0)))
    patch = Rectangle((x0, y_bottom), x1 - x0, y_top - y_bottom,
                      facecolor=colour, edgecolor=PALETTE["ink"], linewidth=0.5,
                      alpha=alpha, zorder=1)
    ax.add_patch(patch)
    return patch


def save(fig: plt.Figure, path: str | Path, formats: Sequence[str] = ("pdf",)) -> list[str]:
    """Write a figure once per requested format and return the paths written."""
    written = []
    for suffix in formats:
        target = str(path).rsplit(".", 1)[0] + f".{suffix}"
        fig.savefig(target)
        written.append(target)
    plt.close(fig)
    log.info("wrote %s", ", ".join(written))
    return written
