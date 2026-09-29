"""
Role: Reader and dimensionality analysis for archived magnetotelluric transfer functions.
Description: Loads EMTF XML transfer functions through bezpy, converts them to SI,
and measures how far each site departs from the one dimensional assumption the
rest of this package makes. The archive convention is mV/km/nT, established by
the EMTF datatype definition, so every impedance is multiplied by 1e3 times the
permeability of free space on the way in and everything downstream is in ohm.
Author: Dennies Bor
"""

import csv
import hashlib
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mt_tl.constants import MU0
from mt_tl.logging_config import get_logger

log = get_logger(__name__)

EMTF_TO_OHM = 1.0e3 * MU0
"""Conversion from the archive unit mV/km/nT to ohm. bezpy emits Site1d
impedances by multiplying the SI value by 1e-3/MU0, so this is that constant
inverted, not an independent guess."""

DEFAULT_EMTF_ROOT = (Path(__file__).resolve().parents[2]
                     / "external" / "EMTF" / "SPUD_bundle_2025-10-08T14.10.29")
"""Default location of the SPUD bundle that holds the two displayed sites.
Its parent is the inventory root. Override with MT_TL_EMTF_ROOT and
MT_TL_EMTF_INVENTORY_ROOT. Nothing here writes to the archive."""


def inventory_root() -> Path:
    """Directory holding the station inventory and every SPUD bundle.

    Archive paths recorded under data/ are relative to it, so the record does not
    depend on where the archive sits on a particular machine.
    """
    root = Path(os.environ.get("MT_TL_EMTF_INVENTORY_ROOT", DEFAULT_EMTF_ROOT.parent))
    if not root.is_dir():
        raise FileNotFoundError(
            f"EMTF inventory not found at {root}. Set MT_TL_EMTF_INVENTORY_ROOT to "
            "the directory holding the station inventory and the SPUD bundles.")
    return root


def emtf_root() -> Path:
    """Directory holding the EMTF XML bundle.

    Raises rather than falling back to an empty result, because a silently empty
    site list would turn into a study of zero sites that still produced a figure.
    """
    root = Path(os.environ.get("MT_TL_EMTF_ROOT", DEFAULT_EMTF_ROOT))
    if not root.is_dir():
        raise FileNotFoundError(
            f"EMTF archive not found at {root}. Set MT_TL_EMTF_ROOT to the "
            "directory holding the SPUD bundle."
        )
    return root


@dataclass(frozen=True)
class MeasuredSite:
    """One archived transfer function, in SI.

    impedance holds the four tensor entries in the order xx, xy, yx, yy, in ohm.
    variance holds the reported variance of each entry in the same order and in
    the square of that unit. Both share the shape (4, n_period).
    """

    name: str
    latitude: float
    longitude: float
    periods: np.ndarray
    impedance: np.ndarray
    variance: np.ndarray
    rating: int
    source: str

    @property
    def n_periods(self) -> int:
        return int(self.periods.size)

    @property
    def zxy(self) -> np.ndarray:
        return self.impedance[1]

    @property
    def zyx(self) -> np.ndarray:
        return self.impedance[2]

    def berdichevsky(self) -> np.ndarray:
        """Rotationally invariant scalar impedance (Zxy - Zyx)/2, in ohm.

        For a layered Earth Zyx equals minus Zxy, so this reduces to Zxy exactly
        and the scalar theory of this package applies without approximation. For
        any other structure it is the conventional way to force a tensor into a
        single number, and the error that forcing introduces is what
        scripts/run_emtf_study.py measures.
        """
        return 0.5 * (self.zxy - self.zyx)

    def berdichevsky_variance(self) -> np.ndarray:
        """Variance of the Berdichevsky average, treating the two entries as
        independent, which is what the archive reports."""
        return 0.25 * (self.variance[1] + self.variance[2])


def load_site(path: Path) -> MeasuredSite | None:
    """Read one EMTF XML file, or return None when it cannot be used.

    None is returned only for a file that cannot be parsed or that carries no
    usable tensor. Quality selection is a separate decision and lives in
    select_sites, so that the count of rejections stays visible.
    """
    from bezpy.mt import read_xml

    try:
        site = read_xml(str(path))
    except Exception as error:
        log.warning("unreadable %s: %s", path.name, error)
        return None

    impedance = np.asarray(getattr(site, "Z", None), dtype=complex)
    variance = np.asarray(getattr(site, "Z_var", None), dtype=float)
    periods = np.asarray(getattr(site, "periods", None), dtype=float)

    if impedance.ndim != 2 or impedance.shape[0] != 4:
        return None
    if variance.shape != impedance.shape or periods.size != impedance.shape[1]:
        return None

    return MeasuredSite(
        name=str(site.name),
        latitude=float(site.latitude),
        longitude=float(site.longitude),
        periods=periods,
        impedance=impedance * EMTF_TO_OHM,
        variance=variance * EMTF_TO_OHM ** 2,
        rating=int(getattr(site, "rating", 0) or 0),
        source=path.name,
    )


def usable_band(site: MeasuredSite, min_period: float = 10.0,
                max_period: float = 10000.0,
                max_relative_error: float = 0.25) -> np.ndarray:
    """Boolean mask of periods fit to use.

    A band is kept when it lies in the requested period range, when every tensor
    entry and its variance are finite, and when the reported error on the
    Berdichevsky average is below max_relative_error of its own magnitude. The
    period range is the one that matters for induced currents in grounded
    networks, which is the application this package serves.
    """
    inside = (site.periods >= min_period) & (site.periods <= max_period)
    finite = np.all(np.isfinite(site.impedance), axis=0) & \
        np.all(np.isfinite(site.variance), axis=0) & \
        np.all(site.variance > 0.0, axis=0)

    average = site.berdichevsky()
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.sqrt(site.berdichevsky_variance()) / np.abs(average)
    precise = np.isfinite(relative) & (relative <= max_relative_error)

    return inside & finite & precise


def swift_skew(site: MeasuredSite, mask: np.ndarray) -> np.ndarray:
    """|Zxx + Zyy| / |Zxy - Zyx|, zero for a one or two dimensional Earth.

    The quantity is due to Swift. It detects three dimensional structure but not
    two dimensional structure, because a two dimensional Earth has a rotation
    that makes the diagonal vanish.
    """
    zxx, zxy, zyx, zyy = site.impedance[:, mask]
    return np.abs(zxx + zyy) / np.abs(zxy - zyx)


def off_diagonal_asymmetry(site: MeasuredSite, mask: np.ndarray) -> np.ndarray:
    """Normalised difference between the two off diagonal magnitudes.

    Exactly zero for a layered Earth, where Zyx equals minus Zxy. This is the
    quantity a one dimensional model cannot reproduce at all, whatever
    resistivity profile is chosen, so it is the direct measure of how much
    structure the scalar theory must discard.
    """
    _, zxy, zyx, _ = site.impedance[:, mask]
    return np.abs(np.abs(zxy) - np.abs(zyx)) / (0.5 * (np.abs(zxy) + np.abs(zyx)))


def apparent_resistivity_of(z: np.ndarray, periods: np.ndarray) -> np.ndarray:
    """Cagniard apparent resistivity of an arbitrary impedance array, in ohm m."""
    omega = 2.0 * np.pi / periods
    return np.abs(z) ** 2 / (omega * MU0)


def select_sites(limit: int | None = None, min_bands: int = 8,
                 min_rating: int = 3, root: Path | None = None,
                 seed: int = 20260914) -> tuple[list[MeasuredSite], dict[str, int]]:
    """Load sites from the archive and report why each rejection happened.

    The returned counter is part of the result, not a log line, so a study can
    state how many sites it started from and how many survived each criterion.
    When limit is set the files are drawn by a seeded shuffle rather than by
    directory order, because directory order is alphabetical by state and would
    otherwise sample one region.
    """
    root = root or emtf_root()
    files = sorted(root.glob("*/*.xml"))
    if not files:
        raise FileNotFoundError(f"no EMTF XML files under {root}")

    order = np.random.default_rng(seed).permutation(len(files))
    counts = {"files": len(files), "unreadable": 0, "low_rating": 0,
              "too_few_bands": 0, "accepted": 0,
              "rating_filter_applied": True, "minimum_rating": min_rating}

    accepted: list[MeasuredSite] = []
    for index in order:
        if limit is not None and len(accepted) >= limit:
            break
        site = load_site(files[index])
        if site is None:
            counts["unreadable"] += 1
            continue
        if site.rating < min_rating:
            counts["low_rating"] += 1
            continue
        if int(usable_band(site).sum()) < min_bands:
            counts["too_few_bands"] += 1
            continue
        accepted.append(site)
        counts["accepted"] += 1

    log.info("EMTF selection: %s", counts)
    return accepted, counts


def select_inventory_sites(root: Path | None = None,
                           catalog: Path | None = None,
                           min_bands: int = 8) -> tuple[list[MeasuredSite], dict]:
    """Read every inventory station, without a filter on overall site rating.

    Geographic orientation and the count of usable periods are checked for
    every product. Missing, unreadable, or ambiguous products raise an error.
    """
    root = root or inventory_root()
    catalog = catalog or root / "USMTArray_unique_grid_points_1616_sites.txt"
    with catalog.open() as handle:
        names = [row["Site"] for row in csv.DictReader(handle)]
    if not names or any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("MT station inventory requires unique nonempty identifiers")
    wanted = set(names)
    selected = {}
    sources = []
    files = sorted(root.rglob("*.xml"))
    for path in files:
        xml = ET.parse(path).getroot()
        name = xml.findtext("./Site/Id")
        if name not in wanted:
            continue
        if name in selected:
            raise ValueError(f"Multiple XML products for inventory station {name}")
        orientation = xml.find("./Site/Orientation")
        if (orientation is None or (orientation.text or "").strip() != "orthogonal"
                or orientation.get("angle_to_geographic_north") is None
                or abs(float(orientation.get("angle_to_geographic_north"))) > 1e-8):
            raise ValueError(f"Geographic orientation needs resolution for {name}")
        site = load_site(path)
        if site is None or site.name != name:
            raise ValueError(f"Unreadable MT product for inventory station {name}")
        if int(usable_band(site).sum()) < min_bands:
            raise ValueError(f"Fewer than {min_bands} usable periods for inventory station {name}")
        selected[name] = site
        sources.append(dict(site=name, path=str(path.relative_to(root)),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    missing = wanted - set(selected)
    if missing:
        raise ValueError(f"Missing MT inventory stations: {sorted(missing)}")
    counts = dict(files=len(files), inventory=len(names), unreadable=0,
                  rating_filter_applied=False, minimum_rating=None,
                  too_few_bands=0, accepted=len(selected), catalog=catalog.name,
                  catalog_sha256=hashlib.sha256(catalog.read_bytes()).hexdigest(),
                  sources=sources)
    return [selected[name] for name in sorted(selected)], counts
