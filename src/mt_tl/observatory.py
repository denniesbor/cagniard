"""
Role: Reader for magnetic observatory records.
Description: Loads IAGA-2002 magnetograms through bezpy and assembles them into
one array of time by station by component that the source interpolation can
consume. Gaps are reported rather than filled silently. A short gap may be
bridged, but only up to a stated number of samples and only with the count of
what was bridged returned alongside the data, because a filled gap that nobody
counted becomes an observation that was never made.
Author: Dennies Bor
"""

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mt_tl.logging_config import get_logger

log = get_logger(__name__)

DEFAULT_OBSERVATORY_ROOT = Path(__file__).resolve().parents[2] / "external" / "geomag_data"
"""Default location of the IAGA-2002 records. Override with MT_TL_GEOMAG_ROOT.
Nothing here writes to the archive."""

EARTH_RADIUS_M = 6371.0e3


def observatory_root() -> Path:
    root = Path(os.environ.get("MT_TL_GEOMAG_ROOT", DEFAULT_OBSERVATORY_ROOT))
    if not root.is_dir():
        raise FileNotFoundError(
            f"observatory archive not found at {root}. Set MT_TL_GEOMAG_ROOT to "
            "the directory holding the yearly IAGA folders."
        )
    return root


@dataclass(frozen=True)
class ObservatoryStack:
    """Magnetograms from several stations on one common time base.

    field has shape (n_time, n_station, 3) in nT, ordered north, east, down.
    location has shape (n_station, 2) as latitude and longitude in degrees.
    gap_fraction records, per station, how much of the record was bridged rather
    than measured.
    """

    codes: list[str]
    location: np.ndarray
    times: np.ndarray
    field: np.ndarray
    gap_fraction: np.ndarray

    @property
    def n_stations(self) -> int:
        return len(self.codes)

    @property
    def sample_interval_s(self) -> float:
        if self.times.size < 2:
            raise ValueError("a sample interval needs at least two samples")
        intervals = np.diff(self.times) / np.timedelta64(1, "s")
        if not np.all(np.isfinite(intervals)) or intervals[0] <= 0 or not np.all(intervals == intervals[0]):
            raise ValueError("observatory timestamps must be regular and strictly increasing")
        return float(intervals[0])

    def location_with_radius(self, radius: float = EARTH_RADIUS_M) -> np.ndarray:
        """Station positions as latitude, longitude, radius, which is the shape
        the source interpolation expects."""
        out = np.zeros((self.n_stations, 3))
        out[:, :2] = self.location
        out[:, 2] = radius
        return out

    def without(self, index: int) -> tuple["ObservatoryStack", np.ndarray]:
        """This stack with one station removed, and that station's field.

        Used for the leave one out test, which is the only way to measure how
        well the interpolation predicts where nothing was measured.
        """
        keep = [i for i in range(self.n_stations) if i != index]
        reduced = ObservatoryStack(
            codes=[self.codes[i] for i in keep],
            location=self.location[keep],
            times=self.times,
            field=self.field[:, keep, :],
            gap_fraction=self.gap_fraction[keep],
        )
        return reduced, self.field[:, index, :]


def _bridge_short_gaps(series: np.ndarray, max_samples: int) -> tuple[np.ndarray, float]:
    """Linearly bridge runs of missing samples no longer than max_samples.

    Returns the bridged series and the fraction of samples that were missing.
    Longer runs are left as they are, so a caller that refuses gaps still sees
    them.
    """
    missing = ~np.isfinite(series)
    fraction = float(missing.mean())
    if not missing.any():
        return series, 0.0

    out = series.copy()
    index = np.arange(series.size)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], missing.view(np.int8), [0]])))
    for start, stop in zip(edges[::2], edges[1::2]):
        if stop - start > max_samples:
            continue
        if start == 0 or stop == series.size:
            continue
        out[start:stop] = np.interp(index[start:stop],
                                    [start - 1, stop],
                                    [series[start - 1], series[stop]])
    return out, fraction


def load_storm(year: int, days: list[str], root: Path | None = None,
               max_gap_samples: int = 5,
               max_gap_fraction: float = 0.02) -> ObservatoryStack:
    """Every station holding all of the requested UTC days, on a minute grid.

    days are IAGA date strings such as "20240510". A station is used only when it
    has every requested day and when its gap fraction is at or below
    max_gap_fraction, so the returned stack is rectangular and mostly measured.
    Recorded timestamps place each sample on the requested minute grid before
    gaps are counted or bridged. Duplicate, off-grid, or wrong-day timestamps
    raise an error. Stations dropped for missing data are logged by name.
    """
    import pandas as pd
    from bezpy.mag import read_iaga

    dates = pd.to_datetime(days, format="%Y%m%d", errors="raise")
    if not len(dates) or any(day.year != year for day in dates):
        raise ValueError("days must name at least one date in the requested year")
    if len(dates) > 1 and not np.all(np.diff(dates.to_numpy()) == np.timedelta64(1, "D")):
        raise ValueError("days must be consecutive and strictly increasing")
    if max_gap_samples < 0 or not 0 <= max_gap_fraction <= 1:
        raise ValueError("gap limits require a nonnegative sample count and a fraction between zero and one")
    expected_times = pd.date_range(dates[0], dates[-1] + pd.Timedelta(days=1), freq="min", inclusive="left")

    root = root or observatory_root()
    year_dir = root / str(year)
    if not year_dir.is_dir():
        raise FileNotFoundError(f"no observatory data for {year} under {root}")

    codes, locations, frames, gaps, rejected = [], [], [], [], []
    for station_dir in sorted(p for p in year_dir.iterdir() if p.is_dir()):
        files = []
        for day in days:
            matches = sorted(station_dir.glob(f"*{day}*"))
            if not matches:
                files = []
                break
            files.append(matches[0])
        if not files:
            rejected.append((station_dir.name, "missing a requested day"))
            continue

        pieces, header = [], None
        for path, day in zip(files, dates):
            frame, head = read_iaga(str(path), return_header=True)
            if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.hasnans:
                raise ValueError(f"invalid IAGA timestamps in {path}")
            frame.index = pd.to_datetime(frame.index, utc=True).tz_convert(None)
            if frame.index.has_duplicates:
                raise ValueError(f"duplicate IAGA timestamps in {path}")
            if not np.all(frame.index == frame.index.floor("min")):
                raise ValueError(f"IAGA timestamps are not on the minute grid in {path}")
            if not np.all(frame.index.normalize() == day):
                raise ValueError(f"IAGA timestamps fall outside the requested day in {path}")
            pieces.append(frame)
            header = header or head
        frame = pd.concat(pieces).sort_index().reindex(expected_times)

        components = []
        worst_gap = 0.0
        for name in ("X", "Y", "Z"):
            values = frame[name].to_numpy(dtype=float)
            values = np.where(np.abs(values) > 8.0e4, np.nan, values)
            bridged, fraction = _bridge_short_gaps(values, max_gap_samples)
            components.append(bridged)
            worst_gap = max(worst_gap, fraction)

        stacked = np.column_stack(components)
        if worst_gap > max_gap_fraction:
            rejected.append((station_dir.name,
                             f"gap fraction {worst_gap:.3f} above {max_gap_fraction}"))
            continue
        if not np.all(np.isfinite(stacked)):
            unbridged = int((~np.isfinite(stacked)).any(axis=1).sum())
            rejected.append((station_dir.name,
                             f"{unbridged} samples in gaps longer than "
                             f"{max_gap_samples} and left unbridged"))
            continue

        # IAGA reports longitude east of Greenwich in [0, 360). Subtracting 360
        # unconditionally is correct only west of it and puts a station in the
        # eastern hemisphere beyond the antimeridian, where a source fit would
        # place it on the wrong side of the world.
        longitude = float(header["geodetic longitude"])
        longitude = ((longitude + 180.0) % 360.0) - 180.0

        codes.append(str(header["iaga code"]).upper())
        locations.append([float(header["geodetic latitude"]), longitude])
        frames.append(stacked)
        gaps.append(worst_gap)

    if not codes:
        raise RuntimeError(f"no usable observatory met the criteria for {days}")

    field = np.stack(frames, axis=1)
    # The disturbance, not the main field, drives induction. Removing the median
    # of each component at each station is the standard baseline for a storm
    # window and is reversible, unlike an absolute calibration.
    field = field - np.median(field, axis=0, keepdims=True)

    times = expected_times.to_numpy(dtype="datetime64[ns]")

    for name, reason in rejected:
        log.info("observatory %s not used: %s", name, reason)
    log.info("loaded %d observatories, %d samples", len(codes), field.shape[0])

    return ObservatoryStack(codes=codes, location=np.array(locations),
                            times=times, field=field,
                            gap_fraction=np.array(gaps))
