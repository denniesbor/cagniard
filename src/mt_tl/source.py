"""
Role: Spatial interpolation of the magnetic disturbance between observatories.
Description: Wraps the spherical elementary current system solver so the
magnetic field recorded at a sparse observatory network can be predicted where no
magnetometer stands, which is where every magnetotelluric site is. The fit is
underdetermined by construction, many more elementary systems than observations,
so it is stabilised by truncating the small singular values. The only honest
measure of how well it predicts is to withhold a station and ask, which is what
leave_one_out does.
Author: Dennies Bor
"""

from dataclasses import dataclass

import numpy as np

from mt_tl.logging_config import get_logger
from mt_tl.observatory import EARTH_RADIUS_M, ObservatoryStack

log = get_logger(__name__)

IONOSPHERE_HEIGHT_M = 110.0e3
"""Height of the equivalent current sheet. The auroral electrojet flows near
this altitude, and the choice matters mainly for how sharply the fitted field
can vary horizontally."""


@dataclass(frozen=True)
class SourceGrid:
    """Where the elementary current systems sit.

    The grid must cover the observations and the prediction points with room to
    spare, because a system placed at the edge has to account for field that
    belongs beyond it.
    """

    latitudes: np.ndarray
    longitudes: np.ndarray
    height_m: float = IONOSPHERE_HEIGHT_M

    @classmethod
    def north_america(cls, n_latitude: int = 36, n_longitude: int = 76
                      ) -> "SourceGrid":
        return cls(latitudes=np.linspace(15.0, 85.0, n_latitude),
                   longitudes=np.linspace(-175.0, -25.0, n_longitude))

    def locations(self) -> np.ndarray:
        latitude, longitude = np.meshgrid(self.latitudes, self.longitudes,
                                          indexing="ij")
        radius = np.full(latitude.size, EARTH_RADIUS_M + self.height_m)
        return np.column_stack([latitude.ravel(), longitude.ravel(), radius])

    def contains(self, latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
        return ((latitude >= self.latitudes.min()) & (latitude <= self.latitudes.max())
                & (longitude >= self.longitudes.min())
                & (longitude <= self.longitudes.max()))

    @property
    def n_systems(self) -> int:
        return self.latitudes.size * self.longitudes.size


def predict_field(stack: ObservatoryStack, targets: np.ndarray,
                  grid: SourceGrid | None = None,
                  epsilon: float = 0.05,
                  use_vertical: bool = False) -> np.ndarray:
    """Magnetic field at the target locations, in nT, shaped (n_time, n_target, 3).

    targets holds latitude and longitude in degrees. epsilon truncates singular
    values below that fraction of the largest, which is what keeps an
    underdetermined fit from amplifying noise into structure.

    The vertical component is excluded from the fit by default. At ground level
    it carries a large contribution induced in the Earth, which a sheet current
    above the ground does not represent, so including it would bias the
    horizontal field that the impedance actually needs.
    """
    from pysecs import SECS

    grid = grid or SourceGrid.north_america()
    targets = np.atleast_2d(np.asarray(targets, dtype=float))

    weights = np.ones(stack.field.shape)
    if not use_vertical:
        weights[..., 2] = np.inf

    model = SECS(sec_df_loc=grid.locations())
    model.fit(obs_loc=stack.location_with_radius(), obs_B=stack.field,
              obs_std=weights, epsilon=epsilon)

    prediction_locations = np.zeros((targets.shape[0], 3))
    prediction_locations[:, :2] = targets[:, :2]
    prediction_locations[:, 2] = EARTH_RADIUS_M

    # The solver drops the target axis when only one location is asked for, so
    # the shape is restored here and every caller can rely on it.
    predicted = np.asarray(model.predict_B(prediction_locations))
    return predicted.reshape(stack.field.shape[0], targets.shape[0], 3)


@dataclass(frozen=True)
class LeaveOneOut:
    """Predictive error of the interpolation at one withheld station."""

    code: str
    latitude: float
    longitude: float
    nearest_neighbour_km: float
    observed_peak_nt: float
    predicted_peak_nt: float
    relative_rms: float
    relative_peak_error: float


def great_circle_km(latitude_a: float, longitude_a: float,
                    latitude_b: np.ndarray, longitude_b: np.ndarray) -> np.ndarray:
    """Distance over a spherical Earth, in kilometres."""
    phi_a, phi_b = np.radians(latitude_a), np.radians(latitude_b)
    delta_lambda = np.radians(longitude_b - longitude_a)
    central = np.arccos(np.clip(
        np.sin(phi_a) * np.sin(phi_b)
        + np.cos(phi_a) * np.cos(phi_b) * np.cos(delta_lambda), -1.0, 1.0))
    return central * EARTH_RADIUS_M / 1.0e3


def leave_one_out(stack: ObservatoryStack, grid: SourceGrid | None = None,
                  epsilon: float = 0.05) -> list[LeaveOneOut]:
    """Withhold each station in turn and predict its field from the others.

    This is the only measurement of interpolation error for which ground truth
    exists, because every other location has no magnetometer. It is not a
    measurement of the error at a magnetotelluric site: an observatory is
    typically further from its neighbours than a site in a dense survey is from
    the nearest observatory, so the distance to the nearest neighbour is reported
    with each result and should be read alongside it.
    """
    grid = grid or SourceGrid.north_america()
    inside = grid.contains(stack.location[:, 0], stack.location[:, 1])
    results: list[LeaveOneOut] = []

    for index in range(stack.n_stations):
        if not inside[index]:
            log.info("station %s lies outside the source grid and is not tested",
                     stack.codes[index])
            continue

        reduced, truth = stack.without(index)
        target = stack.location[index:index + 1]
        predicted = predict_field(reduced, target, grid=grid, epsilon=epsilon)[:, 0, :]

        observed_horizontal = truth[:, :2]
        predicted_horizontal = predicted[:, :2]
        scale = float(np.sqrt(np.mean(observed_horizontal ** 2)))
        if scale <= 0.0:
            log.warning("station %s has no horizontal variation", stack.codes[index])
            continue

        distances = great_circle_km(stack.location[index, 0],
                                    stack.location[index, 1],
                                    reduced.location[:, 0], reduced.location[:, 1])
        observed_peak = float(np.max(np.hypot(*observed_horizontal.T)))
        predicted_peak = float(np.max(np.hypot(*predicted_horizontal.T)))

        results.append(LeaveOneOut(
            code=stack.codes[index],
            latitude=float(stack.location[index, 0]),
            longitude=float(stack.location[index, 1]),
            nearest_neighbour_km=float(distances.min()),
            observed_peak_nt=observed_peak,
            predicted_peak_nt=predicted_peak,
            relative_rms=float(np.sqrt(np.mean(
                (predicted_horizontal - observed_horizontal) ** 2)) / scale),
            relative_peak_error=abs(predicted_peak - observed_peak) / observed_peak,
        ))
        log.info("left out %s: relative rms %.3f", stack.codes[index],
                 results[-1].relative_rms)

    if not results:
        raise RuntimeError("no station lay inside the source grid")
    return results
