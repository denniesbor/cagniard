"""
Role: Layered earth conductivity model.
Description: Defines the one dimensional stack of uniform horizontal layers that
terminates in a half space. Resistivity is stored in ohm m and thickness in
metres. The model validates its own geometry on construction, because a negative
thickness or a zero resistivity produces an impedance that is finite and wrong
rather than an error the caller can see.
Author: Dennies Bor
"""

from dataclasses import dataclass, field

import numpy as np

from mt_tl.constants import MU0, SKIN_DEPTH_COEFFICIENT


@dataclass(frozen=True)
class LayeredEarth:
    """A stack of uniform layers over a terminating half space.

    resistivities holds one value for every layer including the basement.
    thicknesses holds one value for every layer above the basement, so it is
    always one shorter than resistivities. A model with a single resistivity and
    no thickness is a uniform half space.
    """

    resistivities: np.ndarray
    thicknesses: np.ndarray
    name: str = ""
    reference: str = ""
    _: dict = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        rho = np.asarray(self.resistivities, dtype=float)
        thick = np.asarray(self.thicknesses, dtype=float)
        object.__setattr__(self, "resistivities", rho)
        object.__setattr__(self, "thicknesses", thick)

        if rho.ndim != 1 or rho.size == 0:
            raise ValueError("resistivities must be a non empty one dimensional array")
        if thick.ndim != 1:
            raise ValueError("thicknesses must be one dimensional")
        if thick.size != rho.size - 1:
            raise ValueError(
                "thicknesses must have one entry fewer than resistivities, "
                f"got {thick.size} thicknesses for {rho.size} layers"
            )
        if not np.all(np.isfinite(rho)) or np.any(rho <= 0.0):
            raise ValueError("every resistivity must be finite and strictly positive")
        if thick.size and (not np.all(np.isfinite(thick)) or np.any(thick <= 0.0)):
            raise ValueError("every thickness must be finite and strictly positive")

    @property
    def n_layers(self) -> int:
        return int(self.resistivities.size)

    @property
    def conductivities(self) -> np.ndarray:
        return 1.0 / self.resistivities

    @property
    def interface_depths(self) -> np.ndarray:
        """Depth of the top of every layer in metres. The first entry is zero."""
        return np.concatenate([[0.0], np.cumsum(self.thicknesses)])

    @property
    def total_thickness(self) -> float:
        """Depth to the top of the terminating half space in metres."""
        return float(np.sum(self.thicknesses)) if self.thicknesses.size else 0.0

    def is_half_space(self) -> bool:
        return self.n_layers == 1

    def resistivity_at(self, depth: np.ndarray) -> np.ndarray:
        """Resistivity sampled at one or more depths in metres."""
        depth = np.atleast_1d(np.asarray(depth, dtype=float))
        if np.any(depth < 0.0):
            raise ValueError("depth must be measured downward from the surface")
        index = np.searchsorted(self.interface_depths[1:], depth, side="right")
        return self.resistivities[index]

    def skin_depths(self, period: float) -> np.ndarray:
        """Skin depth of every layer at one period, in metres."""
        if period <= 0.0:
            raise ValueError("period must be strictly positive")
        return SKIN_DEPTH_COEFFICIENT * np.sqrt(self.resistivities * period)

    def penetration_summary(self, period: float) -> str:
        """One line description of which layers a period can resolve."""
        delta = self.skin_depths(period)
        depth = self.interface_depths
        reached = int(np.sum(depth[1:] < delta[:-1])) if self.thicknesses.size else 0
        return (
            f"T={period:g} s, basement skin depth {delta[-1] / 1e3:.1f} km, "
            f"{reached} of {self.n_layers - 1} bounded layers thinner than their own skin depth"
        )

    def describe(self) -> str:
        lines = [self.name or "unnamed model"]
        depth = self.interface_depths
        for i, rho in enumerate(self.resistivities):
            if i < self.thicknesses.size:
                lines.append(
                    f"  layer {i + 1}: {depth[i] / 1e3:8.1f} to {depth[i + 1] / 1e3:8.1f} km, "
                    f"rho = {rho:9.1f} ohm m"
                )
            else:
                lines.append(
                    f"  layer {i + 1}: {depth[i] / 1e3:8.1f} km to infinity, "
                    f"rho = {rho:9.1f} ohm m  (half space)"
                )
        return "\n".join(lines)


def half_space(resistivity: float, name: str = "") -> LayeredEarth:
    """Uniform half space of the given resistivity in ohm m."""
    return LayeredEarth(
        resistivities=np.array([resistivity]),
        thicknesses=np.array([]),
        name=name or f"uniform half space, {resistivity:g} ohm m",
    )


def two_layer(rho_upper: float, thickness: float, rho_lower: float,
              name: str = "") -> LayeredEarth:
    """One bounded layer over a half space. Thickness is in metres."""
    return LayeredEarth(
        resistivities=np.array([rho_upper, rho_lower]),
        thicknesses=np.array([thickness]),
        name=name or f"{rho_upper:g} over {rho_lower:g} ohm m at {thickness / 1e3:g} km",
    )


# Illustrative structures used by the figures and the verification script. The
# values are chosen to span the contrast range met in geoelectric hazard work.
# They are not a published profile for any named region and must not be cited as
# one.
ILLUSTRATIVE_MODELS: dict[str, LayeredEarth] = {
    "half_space_100": half_space(100.0, name="Uniform half space"),
    "conductive_over_resistive": LayeredEarth(
        resistivities=np.array([10.0, 1000.0]),
        thicknesses=np.array([5.0e3]),
        name="Conductive cover over resistive basement",
        reference="illustrative",
    ),
    "resistive_over_conductive": LayeredEarth(
        resistivities=np.array([1000.0, 10.0]),
        thicknesses=np.array([20.0e3]),
        name="Resistive shield over conductive mantle",
        reference="illustrative",
    ),
    "four_layer": LayeredEarth(
        resistivities=np.array([30.0, 500.0, 2000.0, 20.0]),
        thicknesses=np.array([2.0e3, 15.0e3, 80.0e3]),
        name="Sediment, crust, resistive lower crust, conductive mantle",
        reference="illustrative",
    ),
}


def mu0() -> float:
    return MU0
