from collections import OrderedDict

import numpy as np
from numba import float64
from numba.experimental import jitclass

phys_spec = OrderedDict()
phys_spec["Kappa_h"] = float64  # Horizontal diffusion coefficient
phys_spec["Kappa_v"] = float64  # Vertical diffusion coefficient
phys_spec["g"] = float64  # Gravitational acceleration
phys_spec["mu"] = float64  # Viscosity of air
# Optional height profile of the vertical diffusivity: Kappa_v(z) =
# Kappa_v * factor(z), factor interpolated linearly in z (m) and held
# constant beyond the ends; empty arrays: factor = 1 (constant Kappa_v).
phys_spec["Kappa_v_z"] = float64[::1]
phys_spec["Kappa_v_factor"] = float64[::1]


@jitclass(phys_spec)
class PhysicalParameters:
    def __init__(self, Kappa_h=100, Kappa_v=10, g=9.81, mu=18.5e-6):
        self.Kappa_h = np.float64(Kappa_h)
        self.Kappa_v = np.float64(Kappa_v)
        self.g = np.float64(g)
        self.mu = np.float64(mu)
        self.Kappa_v_z = np.zeros(0, dtype=np.float64)
        self.Kappa_v_factor = np.zeros(0, dtype=np.float64)

    def set_Kappa_v_profile(self, z, factor):
        """Height profile of the vertical diffusivity, Kappa_v(z) = Kappa_v *
        factor(z): altitudes z (m, increasing) and positive factors; empty
        arrays restore a constant Kappa_v."""
        self.Kappa_v_z = np.asarray(z, dtype=np.float64).copy()
        self.Kappa_v_factor = np.asarray(factor, dtype=np.float64).copy()

    def has_Kappa_v_profile(self):
        return self.Kappa_v_z.size > 0

    def Kappa_v_shape(self, z):
        """factor(z) at altitudes z (m): linear interpolation of the profile,
        constant beyond its ends; 1 without a profile."""
        if self.Kappa_v_z.size == 0:
            return np.ones(z.size, dtype=np.float64)
        return np.interp(z, self.Kappa_v_z, self.Kappa_v_factor)

    def validate(self):
        if self.Kappa_h < 0:
            raise ValueError("In PhysicalParameters, Kappa_h must be positive")
        if self.Kappa_v < 0:
            raise ValueError("In PhysicalParameters, Kappa_v must be positive")
        if self.g <= 0:
            raise ValueError("In PhysicalParameters, g must be positive")
        if self.mu <= 0:
            raise ValueError("In PhysicalParameters, mu must be positive")
        if self.Kappa_v_z.size != self.Kappa_v_factor.size:
            raise ValueError("In PhysicalParameters, Kappa_v_z and Kappa_v_factor must have equal sizes")
        for j in range(self.Kappa_v_z.size):
            if self.Kappa_v_factor[j] <= 0:
                raise ValueError("In PhysicalParameters, Kappa_v_factor values must be positive")
            if j > 0 and self.Kappa_v_z[j] <= self.Kappa_v_z[j - 1]:
                raise ValueError("In PhysicalParameters, Kappa_v_z must be strictly increasing")
        return 1

    def describe(self):
        print("Physical parameters for AshDisperse")
        print("  Horizontal diffusion coefficient Kappa_h = ", self.Kappa_h, " m^2/s")
        print("  Vertical diffusion coefficient Kappa_v = ", self.Kappa_v, " m^2/s")
        if self.Kappa_v_z.size > 0:
            print("  Kappa_v height profile: z (m) = ", self.Kappa_v_z)
            print("                          factor  = ", self.Kappa_v_factor)
        print("  Gravitational acceleration g = ", self.g, " m/s^2")
        print("  Viscosity of air mu = ", self.mu, " kg/m/s")
        print("********************")


# pylint: disable=E1101
PhysicalParameters_type = PhysicalParameters.class_type.instance_type

def _physical_dict(self):
        return {
            "Kappa_h": float(self.Kappa_h),
            "Kappa_v": float(self.Kappa_v),
            "g": float(self.g),
            "mu": float(self.mu),
            **({} if self.Kappa_v_z.size == 0 else {
                "Kappa_v_z": [float(v) for v in self.Kappa_v_z],
                "Kappa_v_factor": [float(v) for v in self.Kappa_v_factor],
            }),
        }


def _physical_params_equal(p1: PhysicalParameters, p2: PhysicalParameters) -> bool:
    test = (
        (p1.Kappa_h == p2.Kappa_h) and
        (p1.Kappa_v == p2.Kappa_v) and
        (p1.g == p2.g) and
        (p1.mu == p2.mu) and
        (list(p1.Kappa_v_z) == list(p2.Kappa_v_z)) and
        (list(p1.Kappa_v_factor) == list(p2.Kappa_v_factor))
    )
    return test