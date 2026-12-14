from collections import OrderedDict

import numpy as np
from numba import float64, njit
from numba.types import unicode_type
from numba.experimental import jitclass

phys_spec = OrderedDict()
phys_spec["Kappa_h"] = float64  # Horizontal diffusion coefficient
phys_spec["Kappa_v"] = float64  # Vertical diffusion coefficient (the value, or the reference scale of a profile)
phys_spec["g"] = float64  # Gravitational acceleration
phys_spec["mu"] = float64  # Viscosity of air
# Optional height profile of the vertical diffusivity: values Kappa_v_values
# (m^2/s) at heights Kappa_v_z (m), interpolated linearly and held constant
# beyond the ends; empty arrays: the constant Kappa_v.
phys_spec["Kappa_v_z"] = float64[::1]
phys_spec["Kappa_v_values"] = float64[::1]
# Model that adds a turbulent part from the met data at solve time
# (ashdisperse.met.diffusivity): "none", "boundary-layer", "local" or
# "boundary-layer+local".  The resulting profile, background + K(z), is
# Kappa_v_model_z, Kappa_v_model_values (filled by apply_Kappa_v_model).
phys_spec["Kappa_v_model"] = unicode_type
phys_spec["Kappa_v_model_z"] = float64[::1]
phys_spec["Kappa_v_model_values"] = float64[::1]
# The model's parts (apply_Kappa_v_model), from which Kappa_v_shape evaluates
# it directly: the surface buoyancy flux of the K-profile (m^2/s^3), the local
# closure at the met levels (with 0 at the ground; empty without it), and the
# model's points, where the pieces of the lower domain may end (its kinks,
# the crossings of the two closures and a grading towards the ground;
# ashdisperse.met.diffusivity).  The table above samples the model for the
# record (result files).  Without the parts (a table set directly, or read
# from a file) Kappa_v_shape interpolates the table.
phys_spec["Kappa_v_model_B"] = float64
phys_spec["Kappa_v_local_z"] = float64[::1]
phys_spec["Kappa_v_local_values"] = float64[::1]
phys_spec["Kappa_v_model_points"] = float64[::1]
phys_spec["blh"] = float64           # boundary-layer height (m)
phys_spec["u_star"] = float64        # friction velocity (m/s)
phys_spec["heat_flux"] = float64     # surface sensible heat flux, upward (W/m^2)
phys_spec["mixing_length"] = float64 # asymptotic mixing length of the local closure (m)

VON_KARMAN = 0.4


@njit(cache=True)
def K_profile(z, blh, u_star, B):
    """Turbulent diffusivity (m^2/s) of the K-profile at heights z (m) for
    the boundary-layer height blh (m), friction velocity u_star (m/s) and
    surface buoyancy flux B (m^2/s^3); zero at z <= 0 and z >= blh
    (ashdisperse.met.diffusivity.boundary_layer_K)."""
    K = np.zeros(z.size, dtype=np.float64)
    if blh <= 0.0:
        return K
    for i in range(z.size):
        zz = z[i]
        if zz <= 0.0 or zz >= blh:
            continue
        if B >= 0.0:
            wm = np.cbrt(u_star**3 + 15.0 * VON_KARMAN * B * min(zz, 0.1 * blh))
        elif u_star > 0.0:
            zeta = VON_KARMAN * (-B) * zz / u_star**3     # z/L
            phi = 1.0 + 5.0 * zeta if zeta <= 1.0 else 5.0 + zeta
            wm = u_star / phi
        else:
            wm = 0.0
        K[i] = VON_KARMAN * wm * zz * (1.0 - zz / blh) ** 2
    return K


@jitclass(phys_spec)
class PhysicalParameters:
    def __init__(self, Kappa_h=100, Kappa_v=10, g=9.81, mu=18.5e-6):
        self.Kappa_h = np.float64(Kappa_h)
        self.Kappa_v = np.float64(Kappa_v)
        self.g = np.float64(g)
        self.mu = np.float64(mu)
        self.Kappa_v_z = np.zeros(0, dtype=np.float64)
        self.Kappa_v_values = np.zeros(0, dtype=np.float64)
        self.Kappa_v_model = "none"
        self.Kappa_v_model_z = np.zeros(0, dtype=np.float64)
        self.Kappa_v_model_values = np.zeros(0, dtype=np.float64)
        self.Kappa_v_model_B = 0.0
        self.Kappa_v_local_z = np.zeros(0, dtype=np.float64)
        self.Kappa_v_local_values = np.zeros(0, dtype=np.float64)
        self.Kappa_v_model_points = np.zeros(0, dtype=np.float64)
        self.blh = 0.0
        self.u_star = 0.0
        self.heat_flux = 0.0
        self.mixing_length = 150.0

    def set_Kappa_v_model(self, model, blh=0.0, u_star=0.0, heat_flux=0.0,
                          mixing_length=150.0):
        """Kappa_v(z) from a model, built from the met data at solve time:
        "boundary-layer" (K-profile from the boundary-layer height blh, the
        friction velocity u_star and the upward surface sensible heat flux
        heat_flux), "local" (Richardson-number closure from the met profile,
        asymptotic mixing length mixing_length, Louis (1979) function when
        stable) or
        "boundary-layer+local"; "none" uses Kappa_v as given.  Kappa_v
        (constant or profile) is the background the turbulent part is
        added to."""
        self.Kappa_v_model = model
        self.clear_Kappa_v_model_table()
        self.blh = np.float64(blh)
        self.u_star = np.float64(u_star)
        self.heat_flux = np.float64(heat_flux)
        self.mixing_length = np.float64(mixing_length)

    def set_Kappa_v_profile(self, z, values):
        """Height profile of the vertical diffusivity: values (m^2/s, positive)
        at heights z (m, strictly increasing), interpolated linearly and held
        constant beyond the ends.  Kappa_v becomes values[0], the reference
        scale.  Empty arrays restore the constant Kappa_v."""
        self.Kappa_v_z = np.asarray(z, dtype=np.float64).copy()
        self.Kappa_v_values = np.asarray(values, dtype=np.float64).copy()
        if self.Kappa_v_values.size > 0:
            self.Kappa_v = self.Kappa_v_values[0]
        self.clear_Kappa_v_model_table()

    def set_Kappa_v_model_table(self, z, values):
        """The profile built by the Kappa_v_model (apply_Kappa_v_model)."""
        self.Kappa_v_model_z = np.asarray(z, dtype=np.float64).copy()
        self.Kappa_v_model_values = np.asarray(values, dtype=np.float64).copy()

    def set_Kappa_v_model_parts(self, B, local_z, local_values, points):
        """The parts from which Kappa_v_shape evaluates the Kappa_v_model
        (apply_Kappa_v_model): the surface buoyancy flux B (m^2/s^3), the
        local closure local_values at local_z (m; empty without it) and the
        model's points (m)."""
        self.Kappa_v_model_B = np.float64(B)
        self.Kappa_v_local_z = np.asarray(local_z, dtype=np.float64).copy()
        self.Kappa_v_local_values = np.asarray(local_values, dtype=np.float64).copy()
        self.Kappa_v_model_points = np.asarray(points, dtype=np.float64).copy()

    def clear_Kappa_v_model_table(self):
        """Clear the built model: its table and its parts."""
        self.Kappa_v_model_z = np.zeros(0, dtype=np.float64)
        self.Kappa_v_model_values = np.zeros(0, dtype=np.float64)
        self.Kappa_v_model_B = 0.0
        self.Kappa_v_local_z = np.zeros(0, dtype=np.float64)
        self.Kappa_v_local_values = np.zeros(0, dtype=np.float64)
        self.Kappa_v_model_points = np.zeros(0, dtype=np.float64)

    def has_Kappa_v_profile(self):
        """Whether Kappa_v varies with height (a given profile, or one built
        by the Kappa_v_model)."""
        return (self.Kappa_v_model_z.size > 0 or self.Kappa_v_model_points.size > 0
                or self.Kappa_v_z.size > 0)

    def Kappa_v_model_K(self, z):
        """The Kappa_v_model (m^2/s) at heights z (m), from its parts: the
        background plus the larger of the local closure (linear between the
        met levels) and the K-profile."""
        K = np.zeros(z.size, dtype=np.float64)
        if self.Kappa_v_local_z.size > 0:
            K = np.interp(z, self.Kappa_v_local_z, self.Kappa_v_local_values)
        if self.Kappa_v_model == "boundary-layer" or self.Kappa_v_model == "boundary-layer+local":
            K = np.maximum(K, K_profile(z, self.blh, self.u_star, self.Kappa_v_model_B))
        return self.Kappa_v_background(z) + K

    def Kappa_v_background(self, z):
        """The given Kappa_v (m^2/s) at heights z (m): the profile, or the
        constant."""
        if self.Kappa_v_z.size == 0:
            return np.full(z.size, self.Kappa_v, dtype=np.float64)
        return np.interp(z, self.Kappa_v_z, self.Kappa_v_values)

    def Kappa_v_shape(self, z):
        """Kappa_v(z)/Kappa_v at heights z (m): the Kappa_v_model if built
        (evaluated from its parts, or else interpolated in its table), else
        the given profile; 1 for a constant."""
        if self.Kappa_v_model_points.size > 0:
            return self.Kappa_v_model_K(z) / self.Kappa_v
        if self.Kappa_v_model_z.size > 0:
            return np.interp(z, self.Kappa_v_model_z, self.Kappa_v_model_values) / self.Kappa_v
        if self.Kappa_v_z.size == 0:
            return np.ones(z.size, dtype=np.float64)
        return np.interp(z, self.Kappa_v_z, self.Kappa_v_values) / self.Kappa_v

    def validate(self):
        if self.Kappa_h < 0:
            raise ValueError("In PhysicalParameters, Kappa_h must be positive")
        if self.Kappa_v < 0:
            raise ValueError("In PhysicalParameters, Kappa_v must be positive")
        if self.g <= 0:
            raise ValueError("In PhysicalParameters, g must be positive")
        if self.mu <= 0:
            raise ValueError("In PhysicalParameters, mu must be positive")
        if self.Kappa_v_z.size != self.Kappa_v_values.size:
            raise ValueError("In PhysicalParameters, Kappa_v and Kappa_v_z must have equal sizes")
        if self.Kappa_v_z.size > 0 and self.Kappa_v <= 0:
            raise ValueError("In PhysicalParameters, Kappa_v values must be positive")
        for j in range(self.Kappa_v_z.size):
            if self.Kappa_v_values[j] <= 0:
                raise ValueError("In PhysicalParameters, Kappa_v values must be positive")
            if j > 0 and self.Kappa_v_z[j] <= self.Kappa_v_z[j - 1]:
                raise ValueError("In PhysicalParameters, Kappa_v_z must be strictly increasing")
        if not (self.Kappa_v_model == "none" or self.Kappa_v_model == "boundary-layer"
                or self.Kappa_v_model == "local" or self.Kappa_v_model == "boundary-layer+local"):
            raise ValueError("In PhysicalParameters, Kappa_v_model must be none, boundary-layer, local or boundary-layer+local")
        if self.Kappa_v_model != "none":
            if self.Kappa_v <= 0:
                raise ValueError("In PhysicalParameters, Kappa_v (the background) must be positive with a Kappa_v_model")
            if self.Kappa_v_model != "local":
                if self.blh <= 0:
                    raise ValueError("In PhysicalParameters, blh must be positive")
                if self.u_star < 0:
                    raise ValueError("In PhysicalParameters, u_star must not be negative")
            if self.Kappa_v_model != "boundary-layer" and self.mixing_length <= 0:
                raise ValueError("In PhysicalParameters, mixing_length must be positive")
        return 1

    def describe(self):
        print("Physical parameters for AshDisperse")
        print("  Horizontal diffusion coefficient Kappa_h = ", self.Kappa_h, " m^2/s")
        if self.Kappa_v_z.size > 0:
            print("  Vertical diffusion coefficient Kappa_v = ", self.Kappa_v_values, " m^2/s")
            print("    at heights Kappa_v_z = ", self.Kappa_v_z, " m")
        else:
            print("  Vertical diffusion coefficient Kappa_v = ", self.Kappa_v, " m^2/s")
        if self.Kappa_v_model != "none":
            print("  Kappa_v model: ", self.Kappa_v_model)
            if self.Kappa_v_model != "local":
                print("    boundary-layer height blh = ", self.blh, " m")
                print("    friction velocity u_star = ", self.u_star, " m/s")
                print("    surface sensible heat flux (upward) = ", self.heat_flux, " W/m^2")
            if self.Kappa_v_model != "boundary-layer":
                print("    mixing length = ", self.mixing_length, " m")
        print("  Gravitational acceleration g = ", self.g, " m/s^2")
        print("  Viscosity of air mu = ", self.mu, " kg/m/s")
        print("********************")


# pylint: disable=E1101
PhysicalParameters_type = PhysicalParameters.class_type.instance_type

def _physical_dict(self):
        return {
            "Kappa_h": float(self.Kappa_h),
            "Kappa_v": (float(self.Kappa_v) if self.Kappa_v_z.size == 0
                        else [float(v) for v in self.Kappa_v_values]),
            "g": float(self.g),
            "mu": float(self.mu),
            **({} if self.Kappa_v_z.size == 0 else {
                "Kappa_v_z": [float(v) for v in self.Kappa_v_z],
            }),
            **({} if self.Kappa_v_model == "none" else {
                "Kappa_v_model": str(self.Kappa_v_model),
                "blh": float(self.blh),
                "u_star": float(self.u_star),
                "heat_flux": float(self.heat_flux),
                "mixing_length": float(self.mixing_length),
            }),
        }


def _physical_params_equal(p1: PhysicalParameters, p2: PhysicalParameters) -> bool:
    test = (
        (p1.Kappa_h == p2.Kappa_h) and
        (p1.Kappa_v == p2.Kappa_v) and
        (p1.g == p2.g) and
        (p1.mu == p2.mu) and
        (list(p1.Kappa_v_z) == list(p2.Kappa_v_z)) and
        (list(p1.Kappa_v_values) == list(p2.Kappa_v_values)) and
        (p1.Kappa_v_model == p2.Kappa_v_model) and
        (p1.blh == p2.blh) and
        (p1.u_star == p2.u_star) and
        (p1.heat_flux == p2.heat_flux) and
        (p1.mixing_length == p2.mixing_length)
    )
    return test

def set_Kappa_v(physical, Kappa_v, Kappa_v_z=None):
    """Set physical's (PhysicalParameters) vertical diffusivity from Kappa_v,
    a number (constant) or a list of values (m^2/s) at the heights Kappa_v_z
    (m, strictly increasing, same length).  One value is a constant
    whether or not Kappa_v_z is given."""
    values = np.atleast_1d(np.asarray(Kappa_v, dtype=np.float64))
    if values.ndim != 1 or values.size == 0:
        raise ValueError("In PhysicalParameters, Kappa_v must be a number or a list of numbers")
    if Kappa_v_z is None:
        if values.size > 1:
            raise ValueError("In PhysicalParameters, a list of Kappa_v values needs Kappa_v_z (the heights)")
        z = np.zeros(0, dtype=np.float64)
    else:
        z = np.atleast_1d(np.asarray(Kappa_v_z, dtype=np.float64))
        if z.size != values.size:
            raise ValueError("In PhysicalParameters, Kappa_v and Kappa_v_z must have equal sizes")
    if np.any(values < 0):
        raise ValueError("In PhysicalParameters, Kappa_v must be positive")
    if values.size == 1:
        physical.set_Kappa_v_profile(np.zeros(0), np.zeros(0))
        physical.Kappa_v = np.float64(values[0])
    else:
        if np.any(values <= 0):
            raise ValueError("In PhysicalParameters, Kappa_v values must be positive")
        if np.any(np.diff(z) <= 0):
            raise ValueError("In PhysicalParameters, Kappa_v_z must be strictly increasing")
        physical.set_Kappa_v_profile(z, values)
    return physical
