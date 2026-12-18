"""Height profiles of the vertical turbulent diffusivity Kappa_v(z).

The solver takes Kappa_v(z) as values at heights (Kappa_v, Kappa_v_z in the
parameters; a single Kappa_v is a constant).  The models here add a
turbulent part K(z) built from the met data:

* ``"boundary-layer"``: a K-profile in the atmospheric boundary layer
  (Troen & Mahrt 1986; Holtslag & Boville 1993),

      K(z) = k w_m(z) z (1 - z/h)^2,   0 < z < h,

  from the boundary-layer height h, the friction velocity u* and the surface
  sensible heat flux H (upward positive), e.g. ERA5 ``blh``, ``zust`` and
  ``-ishf`` (``surface_layer_from_netcdf``).  The velocity scale w_m is
  u*/phi_m(z/L) with the Monin-Obukhov stability function: unstable (H > 0)
  w_m^3 = u*^3 + 15 k B min(z, 0.1 h), which tends to u*^3 + 0.6 w*^3 in the
  mixed layer; stable (H < 0) phi_m = 1 + 5 z/L (z/L <= 1), 5 + z/L above.
  B = g H/(rho c_p T) is the surface buoyancy flux and L = -u*^3/(k B).
* ``"local"``: a first-order local closure from the met profile::

      K(z) = l^2 |dU/dz| f(Ri),   l = k z/(1 + k z/lambda),

  with Ri = N^2/|dU/dz|^2 the gradient Richardson number (N^2 from the
  potential temperature) and f = (1 - 16 Ri)^(1/2) when unstable.  When
  stable, f is the Louis (1979) function f = 1/(1 + 10 Ri/(1 + 5 Ri)^(1/2)).
  This "long tail" keeps some mixing above Ri = 0.25: gradients are taken on
  the met data levels, and on reanalysis levels (200-500 m apart) the
  resolved shear is weak and Ri is rarely below 0.25, which is why
  operational models use long tails.
* ``"boundary-layer+local"``: the larger of the two at each height.

In each case Kappa_v(z) = background(z) + K(z), the background being the
given Kappa_v (constant or profile).  z is the model height (z = 0 the
ground).  The Fortran code (ashdisperse__diffusivity) builds the same
profile.

The solver evaluates the model itself (PhysicalParameters.Kappa_v_model_K),
from its parts: the surface buoyancy flux B and the local closure at the met
levels.  Its pieces of the lower domain may end at the model's points
(Kappa_v_model_points): the K-profile's kinks (0.1 h unstable, z = L stable,
h), the met levels, where the two closures cross, and points towards the
ground, where w_m^3 (unstable) or phi_m (stable) vanishes a little below
z = 0, at 0.1 h GRADING_RATIO^k.  A table of the model at BL_POINTS points
across the boundary layer and the met levels (Kappa_v_model_table) is kept
for the record; interpolating it instead moved the Hekla deposit by 3e-5.
"""
import numpy as np

from ..params.physical_params import VON_KARMAN, K_profile

CP_AIR = 1004.0          # specific heat of dry air at constant pressure (J/kg/K)
R_OVER_CP = 2.0 / 7.0    # Poisson exponent for potential temperature
BL_POINTS = 64           # table points across the boundary layer
GRADING_RATIO = 0.25     # the model's points towards the ground: 0.1 h GRADING_RATIO^k
GRADING_MAX = 30         # ... at most this many, down to 1e-6 h
CROSS_SAMPLES = 64       # samples of each interval between the model's points for crossings

KAPPA_V_MODELS = ("none", "boundary-layer", "local", "boundary-layer+local")


def boundary_layer_K(z, blh, u_star, heat_flux, T0, rho0, g=9.81):
    """Turbulent diffusivity (m^2/s) of the K-profile at heights z (m):
    boundary-layer height blh (m), friction velocity u_star (m/s), surface
    sensible heat flux heat_flux (W/m^2, upward positive), surface air
    temperature T0 (K) and density rho0 (kg/m^3).  Zero at z <= 0 and
    z >= blh."""
    z = np.asarray(z, dtype=np.float64)
    B = g * heat_flux / (rho0 * CP_AIR * T0)   # surface buoyancy flux (m^2/s^3)
    return K_profile(np.ascontiguousarray(z.ravel()), blh, u_star, B).reshape(z.shape)


def _gradient(f, z):
    """df/dz on the levels z: second order inside (numpy.gradient on a
    non-uniform grid), first order at the ends."""
    n = z.size
    d = np.zeros(n)
    if n < 2:
        return d
    d[0] = (f[1] - f[0]) / (z[1] - z[0])
    d[-1] = (f[-1] - f[-2]) / (z[-1] - z[-2])
    for i in range(1, n - 1):
        hd = z[i] - z[i - 1]
        hs = z[i + 1] - z[i]
        d[i] = (hd**2 * f[i + 1] - hs**2 * f[i - 1] + (hs**2 - hd**2) * f[i]) / (
            hs * hd * (hd + hs))
    return d


def local_K(z, U, V, T, p, mixing_length=150.0, g=9.81):
    """Turbulent diffusivity (m^2/s) of the local Richardson-number closure
    at the levels z (m, increasing, > 0) from the winds U, V (m/s),
    temperature T (K) and pressure p (Pa) there."""
    z = np.asarray(z, dtype=np.float64)
    theta = T * (1.0e5 / p) ** R_OVER_CP
    dU = _gradient(U, z)
    dV = _gradient(V, z)
    dtheta = _gradient(theta, z)
    S2 = dU**2 + dV**2
    N2 = g / theta * dtheta
    K = np.zeros_like(z)
    for i in range(z.size):
        if S2[i] <= 0.0:
            continue
        Ri = N2[i] / S2[i]
        if Ri < 0.0:
            f = np.sqrt(1.0 - 16.0 * Ri)
        else:
            f = 1.0 / (1.0 + 10.0 * Ri / np.sqrt(1.0 + 5.0 * Ri))
        ell = VON_KARMAN * z[i] / (1.0 + VON_KARMAN * z[i] / mixing_length)
        K[i] = ell**2 * np.sqrt(S2[i]) * f
    return K


def met_levels(met):
    """The met data levels above the ground (z > 0) with the winds,
    temperature and pressure there."""
    z = np.asarray(met.z_data, dtype=np.float64)
    z = z[z > 0.0]
    if z.size < 2:
        raise ValueError("The local Kappa_v closure needs at least two met levels above z = 0")
    return (z, met.wind_U_array(z), met.wind_V_array(z),
            met.temperature_array(z), met.pressure_array(z))


def _model_parts(physical, met):
    """(use_bl, use_local, B, local_z, local_K) of the Kappa_v model of
    physical with the met data met: which closures it uses, the surface
    buoyancy flux of the K-profile (m^2/s^3; 0 without it) and the local
    closure at the met levels, with 0 at the ground (empty without it)."""
    model = physical.Kappa_v_model
    if model not in KAPPA_V_MODELS[1:]:
        raise ValueError(f"Kappa_v_model must be one of {KAPPA_V_MODELS}, not {model!r}")
    use_bl = model in ("boundary-layer", "boundary-layer+local")
    use_local = model in ("local", "boundary-layer+local")
    B = 0.0
    if use_bl:
        B = physical.g * physical.heat_flux / (met.density_value(0.0) * CP_AIR * met.temperature_value(0.0))
    zl = np.zeros(0)
    Kl = np.zeros(0)
    if use_local:
        z, U, V, T, p = met_levels(met)
        zl = np.concatenate(([0.0], z))
        Kl = np.concatenate(([0.0], local_K(z, U, V, T, p, physical.mixing_length, physical.g)))
    return use_bl, use_local, B, zl, Kl


def _model_K(physical, use_bl, use_local, B, zl, Kl, z):
    """The turbulent part of the model at heights z (m)."""
    K = np.interp(z, zl, Kl) if use_local else np.zeros_like(z)
    if use_bl:
        K = np.maximum(K, K_profile(z, physical.blh, physical.u_star, B))
    return K


def Kappa_v_model_table(physical, met):
    """(z, Kappa_v) (m, m^2/s) of the Kappa_v model of physical
    (PhysicalParameters) with the met data met (MetData): the background
    (the given Kappa_v) plus the turbulent part, at BL_POINTS + 1 points
    across the boundary layer, 0.1 blh, the met levels and the heights of a
    given profile.  The record of the model; the solver evaluates it
    itself."""
    use_bl, use_local, B, zl, Kl = _model_parts(physical, met)
    pts = [np.zeros(1)]
    if use_bl:
        pts.append(np.linspace(0.0, physical.blh, BL_POINTS + 1))
        pts.append(np.array([0.1 * physical.blh]))
    if use_local:
        pts.append(zl[1:])
    pts.append(np.asarray(physical.Kappa_v_z, dtype=np.float64))
    z = np.unique(np.concatenate(pts))
    return z, physical.Kappa_v_background(z) + _model_K(physical, use_bl, use_local, B, zl, Kl, z)


def Kappa_v_model_points(physical, met):
    """Heights (m) where the pieces of the lower domain may end for the
    Kappa_v model of physical with the met data met: the ground, the met
    levels and the points of a given background, and with the K-profile
    0.1 blh, blh, z = L (stable, if below blh), where the K-profile and the
    local closure cross, and 0.1 blh GRADING_RATIO^k towards the ground
    (k = 1, 2, ... until below the distance d to the singular point below
    the ground, w_m^3 = 0 unstable at -d = -u*^3/(15 k B), phi_m = 0 stable
    at -0.2 L, or 1e-6 blh)."""
    use_bl, use_local, B, zl, Kl = _model_parts(physical, met)
    return _model_points(physical, use_bl, use_local, B, zl, Kl)


def _model_points(physical, use_bl, use_local, B, zl, Kl):
    p = [np.zeros(1), np.asarray(physical.Kappa_v_z, dtype=np.float64)]
    if use_local:
        p.append(zl)
    blh = physical.blh
    us = physical.u_star
    if use_bl and blh > 0.0:
        p.append(np.array([0.1 * blh, blh]))
        d = -1.0
        if B > 0.0:
            d = us**3 / (15.0 * VON_KARMAN * B)
        elif B < 0.0 and us > 0.0:
            zL = us**3 / (VON_KARMAN * (-B))
            if zL < blh:
                p.append(np.array([zL]))
            d = 0.2 * zL
        if d >= 0.0:
            z = 0.1 * blh
            for _ in range(GRADING_MAX):
                z = GRADING_RATIO * z
                p.append(np.array([z]))
                if z < max(d, 1e-6 * blh):
                    break
        if use_local:
            q = np.unique(np.concatenate(p))

            def f(z):
                return K_profile(z, blh, us, B) - np.interp(z, zl, Kl)

            roots = []
            for i in range(q.size - 1):
                if q[i] >= blh:
                    break
                s = np.array([q[i] + (q[i + 1] - q[i]) * j / CROSS_SAMPLES for j in range(CROSS_SAMPLES + 1)])
                fs = f(s)
                for j in range(CROSS_SAMPLES):
                    if fs[j] * fs[j + 1] >= 0.0:
                        continue
                    a, b, fa = s[j], s[j + 1], fs[j]
                    for _ in range(200):
                        m = 0.5 * (a + b)
                        fm = f(np.array([m]))[0]
                        if fa * fm <= 0.0:
                            b = m
                        else:
                            a, fa = m, fm
                        if b - a < 1e-12 * blh:
                            break
                    roots.append(0.5 * (a + b))
            p.append(np.array(roots))
    return np.unique(np.concatenate(p))


def apply_Kappa_v_model(parameters, met):
    """Build parameters.physical's Kappa_v_model (if the model is not
    "none") from the met data: its parts, from which the solver evaluates
    it, and its table, the record; called by solve and refine.  The given
    Kappa_v is left as it is, so repeated calls give the same profile."""
    ph = parameters.physical
    if ph.Kappa_v_model == "none":
        ph.clear_Kappa_v_model_table()
        return parameters
    ph.validate()          # before the model is evaluated with its settings
    use_bl, use_local, B, zl, Kl = _model_parts(ph, met)
    z, values = Kappa_v_model_table(ph, met)
    ph.set_Kappa_v_model_table(z, values)
    ph.set_Kappa_v_model_parts(B, zl, Kl, _model_points(ph, use_bl, use_local, B, zl, Kl))
    return parameters


def surface_layer_from_netcdf(file, lat, lon, time):
    """Boundary-layer height (m), friction velocity (m/s) and upward surface
    sensible heat flux (W/m^2) from an ERA5 single-level NetCDF file (``blh``,
    ``zust``, and ``ishf`` or, if absent, the hourly accumulated ``sshf``) at
    (lat, lon), bilinearly interpolated, at the time step nearest to time.
    ERA5 fluxes are positive downwards; the sign is reversed here.

    Returns a dict with keys blh, u_star, heat_flux for update_parameters
    or the [physical] section of a parameter file."""
    import xarray as xr

    with xr.open_dataset(file) as ds:
        tname = "valid_time" if "valid_time" in ds.coords else "time"
        dst = ds.sel({tname: np.datetime64(time, "ns")}, method="nearest")
        from .met_netcdf import dataset_lon
        lon_c = dataset_lon(ds.longitude.values, lon)
        pt =dst.interp(latitude=lat, longitude=lon_c, method="linear")
        out = {"blh": float(pt["blh"]), "u_star": float(pt["zust"])}
        if "ishf" in pt:
            out["heat_flux"] = -float(pt["ishf"])
        elif "sshf" in pt:
            out["heat_flux"] = -float(pt["sshf"]) / 3600.0
        else:
            raise KeyError(f"{file}: neither ishf nor sshf (surface sensible heat flux) found")
    for k, v in out.items():
        if not np.isfinite(v):
            raise ValueError(f"{file}: {k} is not finite at ({lat}, {lon})")
    return out


def download_era5_surface_layer(file, extent, datetimes, quiet=False):
    """Download the ERA5 single-level fields for surface_layer_from_netcdf
    (boundary-layer height, friction velocity, instantaneous surface
    sensible heat flux) from the Copernicus CDS (needs ~/.cdsapirc).

    Args:
        file: output NetCDF file.
        extent: [west, east, south, north] in degrees.
        datetimes: list of datetime objects (UTC, on the hour).
    """
    import cdsapi

    if not datetimes:
        raise ValueError("`datetimes` must be a non-empty list of datetime objects.")
    west, east, south, north = extent
    request = {
        "product_type": "reanalysis",
        "format": "netcdf",
        "variable": ["boundary_layer_height", "friction_velocity",
                     "instantaneous_surface_sensible_heat_flux"],
        "date": sorted({dt.strftime("%Y-%m-%d") for dt in datetimes}),
        "time": sorted({f"{dt.hour:02d}:00" for dt in datetimes}),
        "area": [north, west, south, east],
    }
    cdsapi.Client(quiet=quiet).retrieve("reanalysis-era5-single-levels", request, str(file))
    return file
