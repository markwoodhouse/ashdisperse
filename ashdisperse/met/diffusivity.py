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
* ``"local"``: a first-order local closure from the met profile,

      K(z) = l^2 |dU/dz| f(Ri),   l = k z/(1 + k z/lambda),

  with Ri = N^2/|dU/dz|^2 the gradient Richardson number (N^2 from the
  potential temperature) and f = (1 - 16 Ri)^(1/2) when unstable.  When
  stable, ``stable_tail = "long"`` (default) is the Louis (1979) function
  f = 1/(1 + 10 Ri/(1 + 5 Ri)^(1/2)), and ``"short"`` is
  f = (1 - Ri/0.25)^2 for Ri < 0.25, 0 above (turbulence only where the flow
  is dynamically unstable).  Gradients are taken on the met data levels;
  on reanalysis levels (200-500 m apart) the resolved shear is weak and Ri is
  rarely below 0.25, which is why operational models use long tails.
* ``"boundary-layer+local"``: the larger of the two at each height.

In each case Kappa_v(z) = background(z) + K(z), the background being the
given Kappa_v (constant or profile).  z is the model height (z = 0 the
ground).  The Fortran code (ashdisperse__diffusivity) builds the same
profile.
"""
import numpy as np

VON_KARMAN = 0.4
CP_AIR = 1004.0          # specific heat of dry air at constant pressure (J/kg/K)
R_OVER_CP = 2.0 / 7.0    # Poisson exponent for potential temperature
RI_CRIT = 0.25           # critical Richardson number of the local closure
BL_POINTS = 64           # table points across the boundary layer

KAPPA_V_MODELS = ("none", "boundary-layer", "local", "boundary-layer+local")


def boundary_layer_K(z, blh, u_star, heat_flux, T0, rho0, g=9.81):
    """Turbulent diffusivity (m^2/s) of the K-profile at heights z (m):
    boundary-layer height blh (m), friction velocity u_star (m/s), surface
    sensible heat flux heat_flux (W/m^2, upward positive), surface air
    temperature T0 (K) and density rho0 (kg/m^3).  Zero at z <= 0 and
    z >= blh."""
    z = np.asarray(z, dtype=np.float64)
    K = np.zeros_like(z)
    if blh <= 0.0:
        return K
    B = g * heat_flux / (rho0 * CP_AIR * T0)   # surface buoyancy flux (m^2/s^3)
    inside = (z > 0.0) & (z < blh)
    zz = z[inside]
    if B >= 0.0:
        zs = np.minimum(zz, 0.1 * blh)
        wm = np.cbrt(u_star**3 + 15.0 * VON_KARMAN * B * zs)
    elif u_star > 0.0:
        zeta = VON_KARMAN * (-B) * zz / u_star**3     # z/L
        phi = np.where(zeta <= 1.0, 1.0 + 5.0 * zeta, 5.0 + zeta)
        wm = u_star / phi
    else:
        wm = np.zeros_like(zz)
    K[inside] = VON_KARMAN * wm * zz * (1.0 - zz / blh) ** 2
    return K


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


def local_K(z, U, V, T, p, mixing_length=150.0, g=9.81, stable_tail="long"):
    """Turbulent diffusivity (m^2/s) of the local Richardson-number closure
    at the levels z (m, increasing, > 0) from the winds U, V (m/s),
    temperature T (K) and pressure p (Pa) there; stable_tail "long" (Louis
    1979) or "short" (zero above Ri = 0.25)."""
    long_tail = _long_tail(stable_tail)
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
        elif long_tail:
            f = 1.0 / (1.0 + 10.0 * Ri / np.sqrt(1.0 + 5.0 * Ri))
        elif Ri < RI_CRIT:
            f = (1.0 - Ri / RI_CRIT) ** 2
        else:
            continue
        ell = VON_KARMAN * z[i] / (1.0 + VON_KARMAN * z[i] / mixing_length)
        K[i] = ell**2 * np.sqrt(S2[i]) * f
    return K


def _long_tail(stable_tail):
    if stable_tail not in ("long", "short"):
        raise ValueError(f"stable_tail must be 'long' or 'short', not {stable_tail!r}")
    return stable_tail == "long"


def met_levels(met):
    """The met data levels above the ground (z > 0) with the winds,
    temperature and pressure there."""
    z = np.asarray(met.z_data, dtype=np.float64)
    z = z[z > 0.0]
    if z.size < 2:
        raise ValueError("The local Kappa_v closure needs at least two met levels above z = 0")
    return (z, met.wind_U_array(z), met.wind_V_array(z),
            met.temperature_array(z), met.pressure_array(z))


def Kappa_v_model_table(physical, met):
    """(z, Kappa_v) (m, m^2/s) of the Kappa_v model of physical
    (PhysicalParameters) with the met data met (MetData): the background
    (the given Kappa_v) plus the turbulent part, at the model's points and
    the heights of a given profile."""
    model = physical.Kappa_v_model
    if model not in KAPPA_V_MODELS[1:]:
        raise ValueError(f"Kappa_v_model must be one of {KAPPA_V_MODELS}, not {model!r}")
    use_bl = model in ("boundary-layer", "boundary-layer+local")
    use_local = model in ("local", "boundary-layer+local")

    pts = [np.zeros(1)]
    if use_bl:
        pts.append(np.linspace(0.0, physical.blh, BL_POINTS + 1))
        pts.append(np.array([0.1 * physical.blh]))
    if use_local:
        zl, U, V, T, p = met_levels(met)
        Kl = local_K(zl, U, V, T, p, physical.mixing_length, physical.g,
                     physical.stable_tail)
        pts.append(zl)
    pts.append(np.asarray(physical.Kappa_v_z, dtype=np.float64))
    z = np.unique(np.concatenate(pts))

    K = np.zeros_like(z)
    if use_local:
        K = np.interp(z, np.concatenate(([0.0], zl)), np.concatenate(([0.0], Kl)))
    if use_bl:
        T0 = met.temperature_value(0.0)
        rho0 = met.density_value(0.0)
        K = np.maximum(K, boundary_layer_K(z, physical.blh, physical.u_star,
                                           physical.heat_flux, T0, rho0, physical.g))
    return z, physical.Kappa_v_background(z) + K


def apply_Kappa_v_model(parameters, met):
    """Build parameters.physical's Kappa_v_model profile (if the model is
    not "none") from the met data; called by solve and refine.  The given
    Kappa_v is left as it is, so repeated calls give the same profile."""
    ph = parameters.physical
    if ph.Kappa_v_model == "none":
        ph.clear_Kappa_v_model_table()
        return parameters
    z, values = Kappa_v_model_table(ph, met)
    ph.set_Kappa_v_model_table(z, values)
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
        if float(ds.longitude.max()) > 180.0:
            lon_c = lon % 360.0
        else:
            lon_c = ((lon + 180.0) % 360.0) - 180.0
        pt = dst.interp(latitude=lat, longitude=lon_c, method="linear")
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
