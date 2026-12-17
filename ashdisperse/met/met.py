import linecache
import os

import matplotlib.pyplot as plt
import metpy.calc as metcalc
import metpy.units as units
import numpy as np
import pandas as pd
from matplotlib import ticker
from matplotlib.colors import Normalize
from numba import float64, njit
from numba.types import unicode_type

from ashdisperse.met.met_netcdf import NetcdfMet

from ..records import record
from ..utilities.utilities import (SA_Density_array, SA_Density_value,
                                   SA_Pressure_array, SA_Pressure_value,
                                   SA_Temperature_array, SA_Temperature_value,
                                   interp_ex_array, interp_ex_value)
from .met_netcdf import MetProfile

MetData_spec = {}
MetData_spec["z_data"] = float64[::1]
MetData_spec["temperature_data"] = float64[::1]
MetData_spec["pressure_data"] = float64[::1]
MetData_spec["density_data"] = float64[::1]
MetData_spec["wind_U_data"] = float64[::1]
MetData_spec["wind_V_data"] = float64[::1]
MetData_spec["source"] = unicode_type
MetData_spec["surface_temperature"] = float64  # surface temperature
MetData_spec["surface_pressure"] = float64  # surface pressure
MetData_spec["lapse_tropos"] = float64  # lapse rate in troposphere
MetData_spec["lapse_stratos"] = float64  # lapse rate stratosphere
MetData_spec["height_tropos"] = float64  # height of the troposphere
MetData_spec["height_stratos"] = float64  # height of the stratosphere
MetData_spec["Ra"] = float64  # gas constant of dry air
MetData_spec["g"] = float64  # gravitational acceleration


@njit(cache=True)
def _settling_reynolds(diam, g, rho_p, rho_a, mu, max_iter=50):
    """Particle Reynolds number Re from White's drag law,

        Cd Re^2 = K,  Cd = 0.25 + 24/Re + 6/(1 + sqrt(Re)),
        K = 4/3 g' d^3 (rho_a/mu)^2,  g' = (rho_p - rho_a) g / rho_a.

    With s = sqrt(Re), and multiplying by 1 + s, this is the quintic

        P(s) = 0.25 s^5 + 6.25 s^4 + 24 s^3 + 24 s^2 - K s - K = 0,

    which is convex for s > 0 with P(0) = -K < 0, so it has one positive
    root and Newton's method from any s above it decreases monotonically
    to it.  It starts from Re = min(K/24, 2 sqrt(K)) (Cd Re^2 >= 24 Re and
    >= Re^2/4), and stops when an iterate no longer decreases: Re to
    rounding (~1e-16), smooth in rho_a, for any Re, in 4-9 iterations.
    The Fortran code (settling_reynolds) does the same operations in the
    same order.  Returns (Re, iterations); iterations > max_iter if it
    did not stop.  Re = 0 when rho_p <= rho_a."""
    gp = (rho_p - rho_a) * g / rho_a
    r = rho_a / mu
    K = 4.0 / 3.0 * gp * (diam * diam * diam) * (r * r)
    if not K > 0.0:
        return 0.0, 0
    s = np.sqrt(min(K / 24.0, 2.0 * np.sqrt(K)))
    steps_taken = 0
    while True:
        if steps_taken >= max_iter:
            return s * s, max_iter + 1
        P = (((0.25 * s + 6.25) * s + 24.0) * s + 24.0) * s * s - K * s - K
        dP = (((1.25 * s + 25.0) * s + 72.0) * s + 48.0) * s - K
        t = s - P / dP
        steps_taken += 1
        if not t < s:
            break
        s = t
    return s * s, steps_taken


@njit(cache=True)
def _drag_law_speeds(diameter, density, g, mu, rho_a):
    """Settling speeds (m/s), (heights, grain classes), of grains of the
    diameters (m) and densities (kg/m^3) in air of the densities rho_a
    (kg/m^3, one per height) and viscosity mu (_settling_reynolds)."""
    ws = np.empty((rho_a.size, diameter.size), dtype=np.float64)
    for iz in range(rho_a.size):
        for j in range(diameter.size):
            Re, steps_taken = _settling_reynolds(diameter[j], g, density[j], rho_a[iz], mu)
            if steps_taken > 50:
                raise RuntimeError("In MetData: _settling_reynolds failed to converge")
            ws[iz, j] = mu * Re / rho_a[iz] / diameter[j]
    return ws


@record(MetData_spec)
class MetData:
    def __init__(
        self,
        source: str ="standardAtmos",
        surface_temperature: float=293,
        surface_pressure: float=101325,
        lapse_tropos: float=6.5e-3,
        lapse_stratos: float=2.0e-3,
        height_tropos: float=11e3,
        height_stratos: float=20e3,
        Ra: float=285,
        g: float=9.81,
    ):
        self.surface_temperature = np.float64(surface_temperature)
        self.surface_pressure = np.float64(surface_pressure)
        self.lapse_tropos = np.float64(lapse_tropos)
        self.lapse_stratos = np.float64(lapse_stratos)
        self.height_tropos = np.float64(height_tropos)
        self.height_stratos = np.float64(height_stratos)
        self.Ra = np.float64(Ra)
        self.g = np.float64(g)
        self.source = source

        self.z_data = np.empty((0), dtype=np.float64)
        self.temperature_data = np.empty((0), dtype=np.float64)
        self.pressure_data = np.empty((0), dtype=np.float64)
        self.density_data = np.empty((0), dtype=np.float64)
        self.wind_U_data = np.empty((0), dtype=np.float64)
        self.wind_V_data = np.empty((0), dtype=np.float64)

    def set_zuv_data(self, z, u, v):
        self.z_data = z
        self.wind_U_data = u
        self.wind_V_data = v

    def has_profiles(self):
        """True when temperature, pressure and density profiles are set at
        the heights z_data: they are used, whatever the source; otherwise
        temperature, pressure and density are those of the standard
        atmosphere."""
        n = self.z_data.size
        return (n > 0 and self.temperature_data.size == n
                and self.pressure_data.size == n and self.density_data.size == n)


    def temperature_array(self, z):
        if self.has_profiles():
            temperature = interp_ex_array(z, self.z_data, self.temperature_data)
        else:
            temperature = SA_Temperature_array(
                z,
                self.surface_temperature,
                self.lapse_tropos,
                self.lapse_stratos,
                self.height_tropos,
                self.height_stratos,
            )
        return temperature

    def temperature_value(self, z):
        if self.has_profiles():
            temperature = interp_ex_value(z, self.z_data, self.temperature_data)
        else:
            temperature = SA_Temperature_value(
                z,
                self.surface_temperature,
                self.lapse_tropos,
                self.lapse_stratos,
                self.height_tropos,
                self.height_stratos,
            )
        return temperature

    def pressure_array(self, z):
        if self.has_profiles():
            pressure = interp_ex_array(z, self.z_data, self.pressure_data)
        else:
            pressure = SA_Pressure_array(
                z,
                self.surface_temperature,
                self.surface_pressure,
                self.lapse_tropos,
                self.lapse_stratos,
                self.height_tropos,
                self.height_stratos,
                self.g,
                self.Ra,
            )
        return pressure

    def pressure_value(self, z):
        if self.has_profiles():
            pressure = interp_ex_value(z, self.z_data, self.pressure_data)
        else:
            pressure = SA_Pressure_value(
                z,
                self.surface_temperature,
                self.surface_pressure,
                self.lapse_tropos,
                self.lapse_stratos,
                self.height_tropos,
                self.height_stratos,
                self.g,
                self.Ra,
            )
        return pressure

    def density_array(self, z):
        if self.has_profiles():
            density = interp_ex_array(z, self.z_data, self.density_data)
        else:
            density = SA_Density_array(
                z,
                self.surface_temperature,
                self.surface_pressure,
                self.lapse_tropos,
                self.lapse_stratos,
                self.height_tropos,
                self.height_stratos,
                self.g,
                self.Ra,
            )
        return density

    def density_value(self, z):
        if self.has_profiles():
            density = interp_ex_value(z, self.z_data, self.density_data)
        else:
            density = SA_Density_value(
                z,
                self.surface_temperature,
                self.surface_pressure,
                self.lapse_tropos,
                self.lapse_stratos,
                self.height_tropos,
                self.height_stratos,
                self.g,
                self.Ra,
            )
        return density

    def wind_U_array(self, z, scale=None):
        u = interp_ex_array(z, self.z_data, self.wind_U_data)
        if scale is None:
            ret = u
        else:
            ret = u / scale
        return ret

    def wind_U_value(self, z, scale=None):
        u = interp_ex_value(z, self.z_data, self.wind_U_data)
        if scale is None:
            ret = u
        else:
            ret = u / scale
        return ret

    def wind_V_array(self, z, scale=None):
        v = interp_ex_array(z, self.z_data, self.wind_V_data)
        if scale is None:
            ret = v
        else:
            ret = v / scale
        return ret

    def wind_V_value(self, z, scale=None):
        v = interp_ex_value(z, self.z_data, self.wind_V_data)
        if scale is None:
            ret = v
        else:
            ret = v / scale
        return ret

    def wind_speed_array(self, z):
        u = self.wind_U_array(z)
        v = self.wind_V_array(z)
        spd = np.sqrt(u * u + v * v)
        return spd

    def wind_speed_value(self, z):
        u = self.wind_U_value(z)
        v = self.wind_V_value(z)
        spd = np.sqrt(u * u + v * v)
        return spd

    def max_wind_speed(self, H, num=100):
        if self.z_data.size == 0:
            raise ValueError("the met data have no wind: set it with set_zuv_data(z, u, v)")
        z = np.arange(0.0, H + 1.0, H / (num - 1), dtype=np.float64)
        spd = self.wind_speed_array(z)
        return np.amax(spd)

    def settling_speed_array(self, params, z, scale=None):
        Ws = self.calculate_settling_speed_array(params, z)
        if scale is None:
            ret = Ws
        else:
            ret = Ws / scale
        return ret

    def settling_speed_value(self, params, z, scale=None):
        Ws = self.calculate_settling_speed_value(params, z)
        if scale is None:
            ret = Ws
        else:
            ret = Ws / scale
        return ret

    def settling_speed_for_grain_class_array(self, params, grain_i, z, scale=None):
        Ws = self.calculate_settling_speed_for_grain_class_array(params, grain_i, z)
        if scale is None:
            return Ws
        else:
            return Ws / scale

    def settling_speed_for_grain_class_value(self, params, grain_i, z, scale=None):
        Ws = self.calculate_settling_speed_for_grain_class_value(params, grain_i, z)
        if scale is None:
            return Ws
        else:
            return Ws / scale

    def calculate_settling_speed_array(self, params, z):
        """Settling speeds (m/s), (z.size, grain classes), at the heights z."""
        grains = params.grains
        if grains.settling_speed.size > 0:   # given, constant in height
            ws = np.empty((z.size, grains.settling_speed.size), dtype=np.float64)
            ws[:, :] = grains.settling_speed
            return ws
        return _drag_law_speeds(np.asarray(grains.diameter), np.asarray(grains.density),
                                params.physical.g, params.physical.mu, self.density_array(z))

    def calculate_settling_speed_value(self, params, z):
        """Settling speeds (m/s) of the grain classes at the height z."""
        grains = params.grains
        if grains.settling_speed.size > 0:   # given, constant in height
            return grains.settling_speed.copy()
        return _drag_law_speeds(np.asarray(grains.diameter), np.asarray(grains.density),
                                params.physical.g, params.physical.mu,
                                np.array([self.density_value(z)]))[0, :]

    def calculate_settling_speed_for_grain_class_array(self, params, grain_i, z):
        """Settling speeds (m/s), (z.size, 1), of class grain_i at the heights z."""
        grains = params.grains
        if grains.settling_speed.size > 0:   # given, constant in height
            return np.full((z.size, 1), grains.settling_speed[grain_i])
        return _drag_law_speeds(np.array([grains.diameter[grain_i]]), np.array([grains.density[grain_i]]),
                                params.physical.g, params.physical.mu, self.density_array(z))

    def calculate_settling_speed_for_grain_class_value(self, params, grain_i, z):
        """Settling speed (m/s) of class grain_i at the height z."""
        grains = params.grains
        if grains.settling_speed.size > 0:   # given, constant in height
            return grains.settling_speed[grain_i]
        rho_a = self.density_value(z)
        d = grains.diameter[grain_i]
        Re, steps_taken = _settling_reynolds(d, params.physical.g, grains.density[grain_i],
                                             rho_a, params.physical.mu)
        if steps_taken > 50:
            raise RuntimeError("In MetData: _settling_reynolds failed to converge")
        return params.physical.mu * Re / rho_a / d


# pylint: disable=E1101
MetData_type = MetData._numba_type_


R_DRY_AIR = 287.047   # J/kg/K, gas constant of dry air (density = p / (R T))


def _set_profiles(met, source, z, u, v, temperature, pressure, density=None):
    """Set met's profiles, sorted by height (the interpolation needs z
    increasing), without levels where any value is missing; density from
    the ideal-gas law for dry air when not given.  Returns met."""
    z, u, v, temperature, pressure = (np.asarray(a, dtype=np.float64).ravel()
                                      for a in (z, u, v, temperature, pressure))
    if density is None:
        density = pressure / (R_DRY_AIR * temperature)
    density = np.asarray(density, dtype=np.float64).ravel()
    cols = np.vstack((z, u, v, temperature, pressure, density))
    cols = cols[:, np.all(np.isfinite(cols), axis=0)]
    cols = cols[:, np.argsort(cols[0], kind="stable")]
    if cols.shape[1] < 2:
        raise ValueError(f"{source} met data: fewer than two complete levels")
    met.set_zuv_data(*(np.ascontiguousarray(c) for c in cols[:3]))
    met.temperature_data = np.ascontiguousarray(cols[3])
    met.pressure_data = np.ascontiguousarray(cols[4])
    met.density_data = np.ascontiguousarray(cols[5])
    met.source = source
    return met


_SA_KEYS = ("surface_temperature", "surface_pressure", "lapse_tropos", "lapse_stratos",
            "height_tropos", "height_stratos", "Ra", "g")
_PROFILE_KEYS = ("z_data", "wind_U_data", "wind_V_data", "temperature_data",
                 "pressure_data", "density_data")


def save_met(met: MetData, file="meteorology.npz") -> None:
    """Save met data (any source) to an .npz file; load_met reads it."""
    if os.path.exists(file):
        print(
            "WARNING: {outname} ".format(outname=file)
            + "already exists and will be replaced"
        )
    np.savez(file, source=met.source,
             **{k: getattr(met, k) for k in _SA_KEYS + _PROFILE_KEYS})


def load_met(met_file: str) -> MetData:
    """Met data from a save_met file (also those written before the
    profiles were saved for every source)."""
    if not os.path.exists(met_file):
        raise IOError("AshDisperse meteorological file {} not found".format(met_file))

    data = np.load(met_file)
    keys = set(data.files)
    met = MetData(source=str(data["source"]),
                  **{k: np.float64(data[k]) for k in _SA_KEYS if k in keys})
    old_names = {"z_data": "Z", "wind_U_data": "U", "wind_V_data": "V"}   # older files
    for k in _PROFILE_KEYS:
        name = k if k in keys else old_names.get(k)
        if name in keys:
            setattr(met, k, np.ascontiguousarray(data[name], dtype=np.float64))
    if met.z_data.size == 0:
        raise ValueError(f"{met_file} holds no wind profile")
    return met


def load_met_from_repodf(met_dataset: pd.DataFrame, indx: int) -> MetData:
    """The met data of the row with index label indx of a DataFrame from
    ``MetRepo.retrieve``."""

    if indx not in met_dataset.index:
        raise ValueError("index must be in met_dataset")

    d = met_dataset.loc[indx]
    return _set_profiles(MetData(), "repository", d["altitude"], d["wind_u"], d["wind_v"],
                         d["temperature"], d["pressure"], d["density"])

def read_wyoming_legacy_radiosonde(fname: str) -> MetData:
    if not os.path.exists(fname):
        raise FileNotFoundError(f"{fname} not found")
    columns = dict(zip(linecache.getline(fname,2).split(),linecache.getline(fname, 3).split()))
    rs = pd.read_csv(fname, sep="\\s+", skiprows=[0,2,3], usecols=list(columns.keys()))
    for col, unit in columns.items():
        if unit=='C':
            unit = 'degC'
        rs[col] = rs.apply(lambda row: row[col]*units.units(unit), axis=1)    
    rs[['U','V']] = rs.apply(lambda row: metcalc.wind_components(row['SKNT'], row['DRCT']), axis=1, result_type='expand')
    rs['MIXRATIO'] = rs.apply(lambda row: metcalc.mixing_ratio_from_relative_humidity(row['PRES'], row['TEMP'], row['RELH']), axis=1)
    rs['RHO'] = rs.apply(lambda row: metcalc.density(row['PRES'], row['TEMP'], row['MIXRATIO']), axis=1)
    
    met_data = {}
    met_data['altitude'] = rs.apply(lambda row: row['HGHT'].to('m').magnitude, axis=1).values
    met_data['wind_u'] = rs.apply(lambda row: row['U'].to('m/s').magnitude, axis=1).values
    met_data['wind_v'] = rs.apply(lambda row: row['V'].to('m/s').magnitude, axis=1).values
    met_data['temperature'] = rs.apply(lambda row: row['TEMP'].to('K').magnitude, axis=1).values
    met_data['pressure'] = rs.apply(lambda row: row['PRES'].to('Pa').magnitude, axis=1).values
    met_data['density'] = rs.apply(lambda row: row['RHO'].to('kg/m**3').magnitude, axis=1).values

    return _set_profiles(MetData(), "radiosonde", met_data["altitude"], met_data["wind_u"],
                         met_data["wind_v"], met_data["temperature"], met_data["pressure"],
                         met_data["density"])

def read_wyoming_radiosonde(fname: str) -> MetData:
    if not os.path.exists(fname):
        raise FileNotFoundError(f"{fname} not found")
    columns = [s for s in linecache.getline(fname,1).rstrip().split(',') if s not in ['time','latitude','longitude']]
    rs = pd.read_csv(fname, usecols=columns, skipinitialspace=True)
    rs.dropna(axis=0, inplace=True)
    col_units = [s.split('_')[1] for s in columns]
    columns = dict(zip(columns, col_units))
    for col, unit in columns.items():
        if unit=='C':
            unit = 'degC'
        rs[col] = rs.apply(lambda row: row[col]*units.units(unit), axis=1)    
    rs[['U','V']] = rs.apply(lambda row: metcalc.wind_components(row['wind speed_m/s'], row['wind direction_degree']), axis=1, result_type='expand')
    rs['RHO'] = rs.apply(lambda row: metcalc.density(row['pressure_hPa'], row['temperature_C'], row['mixing ratio_g/kg']), axis=1)

    rs['Geopotential'] = rs.apply(lambda row: row['geopotential height_m'] * 9.80665*units.units('m/s/s'), axis=1)
    rs['Altitude'] = rs.apply(lambda row: metcalc.geopotential_to_height(row['Geopotential']), axis=1)

    met_data = {}
    met_data['altitude'] = rs.apply(lambda row: row['Altitude'].to('m').magnitude, axis=1).values
    met_data['wind_u'] = rs.apply(lambda row: row['U'].to('m/s').magnitude, axis=1).values
    met_data['wind_v'] = rs.apply(lambda row: row['V'].to('m/s').magnitude, axis=1).values
    met_data['temperature'] = rs.apply(lambda row: row['temperature_C'].to('K').magnitude, axis=1).values
    met_data['pressure'] = rs.apply(lambda row: row['pressure_hPa'].to('Pa').magnitude, axis=1).values
    met_data['density'] = rs.apply(lambda row: row['RHO'].to('kg/m**3').magnitude, axis=1).values

    return _set_profiles(MetData(), "radiosonde", met_data["altitude"], met_data["wind_u"],
                         met_data["wind_v"], met_data["temperature"], met_data["pressure"],
                         met_data["density"])


def read_profile(file) -> MetData:
    """Met data from a text profile, as the Fortran code reads it
    ([met] source = "profile"): columns of height (m), u and v (m/s) for a
    wind in the standard atmosphere, or of these, temperature (K), pressure
    (Pa) and density (kg/m^3).  # starts a comment; heights increase."""
    with open(file) as f:
        rows = [line.split("#")[0].replace(",", " ").split() for line in f]
    rows = [r for r in rows if r]
    n = len(rows[0]) if rows else 0
    if n not in (3, 6) or any(len(r) != n for r in rows):
        raise ValueError(f"met profile file {file}: need 3 or 6 columns on every line")
    if len(rows) < 2:
        raise ValueError(f"met profile file {file} needs at least two levels")
    cols = np.array(rows, dtype=np.float64).T
    if not (np.diff(cols[0]) > 0).all():
        raise ValueError(f"met profile file {file}: altitudes must be strictly increasing")
    if n == 6:
        return _set_profiles(MetData(), "profile", *cols)
    met = MetData()
    met.set_zuv_data(*(c.copy() for c in cols))
    return met


def MetProfile_to_Met(met: MetData, profile: MetProfile, source: str = "netCDF") -> MetData:
    """Set met's profiles from a MetProfile (a NetcdfMet extraction),
    labelled source.  Returns met."""
    return _set_profiles(met, source, profile.altitude, profile.wind_U, profile.wind_V,
                         profile.temperature, profile.pressure, profile.density)


def wind_scale(max_speed):

    max_log10 = np.log10(max_speed)
    major = []
    minor = []
    for j in range(np.int64(max_log10) + 1):
        major.append(10**j)
        for k in range(2, 10):
            if k * 10**j > max_speed:
                break
            minor.append(k * 10**j)

    return major, minor


def wind_plot(met, z, show=True, savename=None):
    """Hodograph of the wind at heights z (m; a list or array), coloured by
    height.  savename: write the figure there; show: call plt.show (else
    the figure is closed)."""
    z = np.ascontiguousarray(z, dtype=np.float64)

    fig, ax = plt.subplots()

    U = met.wind_U_array(z)
    V = met.wind_V_array(z)
    speed = met.wind_speed_array(z)

    max_speed = speed.max()
    major, minor = wind_scale(max_speed)
    major.append(minor[-1])
    minor.pop(-1)

    ax.set_xlim(-max_speed, max_speed)
    ax.set_ylim(-max_speed, max_speed)
    ax.set_aspect("equal")
    ax.axis("off")

    cmap = plt.cm.viridis
    norm = Normalize(vmin=0, vmax=z[-1])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(vmin=0, vmax=z[-1]))

    ax.quiver(
        0,
        -max_speed,
        0,
        2 * max_speed,
        color="darkgray",
        headwidth=6,
        headlength=10,
        scale=1,
        scale_units="xy",
        angles="xy",
    )
    ax.quiver(
        -max_speed / 2,
        0,
        max_speed,
        0,
        color="darkgray",
        headwidth=1,
        headlength=0,
        scale=1,
        scale_units="xy",
        angles="xy",
    )
    ax.text(0, 1.1 * max_speed, "N")

    for m in major:
        ax.add_artist(plt.Circle((0, 0), m, ec="darkgray", lw=0.5, fill=False))
        ax.text(m * np.cos(45 * np.pi / 180), m * np.sin(45 * np.pi / 180), str(m))
    for m in minor:
        ax.add_artist(plt.Circle((0, 0), m, ec="darkgray", lw=0.25, fill=False))

    for (this_z, this_u, this_v) in zip(z, U, V):
        ax.quiver(
            0,
            0,
            this_u,
            this_v,
            color=cmap(norm(this_z)),
            scale=1,
            scale_units="xy",
            angles="xy",
        )

    fmt = ticker.FuncFormatter(lambda z, pos: "{:g}".format(z * 1e-3))
    cbar = fig.colorbar(sm, format=fmt, ax=ax)
    cbar.ax.set_title("Altitude (km)")

    if savename is not None:
        plt.savefig(savename)

    if show:
        plt.show()
    else:
        plt.close()

    return
