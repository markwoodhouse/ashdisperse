import linecache
import os
from collections import OrderedDict
from datetime import datetime
from math import ceil, floor
from typing import Literal, Optional

import matplotlib.pyplot as plt
import metpy.calc as metcalc
import metpy.units as units
import numpy as np
import numpy.typing as npt
import pandas as pd
import xarray as xr
from matplotlib import ticker
from matplotlib.colors import Normalize
from netCDF4 import Dataset
from numba import float64, int64, jit, njit
from numba.experimental import jitclass
from numba.types import Tuple, unicode_type
from scipy.integrate import solve_ivp

from ashdisperse.met.met_gfs import GFSarchive, GFSforecast
from ashdisperse.met.met_netcdf import NetcdfMet

from ..params.params import Parameters_type
from ..queryreport import print_text
from ..utilities.utilities import (SA_Density_array, SA_Density_value,
                                   SA_Pressure_array, SA_Pressure_value,
                                   SA_Temperature_array, SA_Temperature_value,
                                   interp_ex_array, interp_ex_value)
from .met_netcdf import MetProfile

MetData_spec = OrderedDict()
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


@jitclass(MetData_spec)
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

    @staticmethod
    def _solve_settling_function(diam, g, rho_p, rho_a, mu, max_iter=50):

        tolerance = 1e-8

        x0 = np.float64(1e-6)
        x1 = np.float64(10000)

        def _settling_func_white(Re, d, g, rho_p, rho_a, mu):
            gp = (rho_p - rho_a) * g / rho_a
            C1 = 0.25
            C2 = 6.0
            Cd = C1 + 24.0 / Re + C2 / (1 + np.sqrt(Re))
            d3 = d**3
            f = Cd * Re * Re - 4.0 / 3.0 * gp * d3 * (rho_a / mu) ** 2
            return f

        fx0 = _settling_func_white(x0, diam, g, rho_p, rho_a, mu)
        fx1 = _settling_func_white(x1, diam, g, rho_p, rho_a, mu)

        if np.abs(fx0) < np.abs(fx1):
            x0, x1 = x1, x0
            fx0, fx1 = fx1, fx0

        x2, fx2 = x0, fx0
        d = x2

        mflag = True
        steps_taken = 0

        while steps_taken < max_iter and np.abs(x1 - x0) > tolerance:
            fx0 = _settling_func_white(x0, diam, g, rho_p, rho_a, mu)
            fx1 = _settling_func_white(x1, diam, g, rho_p, rho_a, mu)
            fx2 = _settling_func_white(x2, diam, g, rho_p, rho_a, mu)

            if fx0 != fx2 and fx1 != fx2:
                L0 = (x0 * fx1 * fx2) / ((fx0 - fx1) * (fx0 - fx2))
                L1 = (x1 * fx0 * fx2) / ((fx1 - fx0) * (fx1 - fx2))
                L2 = (x2 * fx1 * fx0) / ((fx2 - fx0) * (fx2 - fx1))
                new = L0 + L1 + L2
            else:
                new = x1 - fx1 * (x1 - x0) / (fx1 - fx0)

            if (
                (new < 0.25 * (3 * x0 + x1) or new > x1)
                or (mflag and np.abs(new - x1) >= 0.5 * np.abs(x1 - x2))
                or ((not mflag) and np.abs(new - x1) >= 0.5 * np.abs(x2 - d))
                or (mflag and np.abs(x1 - x2) < tolerance)
                or ((not mflag) and np.abs(x2 - d) < tolerance)
            ):
                new = 0.5 * (x0 + x1)
                mflag = True
            else:
                mflag = False

            fnew = _settling_func_white(new, diam, g, rho_p, rho_a, mu)
            d, x2 = x2, x1

            if fx0 * fnew < 0:
                x1 = new
            else:
                x0 = new

            if np.abs(fx0) < np.abs(fx1):
                x0, x1 = x1, x0

            steps_taken += 1

        return x1, steps_taken

    def calculate_settling_speed_array(self, params, z):

        ws = np.empty((z.size, params.grains.bins), dtype=np.float64)
        if params.grains.settling_speed.size > 0:   # given, constant in height
            for j in range(params.grains.bins):
                ws[:, j] = params.grains.settling_speed[j]
            return ws

        rho_a = np.empty((z.size, 1), dtype=np.float64)
        rho_a = self.density_array(z)

        for iz, rho_az in enumerate(rho_a):

            for j, (d, rho_p) in enumerate(
                zip(params.grains.diameter, params.grains.density)
            ):

                Re, steps_taken = self._solve_settling_function(
                    d, params.physical.g, rho_p, rho_az, params.physical.mu
                )
                if steps_taken > 50:
                    raise RuntimeError(
                        "In MetData: _solve_settling_function" + " failed to converge"
                    )
                ws[iz, j] = params.physical.mu * Re / rho_az / d

        return ws

    def calculate_settling_speed_value(self, params, z):

        ws = np.empty((params.grains.bins), dtype=np.float64)
        if params.grains.settling_speed.size > 0:   # given, constant in height
            for j in range(params.grains.bins):
                ws[j] = params.grains.settling_speed[j]
            return ws

        rho_a = self.density_value(z)

        for j, (d, rho_p) in enumerate(
            zip(params.grains.diameter, params.grains.density)
        ):

            Re, steps_taken = self._solve_settling_function(
                d, params.physical.g, rho_p, rho_a, params.physical.mu
            )
            if steps_taken > 50:
                raise RuntimeError(
                    "In MetData: _solve_settling_function" + " failed to converge"
                )
            ws[j] = params.physical.mu * Re / rho_a / d

        return ws

    def calculate_settling_speed_for_grain_class_array(self, params, grain_i, z):

        ws = np.empty((z.size, 1), dtype=np.float64)
        if params.grains.settling_speed.size > 0:   # given, constant in height
            ws[:, 0] = params.grains.settling_speed[grain_i]
            return ws

        rho_a = np.empty((z.size, 1), dtype=np.float64)
        rho_a = self.density_array(z)

        for iz, rho_az in enumerate(rho_a):

            d = params.grains.diameter[grain_i]
            rho_p = params.grains.density[grain_i]

            Re, steps_taken = self._solve_settling_function(
                d, params.physical.g, rho_p, rho_az, params.physical.mu
            )
            if steps_taken > 50:
                raise RuntimeError(
                    "In MetData: _solve_settling_function" + " failed to converge"
                )
            ws[iz, 0] = params.physical.mu * Re / rho_az / d

        return ws

    def calculate_settling_speed_for_grain_class_value(self, params, grain_i, z):

        if params.grains.settling_speed.size > 0:   # given, constant in height
            return params.grains.settling_speed[grain_i]

        rho_a = self.density_value(z)

        d = params.grains.diameter[grain_i]
        rho_p = params.grains.density[grain_i]

        Re, steps_taken = self._solve_settling_function(
            d, params.physical.g, rho_p, rho_a, params.physical.mu
        )
        if steps_taken > 50:
            raise RuntimeError(
                "In MetData: _solve_settling_function" + " failed to converge"
            )
        ws = params.physical.mu * Re / rho_a / d

        return ws


# pylint: disable=E1101
MetData_type = MetData.class_type.instance_type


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

    if indx not in met_dataset.index:
        raise ValueError(f"index must be in met_dataset")

    d = met_dataset.iloc[indx]
    return _set_profiles(MetData(), "repository", d["altitude"], d["wind_u"], d["wind_v"],
                         d["temperature"], d["pressure"], d["density"])

def read_wyoming_legacy_radiosonde(fname: str) -> MetData:
    if not os.path.exists(fname):
        raise FileExistsError(f"{fname} not found")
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
        raise FileExistsError(f"{fname} not found")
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

def netCDF_to_Met(met: MetData, netcdf_data: NetcdfMet) -> MetData:
    return _set_profiles(met, "netCDF", netcdf_data.altitude, netcdf_data.wind_U,
                         netcdf_data.wind_V, netcdf_data.temperature, netcdf_data.pressure,
                         netcdf_data.density)


def MetProfile_to_Met(met: MetData, profile: MetProfile) -> MetData:
    return _set_profiles(met, "netCDF", profile.altitude, profile.wind_U, profile.wind_V,
                         profile.temperature, profile.pressure, profile.density)


def _isobaric_dim(da: xr.DataArray) -> str:
    dims = [d for d in da.dims if d.startswith("isobaric")]
    if len(dims) != 1:
        raise ValueError(f"GFS variable {da.name} has no single isobaric dimension: {da.dims}")
    return dims[0]


def gfs_to_Met(met: MetData, gfs_data: xr.Dataset, latitude: float, longitude: float) -> MetData:
    """Met profile at (latitude, longitude) from a GFS isobaric subset (the
    NCSS query of interface._get_gfs_met): bilinear in latitude and
    longitude, geometric heights from the geopotential heights."""
    names = {"T": "Temperature_isobaric", "Z": "Geopotential_height_isobaric",
             "u": "u-component_of_wind_isobaric", "v": "v-component_of_wind_isobaric"}
    lon = longitude % 360.0 if float(gfs_data["longitude"].min()) >= 0.0 else longitude
    point = {}
    for key, name in names.items():
        da = gfs_data[name]
        for d in [d for d in da.dims if d not in ("latitude", "longitude") and not d.startswith("isobaric")]:
            da = da.isel({d: 0})                          # the one time asked for
        for c, x in (("latitude", latitude), ("longitude", lon)):
            da = da.isel({c: 0}) if da.sizes[c] == 1 else da.interp({c: x})
        point[key] = da
    lev = _isobaric_dim(point["T"])
    for key in ("Z", "u", "v"):
        if _isobaric_dim(point[key]) != lev:
            point[key] = point[key].rename({_isobaric_dim(point[key]): lev}).interp({lev: point["T"][lev]})
    p_units = str(point["T"][lev].attrs.get("units", "Pa"))
    pressure = (point["T"][lev].values * units.units(p_units)).to("Pa").magnitude
    z_units = str(gfs_data[names["Z"]].attrs.get("units", "m"))
    geopotential = (point["Z"].values * units.units(z_units)) * 9.80665 * units.units("m/s/s")
    altitude = metcalc.geopotential_to_height(geopotential).to("m").magnitude
    return _set_profiles(met, "GFS", altitude, point["u"].values, point["v"].values,
                         point["T"].values, pressure)


def gfs_archive_to_Met(met: MetData, gfs_data: pd.DataFrame):
    return _set_profiles(met, "GFS Archive", gfs_data.altitude.values, gfs_data.wind_U.values,
                         gfs_data.wind_V.values, gfs_data.temperature.values,
                         gfs_data.pressure.values)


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

