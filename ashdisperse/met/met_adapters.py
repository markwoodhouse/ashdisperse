# =========================================
#  met_adapters.py
# =========================================
import warnings
from typing import Optional

import metpy.calc as metcalc
import numpy as np
import xarray as xr


def _time_dim(da: xr.DataArray) -> Optional[str]:
    """The dimension of da that is a forecast time (a datetime coordinate,
    not a reference time), or None."""
    for d in da.dims:
        if (d in da.coords and np.issubdtype(da[d].dtype, np.datetime64)
                and not d.startswith("reftime")):
            return d
    return None


def _one_time_axis(ds: xr.Dataset, names) -> Optional[xr.Dataset]:
    """ds with the fields `names` on one time dimension named "time".

    THREDDS names the time axes of a subset time, time1, time2, ... as its
    collection has them, and the fields of one subset can be on different
    axes (while a new GFS run is being added to the Best dataset).  Each
    field's axis is renamed "time"; fields on different axes are joined on
    the times they all have.  None if a field has no time dimension.
    """
    fields = [n for n in names if n in ds.data_vars]
    dims = {n: _time_dim(ds[n]) for n in fields}
    if not fields or None in dims.values():
        return None
    if set(dims.values()) == {"time"}:
        return ds
    old = set(dims.values())
    rest = ds.drop_vars([v for v in ds.variables
                         if v in fields or v == "time" or set(ds[v].dims) & old])
    parts = []
    for n in fields:
        da = ds[n].drop_vars([c for c in ds[n].coords if c == "time"
                              and dims[n] != "time"])
        parts.append(da.rename({dims[n]: "time"}) if dims[n] != "time" else da)
    out = xr.merge([rest, *parts], join="inner", compat="override",
                   combine_attrs="override")
    if out.sizes.get("time", 0) == 0:
        raise ValueError("the GFS fields have no forecast time in common "
                         f"(time axes {sorted(old)})")
    out.attrs = dict(ds.attrs)
    return out


# ----------------------------------------
# Base adapter
# ----------------------------------------
class BaseAdapter:
    """Base class for all dataset adapters."""
    _kind = "base"

    @staticmethod
    def detect(ds: xr.Dataset) -> bool:
        raise NotImplementedError

    @staticmethod
    def relabel(ds: xr.Dataset) -> xr.Dataset:
        raise NotImplementedError

    @staticmethod
    def enrich(ds: xr.Dataset) -> xr.Dataset:
        return ds


# ----------------------------------------
# ERA5 Adapter
# ----------------------------------------
class ERA5_Adapter(BaseAdapter):
    _kind = "ERA5"

    @staticmethod
    def detect(ds: xr.Dataset) -> bool:
        # the CDS's netCDF (z, pressure_level; "level" in its older files)
        return (("z" in ds.data_vars or "geopotential" in ds.data_vars)
                and ("pressure_level" in ds.coords or "level" in ds.coords))

    @staticmethod
    def relabel(ds: xr.Dataset) -> xr.Dataset:
        rename_map = {
            "geopotential": "geopotential",
            "t": "temperature",
            "u": "wind_u",
            "v": "wind_v",
            "r": "rel_humidity",
            "level": "pressure_level",
        }
        renamed = ds.rename({k: v for k, v in rename_map.items() if k in ds})
        for old, new in rename_map.items():
            if old in ds.data_vars:
                renamed[new].attrs.update(ds[old].attrs)
        return renamed

    @staticmethod
    def enrich(ds: xr.Dataset) -> xr.Dataset:
        if "geopotential" in ds and "geopotential_height" not in ds:
            units = ds["geopotential"].attrs.get("units", "").lower()
            if "m2" in units or "m**2" in units:
                # in double precision: ERA5 stores geopotential as float32,
                # and MetPy keeps the input's precision (heights 6e-8, a few
                # mm, out; the Fortran code converts in double)
                z = metcalc.geopotential_to_height(ds["geopotential"].astype("float64"))
                z.attrs.update({"units": "m", "long_name": "geopotential_height"})
                ds["geopotential_height"] = z
        # if "density" not in ds:
        #     ds['mix_ratio'] = ds.apply(lambda row: metcalc.mixing_ratio_from_relative_humidity(row['pressure_level'], row['temperature'], row['rel_humidity']), axis=1)
        #     ds['density'] = ds.apply(lambda row: metcalc.density(row['pressure_level'], row['t'], row['mix_ratio']), axis=1)
        return ds


# ----------------------------------------
# GFS Forecast Adapter
# ----------------------------------------
class GFS_Forecast_Adapter(BaseAdapter):
    _kind = "GFSForecast"

    @staticmethod
    def detect(ds: xr.Dataset) -> bool:
        # the THREDDS (netCDF-Java) names; not cfgrib's isobaricInhPa
        return "Temperature_isobaric" in ds.data_vars

    @staticmethod
    def relabel(ds: xr.Dataset) -> xr.Dataset:
        # --- Rename core variables ---
        rename_map = {
            "Temperature_isobaric": "temperature",
            "u-component_of_wind_isobaric": "wind_u",
            "v-component_of_wind_isobaric": "wind_v",
            "Relative_humidity_isobaric": "rel_humidity",
            "Geopotential_height_isobaric": "geopotential_height",
        }

        # --- Normalize coordinate names ---
        coord_map = {}
        one = _one_time_axis(ds, rename_map)
        if one is not None:
            ds = one
        elif "time" not in ds.coords:
            # rename time if it is not in the coords
            if "validtime2" in ds.coords:
                coord_map["validtime2"] = "time"
            elif "valid_time" in ds.coords:
                coord_map["valid_time"] = "time"
            elif "reftime" in ds.coords:
                # fallback if no forecast-valid time exists
                coord_map["reftime"] = "time"

        ds = ds.rename({**rename_map, **coord_map})

        # Remove redundant time-like variable if present
        if "validtime2Forecast" in ds:
            ds = ds.drop_vars("validtime2Forecast")

        # Preserve attributes from renamed vars
        for old, new in rename_map.items():
            if old in ds.data_vars:
                ds[new].attrs.update(ds[old].attrs)

        return ds

    @staticmethod
    def enrich(ds: xr.Dataset) -> xr.Dataset:
        if "geopotential_height" in ds and "geopotential" not in ds:
            g0 = 9.80665
            ds["geopotential"] = ds["geopotential_height"] * g0
            ds["geopotential"].attrs.update({
                "units": "m^2 s^-2",
                "long_name": "derived geopotential"
            })
        return ds


# ----------------------------------------
# GFS Archive Adapter (cfgrib names: GFSArchive downloads)
# ----------------------------------------
class GFS_Archive_Adapter(BaseAdapter):
    _kind = "GFSArchive"

    @staticmethod
    def detect(ds: xr.Dataset) -> bool:
        return "gh" in ds.data_vars and "isobaricInhPa" in ds.coords

    @staticmethod
    def relabel(ds: xr.Dataset) -> xr.Dataset:
        rename_map = {
            "t": "temperature",
            "u": "wind_u",
            "v": "wind_v",
            "r": "rel_humidity",
            "gh": "geopotential_height",
            "isobaricInhPa": "pressure_level",
        }
        return ds.rename({k: v for k, v in rename_map.items() if k in ds.variables})

    @staticmethod
    def enrich(ds: xr.Dataset) -> xr.Dataset:
        # geopotential height (gpm) to geopotential, from which MetDataset
        # derives the geometric height (as for the THREDDS GFS)
        return GFS_Forecast_Adapter.enrich(ds)


# ----------------------------------------
# Adapter registry
# ----------------------------------------


def get_adapter(dataset: xr.Dataset, kind: Optional[str] = None) -> type:
    """Return an adapter class for a given dataset type or structure."""

    # Build dynamic registry of available adapters
    ADAPTERS = {cls._kind: cls for cls in BaseAdapter.__subclasses__()}

    # ---- Case 1: Explicit kind provided ----
    if kind is not None:
        if kind in ADAPTERS:
            return ADAPTERS[kind]
        else:
            warnings.warn(
                f"No adapter registered for dataset type '{kind}'. "
                "Attempting automatic detection instead.",
                UserWarning,
            )

    # ---- Case 2: Automatic detection fallback ----
    for adapter_cls in ADAPTERS.values():
        try:
            if adapter_cls.detect(dataset):
                return adapter_cls
        except Exception as e:
            warnings.warn(f"Adapter {adapter_cls.__name__} failed detection: {e}")

    # ---- Case 3: No match ----
    raise ValueError("❌ No suitable adapter found for this dataset.")



