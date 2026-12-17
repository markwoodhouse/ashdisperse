"""Samples of the met data in a folder of monthly files, for ensembles and
climatologies."""
from __future__ import annotations

import os
import pathlib
import re
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from typing import Literal, Optional

import matplotlib.pyplot as plt
import matplotlib.typing as mplType
import numpy as np
import pandas as pd
import xarray as xr

from ..utilities import nice_round_down, nice_round_up
from ..warn import warn
from .met_netcdf import NetcdfMet, dataset_lon

_ENSEMBLE_TYPES = Literal["randomize", "sequential"]


class MetRepo:
    """The met data at a point in a folder of monthly netCDF files.

    The files are named ``YYYYMM.nc``, with the fields on pressure levels
    over time, latitude and longitude (ERA5 downloads, say). Files whose
    grid does not hold the point are left out, with a warning.

    ``years``, ``months``, ``days`` and ``hours`` (UTC) are lists that
    restrict the times used; an empty list, the default, is no restriction.
    ``seasons`` is a list of ``{"name": ..., "months": [...]}``, which label
    the times in a ``season`` column.

    :param dirc: the folder
    :param lat: latitude of the point (degrees)
    :param lon: longitude of the point (degrees, -180 to 180 or 0 to 360)
    :raises RuntimeError: if dirc is not a folder
    """

    def __init__(self, dirc: str, lat: float, lon: float):
        if not os.path.isdir(dirc):
            raise RuntimeError(f"{dirc} is not a directory or not found")

        self._dirc = dirc
        self._lat = lat
        self._lon = lon
        self._files = sorted(f.name for f in pathlib.Path(dirc).iterdir()
                             if re.fullmatch(r"[0-9]{6}\.nc", f.name))
        self._steps: dict[str, Optional[np.ndarray]] = {}  # each file's times, once read

        self.years: list[int] = []
        self.months: list[int] = []
        self.days: list[int] = []
        self.hours: list[int] = []
        self.seasons: list[dict] = []

    @property
    def dirc(self):
        return self._dirc

    @property
    def latitude(self):
        return self._lat

    @property
    def longitude(self):
        return self._lon

    @property
    def years_available(self) -> set[int]:
        """The years that have files."""
        return {int(f[:4]) for f in self._files}

    @property
    def months_available(self) -> set[int]:
        """The months (1 to 12) that have files, in any year."""
        return {int(f[4:6]) for f in self._files}

    def add_season(self, name: str, months: Iterable[int]) -> None:
        """Add a season, of the given months (1 to 12)."""
        self.seasons = [*self.seasons, {"name": name, "months": sorted(months)}]

    @property
    def season_names(self) -> list[str]:
        return [s["name"] for s in self.seasons]

    def _season(self, month: int) -> str:
        names = [s["name"] for s in self.seasons if month in s["months"]]
        return " & ".join(names) if names else "other"

    def times(self) -> pd.DataFrame:
        """The time steps in the files, in order, that ``years``, ``months``,
        ``days`` and ``hours`` allow.

        :return: a row for each, with its ``file`` (path), ``time``,
            ``year``, ``month``, ``day``, ``hour`` and, if there are
            ``seasons``, ``season``
        :raises ValueError: if there are none
        """
        for name, wanted, available in (("years", self.years, self.years_available),
                                        ("months", self.months, self.months_available)):
            missing = sorted(set(wanted) - available)
            if missing:
                warn(f"{self._dirc} has no files for the {name} {missing}")

        files = [f for f in self._files if (not self.years or int(f[:4]) in self.years)
                 and (not self.months or int(f[4:6]) in self.months)]
        for f in files:
            if f not in self._steps:
                self._steps[f] = _file_times(os.path.join(self._dirc, f), self._lat, self._lon)
        outside = [f for f in files if self._steps[f] is None]
        if outside:
            warn(f"{len(outside)} of {len(files)} files in {self._dirc} do not hold the point "
                 f"({self._lat}, {self._lon}) and are left out: {', '.join(outside[:3])}"
                 f"{', ...' if len(outside) > 3 else ''}")

        rows = [(os.path.join(self._dirc, f), t) for f in files if self._steps[f] is not None
                for t in self._steps[f]]
        df = pd.DataFrame(rows, columns=["file", "time"])
        df["time"] = pd.to_datetime(df["time"])
        df = df.drop_duplicates("time").sort_values("time")
        for name in ("year", "month", "day", "hour"):
            df[name] = getattr(df["time"].dt, name).astype(int)
            wanted = getattr(self, name + "s")
            if wanted:
                df = df[df[name].isin(wanted)]
        if df.empty:
            raise ValueError(f"no time step in {self._dirc} for the point ({self._lat}, "
                             f"{self._lon}) and the years, months, days and hours set")
        if self.seasons:
            df["season"] = [self._season(m) for m in df["month"]]
        return df.reset_index(drop=True)

    def sample(self, N: int, method: _ENSEMBLE_TYPES = "randomize",
               seed: Optional[int | np.random.Generator] = None,
               replacement: bool = True) -> pd.DataFrame:
        """N time steps of ``times``, without reading their profiles.

        :param N: the number of time steps
        :param method: "randomize" draws them at random; "sequential" takes the
            first N
        :param seed: a seed (or numpy random generator), for the same sample
            each time. A larger N with the same seed adds to the sample.
        :param replacement: whether "randomize" can draw a time more than once
        :return: the rows of ``times``, numbered from 0
        :raises ValueError: if N is less than 1, or more than there are when
            none is repeated ("sequential", or ``replacement=False``)
        """
        times = self.times()
        if N < 1:
            raise ValueError(f"N must be at least 1, not {N}")
        if method not in ("randomize", "sequential"):
            raise ValueError(f"method must be 'randomize' or 'sequential', not {method!r}")
        if N > len(times) and not (method == "randomize" and replacement):
            raise ValueError(f"there are only {len(times)} time steps, not {N}")
        if method == "sequential":
            pick = np.arange(N)
        elif replacement:
            pick = np.random.default_rng(seed).integers(len(times), size=N)
        else:
            pick = np.random.default_rng(seed).permutation(len(times))[:N]
        return times.iloc[pick].reset_index(drop=True)

    def retrieve(self, N: int, method: _ENSEMBLE_TYPES = "randomize", processes: int = 1,
                 seed: Optional[int | np.random.Generator] = None,
                 replacement: bool = True) -> pd.DataFrame:
        """``sample``, with the profile at the point at each time.

        ``ashdisperse.met.load_met_from_repodf(df, k)`` gives the met data of
        row k, for ``ashdisperse.solve``.

        :param N: the number of time steps
        :param method: as for ``sample``
        :param processes: the number of processes that read the files. With
            more than one, a script needs ``if __name__ == "__main__":``.
        :param seed: as for ``sample``
        :param replacement: as for ``sample``
        :return: the sample, with the columns ``altitude`` (m, increasing),
            ``pressure`` (Pa), ``temperature`` (K), ``relative_humidity``
            (%), ``density`` (kg/m3), ``wind_u``, ``wind_v``, ``wind_speed``
            (m/s) and ``wind_direction`` (degrees, the direction that the
            wind blows to), each an array in every row
        """
        sample = self.sample(N, method=method, seed=seed, replacement=replacement)
        # each file is read once, for all of its times
        groups = [(file, self._lat, self._lon, list(g["time"].unique()))
                  for file, g in sample.groupby("file")]
        if processes > 1:
            with ProcessPoolExecutor(processes) as pool:
                parts = list(pool.map(_file_profiles, groups))
        else:
            parts = [_file_profiles(g) for g in groups]
        profiles = {time: p for part in parts for time, p in part.items()}
        return sample.join(pd.DataFrame([profiles[t] for t in sample["time"]]))


def _file_times(file: str, lat: float, lon: float) -> Optional[np.ndarray]:
    """The times in a met file, or None if its grid does not hold the point.
    Only the coordinates are read."""
    with xr.open_dataset(file, engine="netcdf4") as ds:
        lats, lons = ds["latitude"].values, ds["longitude"].values
        lon = dataset_lon(lons, lon)
        if not (lats.min() <= lat <= lats.max() and lons.min() <= lon <= lons.max()):
            return None
        return np.atleast_1d(ds["valid_time" if "valid_time" in ds.coords else "time"].values)


def _file_profiles(group) -> dict[pd.Timestamp, dict[str, np.ndarray]]:
    """The profiles of one file: {time: {column: values}}."""
    file, lat, lon, times = group
    met = NetcdfMet.load(file, quiet=True)
    out = {}
    for time in times:
        p = met.extract(lat, lon, time.to_pydatetime(), convention="to")
        up = np.argsort(p.altitude)
        out[time] = {
            "altitude": p.altitude[up],
            "pressure": p.pressure[up],
            "temperature": p.temperature[up],
            "relative_humidity": p.relhum[up],
            "density": p.density[up],
            "wind_u": p.wind_U[up],
            "wind_v": p.wind_V[up],
            "wind_speed": p.wind_speed[up],
            "wind_direction": p.wind_dir[up],
        }
    return out


def _add_windrose_to_ax(ax, data, spd_bins,
                        normed=True,
                        calm_limit=0.1,
                        cmap='viridis',
                        kind="bar",
                        opening=1.0,
                        blowto=True):
    import windrose as wr

    ax = wr.WindroseAxes.from_ax(ax=ax)
    wr.plot_windrose(data, ax=ax,
                     normed=normed,
                     calm_limit=calm_limit,
                     kind=kind,
                     cmap=cmap,
                     opening=opening,
                     bins=spd_bins,
                     blowto=blowto,
                     )
    return ax


def _get_spd_bins(max_speed: float, calm_limit: float=0.1, intervals: int=5) -> list[float]:
    spd_bins = [calm_limit]
    r = 1.0/intervals
    for k in range(1,intervals):
        spd_bins.append(nice_round_down(max_speed*r*k, 1))
    spd_bins.append(nice_round_up(max_speed, 1))

    spd_bins = list(dict.fromkeys(spd_bins))
    spd_bins = [s for s in spd_bins if s>=calm_limit]

    return spd_bins

def plot_windroses(data: MetRepo | pd.DataFrame, altitudes: list[float], 
                   N: int=1000, 
                   title: Optional[str]=None,
                   altitude_unit: Optional[str]='km',
                   row: Optional[str]='altitude',
                   col: Optional[int]=None,
                   col_order: Optional[list[str]]=None,
                   col_titles: Optional[list[str]]=None,
                   row_titles: Optional[list[str]]=None,
                   legend_share: Optional[str]='row',
                   freq_share: Optional[str]='col',
                   cmap: Optional[mplType.ColorType]='viridis',
                   include_all: bool=True,
                   method: _ENSEMBLE_TYPES='randomize', 
                   isblowto: bool=True,
                   processes=1,
                   seed: Optional[int]=None):
    """Wind roses at the given altitudes (m), of N times of a MetRepo or of
    the profiles that its ``retrieve`` gives.

    ``row`` and ``col`` are "altitude", another column of the data (such as
    "season"), or None. ``include_all`` adds a column of all the data, if
    there is a ``col``. This needs the windrose package: ``pip install
    "ashdisperse[windrose]"``.

    :return: the figure, and its axes as an array of rows and columns
    """
    try:
        import windrose  # noqa: F401  (registers the "windrose" projection)
    except ImportError as e:
        raise ImportError("plot_windroses needs the windrose package: "
                          'pip install "ashdisperse[windrose]"') from e

    if isinstance(data, MetRepo):
        dataset = data.retrieve(N, method=method, processes=processes, seed=seed)
    elif isinstance(data, pd.DataFrame):
        dataset = data.copy()
    else:
        raise ValueError('plot_windroses data should be either MetRepo or pandas.DataFrame')
    
    if altitude_unit not in ['km', 'm']:
        raise ValueError('altitude_unit must be either km or m')
    
    share_allowed = ['row', 'col', 'none']
    if legend_share not in share_allowed:
        raise ValueError(f"legend_share must be one of {share_allowed}; received {legend_share}")
    
    if freq_share not in share_allowed:
        raise ValueError(f"freq_share must be one of {share_allowed}; received {freq_share}")
    
    if row == col and row is not None:
        raise ValueError(f"row and col must be different, received row={row}, col={col}")
    
    if isinstance(cmap, str):
        cmap = plt.get_cmap(cmap)
    
    # without a row or col: one, of all the data, under an empty name
    include_all = include_all and col is not None
    row = '' if row is None else row
    col = '' if col is None else col

    df = pd.DataFrame(columns=('altitude','speed','direction'))
    for alt in altitudes:

        # the components are interpolated, as in the solver: a direction cannot
        # be, across north (359 and 1 degrees would give 180)
        u, v = (np.array([np.interp(alt, z, w) for z, w in zip(dataset['altitude'], dataset[c])])
                for c in ('wind_u', 'wind_v'))

        this_df = pd.DataFrame(columns=('altitude','speed','direction'))
        this_df['speed'] = np.hypot(u, v)
        this_df['direction'] = np.degrees(np.arctan2(u, v)) % 360.0   # blowing to
        this_df['altitude'] = alt
        for name in (row, col):
            if name == '':
                this_df[name] = ''
            elif name != 'altitude':
                this_df[name] = dataset[name].values

        if len(df)==0:
            df = this_df.copy()
        else:
            df = pd.concat([df, this_df], ignore_index=True)

    if include_all:
        df1 = df.copy()
        df1[col] = 'all'

        df = pd.concat([df,df1], ignore_index=True)

    row_values = df[row].unique()
    Nrows = len(row_values)
    col_values = df[col].unique() if col_order is None else col_order
    Ncols = len(col_values)

    max_speeds = df.groupby([row, col]).speed.max()

    fig, axs = plt.subplots(ncols=Ncols, nrows=Nrows, squeeze=False, subplot_kw={'projection':'windrose'})
    for i in range(Nrows):

        df_row = df.loc[df[row]==row_values[i]]

        if legend_share=='row':
            spd_bins = _get_spd_bins(max_speeds[row_values[i], :].max())
        
        for j in range(Ncols):
            df_row_col = df_row.loc[df_row[col]==col_values[j]]

            if legend_share=='col':
                spd_bins = _get_spd_bins(max_speeds[:, col_values[j]].max())

            if legend_share=='none':
                spd_bins = _get_spd_bins(max_speeds[row_values[i], col_values[j]].max())
            
            ax = _add_windrose_to_ax(axs[i,j], df_row_col, spd_bins[:-1],
                        normed=True,
                        calm_limit=0.1,
                        kind="bar",
                        cmap=cmap,
                        opening=1.0,
                        blowto=not isblowto)

            if legend_share=='row':
                if j==Ncols-1:
                    ax.set_legend(ncols=1, bbox_to_anchor=(1.15,0.25,0.1,0.5), title='Wind speed (m/s)')
                    for k, l in enumerate(ax.get_legend().texts):
                        lt = f"{spd_bins[k]}" + u'\u2014' + f"{spd_bins[k+1]}"
                        l.set_text(lt)
                else:
                    ax.legend().set_visible(False)

            ax.set_xticklabels([])

            if i==0:
                if col_titles is None:
                    c_title = f"{col_values[j]}"
                else:
                    c_title = col_titles[j]
                ax.annotate(c_title, xy=(0.5,1.02), 
                        xytext=(0,5), 
                        xycoords='axes fraction', 
                        textcoords='offset points', 
                        ha='center', 
                        va='baseline',
                        size='large')
                
        
        if row_titles is None:
            if row=='':
                r_title = ''
            elif row=='altitude':
                if altitude_unit=='km':
                    r_title = f"{row} = {row_values[i]/1e3} km"
                else:
                    r_title = f"{row} = {row_values[i]} m"
            else:
                r_title = f"{row}: {row_values[i]}"
        else:
            r_title = row_titles[i]
        axs[i,0].annotate(r_title, xy=(0,0.5), 
                    xytext=(-axs[i,0].yaxis.labelpad - 5,0), 
                    xycoords=axs[i,0].yaxis.label, 
                    textcoords='offset points', 
                    ha='right',
                    va='center',
                    size='large',
                    rotation=90)

    if freq_share=='row':
        for i in range(Nrows):
            max_wd_freq = 0 
            for ax in axs[i,:]:
                table = ax._info["table"]
                wd_freq = np.sum(table, axis=0)
                max_wd_freq = np.maximum(max_wd_freq, np.amax(wd_freq))

            freq_ticks = np.linspace(0,np.ceil(max_wd_freq/5)*5,6, dtype=int)
            freq_ticks = freq_ticks[1:]
            for ax in axs[i,:]:
                ax.set_rgrids(freq_ticks, freq_ticks)
                ax.set(rlabel_position=-90)
                ax.tick_params(axis='both', labelsize=8, pad=0)

    if freq_share=='col':
        for j in range(Ncols):
            max_wd_freq = 0 
            for ax in axs[:,j]:
                table = ax._info["table"]
                wd_freq = np.sum(table, axis=0)
                max_wd_freq = np.maximum(max_wd_freq, np.amax(wd_freq))

            freq_ticks = np.linspace(0,np.ceil(max_wd_freq/5)*5,6, dtype=int)
            freq_ticks = freq_ticks[1:]
            for ax in axs[:,j]:
                ax.set_rgrids(freq_ticks, freq_ticks)
                ax.set(rlabel_position=-90)
                ax.tick_params(axis='both', labelsize=8, pad=0)

    if freq_share=='none':
        for ax in axs.flatten():
            table = ax._info["table"]
            wd_freq = np.sum(table, axis=0)
            max_wd_freq = np.amax(wd_freq)

            freq_ticks = np.linspace(0,np.ceil(max_wd_freq/5)*5,6, dtype=int)
            freq_ticks = freq_ticks[1:]
            ax.set_rgrids(freq_ticks, freq_ticks)
            ax.set(rlabel_position=-90)
            ax.tick_params(axis='both', labelsize=8, pad=0)

    
    fig.subplots_adjust(right=0.8, wspace=0.1, hspace=0.1)
    if title is not None:
        fig.suptitle(title)

    return fig, axs



