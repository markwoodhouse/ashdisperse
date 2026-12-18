"""Results of an AshDisperse solve.

AshDisperseResult holds the Fourier coefficients of the ground concentration
(C0_FT) and of the concentration at the output heights (Cz_FT) of every grain
class, with the parameters of the solve, and gives the physical fields from
them:

- on each class's own grid: x, y, C0, Cz and SettlingFlux (read-only arrays,
  computed when first used);
- exactly, on any grid or at any points, for one class or summed over
  classes: field(), values_at();
- as maps and figures: plot(), plot_heights(), plot_isosurface(),
  plot_spectrum() (ashdisperse.core.plotting);
- for GIS: contours(), to_geopackage(), to_geotiff(), webmap() (ashdisperse.core.gis).

Quantities are "ash_load" (kg/m²), "settling_flux" (kg/m²/s),
"ground_conc" (kg/m³) and "conc" (kg/m³, at an output height z).
"""
from __future__ import annotations

import json
from functools import cached_property
from typing import Sequence

import numpy as np
import rioxarray  # noqa: F401  (registers the .rio accessor)
import xarray as xa
from numpy.typing import NDArray
from scipy.fft import irfft2

from ashdisperse.params.emission_params import EmissionParameters
from ashdisperse.params.grain_params import GrainParameters
from ashdisperse.params.met_params import MetParameters
from ashdisperse.params.model_params import ModelParameters
from ashdisperse.params.output_params import OutputParameters
from ashdisperse.params.params import (Parameters, copy_parameters,
                                       solver_from_dict)
from ashdisperse.params.physical_params import PhysicalParameters, set_Kappa_v
from ashdisperse.params.solver_params import SolverParameters, _solver_dict
from ashdisperse.params.source_params import SourceParameters
from ashdisperse.spectral import grid_freq
from ashdisperse.version import __version__
from ashdisperse.warn import warn

from ..mapping import latlon_to_utm_epsg
from . import fields as _fields
from . import gis as _gis
from . import plotting as _plotting

#: Written to result files: the source profile integrates to 1 over z/H.
#: Files without it predate the fix (see legacy_normalisation_factors).
SOURCE_NORMALISATION = "per unit z/H"


def legacy_normalisation_factors(lower, upper, profile, PlumeHeight):
    """Factor per grain class that corrects a result computed before the
    source profile was normalised per unit z/H.  The old profile integrated
    to (upper - lower)/H (Suzuki) or 1/H, with H in metres (uniform), so the
    concentrations, which are linear in the source, are corrected by
    H/(upper - lower) or H; 1 for a Suzuki profile over the whole plume."""
    lower = np.atleast_1d(np.asarray(lower, dtype=np.float64))
    upper = np.atleast_1d(np.asarray(upper, dtype=np.float64))
    profile = np.atleast_1d(np.asarray(profile))
    H = float(PlumeHeight)
    return np.where(profile == 0, H / (upper - lower), H)


def _readonly(a: NDArray) -> NDArray:
    a.setflags(write=False)
    return a


Grain = int | Sequence[int] | None


class AshDisperseResult:
    """Results of an AshDisperse solve (see the module docstring)."""

    def __init__(
            self,
            params: Parameters,
            C0_FT: NDArray[np.complex128],
            Cz_FT: NDArray[np.complex128],
            unconverged: NDArray[np.bool_] | None = None,
        ) -> None:
        """
        Parameters
        ----------
        params : Parameters
            Parameters of the solve (copied).
        C0_FT : ndarray, complex, [ky, kx, grain]
            Fourier coefficients of the ground concentration (rfft half plane).
        Cz_FT : ndarray, complex, [ky, kx, z, grain]
            Fourier coefficients of the concentration at the output heights.
        unconverged : ndarray of bool, [ky, kx, grain], optional
            Modes whose vertical solve did not converge to the solver
            tolerance at the largest Chebyshev size; None if not known
            (results saved by an older version).
        """
        self.params = copy_parameters(params)
        self.C0_FT = C0_FT
        self.Cz_FT = Cz_FT
        if unconverged is not None:
            unconverged = np.asarray(unconverged, dtype=np.bool_)
            if unconverged.shape != C0_FT.shape:
                raise ValueError(
                    f"unconverged mask has shape {unconverged.shape}, expected {C0_FT.shape}"
                )
        self.unconverged = unconverged
        #: the smallest total load (kg/m²) that the grids are known to resolve
        #: the contour of: resolve_load's min_load; None if not known
        self.resolved_load: float | None = None
        #: the angle (degrees clockwise) from true north to grid north by which
        #: the solve turned the winds; 0 for files of versions that did not
        self.grid_north: float = 0.0

    # ------------------------------------------------------------------
    # solve status and geometry

    @property
    def unconverged_modes(self) -> NDArray[np.int64] | None:
        """Number of Fourier modes per grain class whose vertical solve did
        not converge at the largest Chebyshev size (None if not known)."""
        if self.unconverged is None:
            return None
        return self.unconverged.sum(axis=(0, 1)).astype(np.int64)

    @property
    def converged(self) -> bool | None:
        """True if every vertical solve converged to the solver tolerance,
        False if any did not, None if not known (e.g. results saved by an
        older version).  See unconverged_modes and unconverged."""
        if self.unconverged is None:
            return None
        return not bool(self.unconverged.any())

    @property
    def grain_classes(self) -> int:
        """Number of grain classes."""
        return self.params.grains.bins

    @property
    def altitudes(self) -> NDArray[np.float64]:
        """The output heights (m) of Cz and the quantity "conc"; empty if the
        parameters have none ([output])."""
        return np.asarray(self.params.output.altitudes)

    @cached_property
    def crs(self) -> int:
        """EPSG code of the UTM zone the fields are given in
        (params.source.utmcode, or the zone of the vent if that is unset)."""
        code = int(self.params.source.utmcode)
        if code <= 0:
            code = latlon_to_utm_epsg(self.params.source.latitude, self.params.source.longitude)
        return code

    @cached_property
    def vent_xy(self) -> tuple[float, float]:
        """Easting and northing (m) of the vent in crs."""
        from pyproj import Transformer

        tr = Transformer.from_crs("EPSG:4326", f"EPSG:{self.crs}", always_xy=True)
        e, n = tr.transform(self.params.source.longitude, self.params.source.latitude)
        return float(e), float(n)

    # ------------------------------------------------------------------
    # fields on each class's own grid (read-only; computed when first used)

    def _dimless(self, C_FT: NDArray[np.complex128]) -> NDArray[np.float64]:
        Nx = self.params.solver.Nx
        Ny = self.params.solver.Ny
        d = (2 * np.pi / Nx) * (2 * np.pi / Ny)
        return irfft2(C_FT, s=(Ny, Nx), axes=(0, 1)) / d

    @cached_property
    def x(self) -> NDArray[np.float64]:
        """x (m east of the vent) of each class's grid, [x, grain]."""
        xd, _ = grid_freq(self.params.solver.Nx)
        m = self.params.model
        return _readonly(xd[:, None] * (np.asarray(m.xScale) * np.asarray(m.Lx) / np.pi)[None, :])

    @cached_property
    def y(self) -> NDArray[np.float64]:
        """y (m north of the vent) of each class's grid, [y, grain]."""
        yd, _ = grid_freq(self.params.solver.Ny)
        m = self.params.model
        return _readonly(yd[:, None] * (np.asarray(m.yScale) * np.asarray(m.Ly) / np.pi)[None, :])

    @cached_property
    def C0(self) -> NDArray[np.float64]:
        """Ground-level concentration (kg/m³) on each class's grid, [y, x, grain]."""
        return _readonly(self._dimless(self.C0_FT) * np.asarray(self.params.model.cScale))

    @cached_property
    def Cz(self) -> NDArray[np.float64]:
        """Concentration (kg/m³) at the output heights on each class's grid,
        [y, x, z, grain]."""
        return _readonly(self._dimless(self.Cz_FT) * np.asarray(self.params.model.cScale))

    @cached_property
    def SettlingFlux(self) -> NDArray[np.float64]:
        """Settling flux to the ground (kg/m²/s) on each class's grid, [y, x, grain]."""
        return _readonly(self.C0 * np.asarray(self.params.met.Ws_scale))

    # ------------------------------------------------------------------
    # derived results

    def _like_this(self, other: AshDisperseResult, scale: float | None = 1.0) -> AshDisperseResult:
        """other, this result with its load scaled (None: not by one factor),
        resolved for the same contour, on the same grid north."""
        if self.resolved_load is not None and scale is not None:
            other.resolved_load = self.resolved_load * scale
        other.grid_north = self.grid_north
        return other

    def change_MER(self, MER: float) -> AshDisperseResult:
        """A new result with mass eruption rate MER (kg/s, > 0); the
        fields scale with it."""
        if MER <= 0:
            raise ValueError(f"MER must be positive, received {MER}")
        params = copy_parameters(self.params)
        params.source.MER = MER
        params.model.from_params(params, params.model.xScale, params.model.yScale)
        return self._like_this(type(self)(params, self.C0_FT, self.Cz_FT, self.unconverged),
                                 MER / self.params.source.MER)

    def change_duration(self, duration: float) -> AshDisperseResult:
        """A new result with eruption duration (s, > 0); the ash load
        scales with it, the concentrations and fluxes do not."""
        if duration <= 0:
            raise ValueError(f"duration must be positive, received {duration}")
        params = copy_parameters(self.params)
        params.source.duration = duration
        return self._like_this(type(self)(params, self.C0_FT, self.Cz_FT, self.unconverged),
                                 duration / self.params.source.duration)

    def change_grain_proportions(self, props: Sequence[float]) -> AshDisperseResult:
        """A new result with the given proportion (in [0, 1]) of the
        erupted mass in each grain class."""
        if len(props) != self.params.grains.bins:
            raise ValueError(f"props must have one value per grain class ({self.params.grains.bins})")
        params = copy_parameters(self.params)
        for j, p in enumerate(props):
            if p < 0 or p > 1:
                raise ValueError(f"proportion must be in [0, 1], received {p}")
            params.grains.proportion[j] = np.float64(p)
        params.model.from_params(params, params.model.xScale, params.model.yScale)
        return self._like_this(type(self)(params, self.C0_FT, self.Cz_FT, self.unconverged), None)

    def resample(self, Nx_log2: int, Ny_log2: int) -> AshDisperseResult:
        """A new result on a finer (or the same) 2^Nx_log2 x 2^Ny_log2 grid
        holding the same Fourier series, zero-padded.  The Nyquist modes of
        the old grid, cosines there, become the pair of modes (rows +-Ny/2)
        or the interior mode (column Nx/2) with the same values everywhere.
        field() evaluates the series anywhere without this."""
        Nx_old, Ny_old = self.params.solver.Nx, self.params.solver.Ny
        Nx, Ny = 2**Nx_log2, 2**Ny_log2
        if Nx < Nx_old or Ny < Ny_old:
            raise ValueError(f"resample refines only: {Nx_old} x {Ny_old} to {Nx} x {Ny}")
        hx, hy = Nx_old // 2, Ny_old // 2

        def pad(a, flags=False):
            out = np.zeros((Ny, Nx // 2 + 1) + a.shape[2:], dtype=a.dtype)
            out[:hy, :hx + 1] = a[:hy]
            out[Ny - hy + 1:, :hx + 1] = a[hy + 1:]
            if Ny > Ny_old:          # cos(hy y) = (e^{i hy y} + e^{-i hy y}) / 2
                half = a[hy] if flags else a[hy] / 2
                out[hy, :hx + 1] = half
                out[Ny - hy, :hx + 1] = half
            else:
                out[hy, :hx + 1] = a[hy]
            if Nx > Nx_old:          # Re(g) cos(hx x) as an interior mode
                col = out[:, hx].copy()
                neg = col[(-np.arange(Ny)) % Ny]
                out[:, hx] = (col | neg) if flags else (col + np.conj(neg)) / 4
            return out

        params = copy_parameters(self.params)
        params.solver.Nx_log2 = Nx_log2
        params.solver.Ny_log2 = Ny_log2
        unconverged = None if self.unconverged is None else pad(self.unconverged, flags=True)
        return self._like_this(type(self)(params, pad(self.C0_FT), pad(self.Cz_FT), unconverged))

    # ------------------------------------------------------------------
    # exact fields

    def field(
        self,
        quantity: str = "ash_load",
        grain: Grain = None,
        z: float | None = None,
        resolution: float | None = None,
        extent: tuple[float, float, float, float] | None = None,
        threshold: float | None = None,
    ) -> xa.DataArray:
        """A physical field on a regular grid, evaluated exactly from the
        Fourier series of each grain class and summed over the classes.

        Parameters
        ----------
        quantity : "ash_load" (kg/m²), "settling_flux" (kg/m²/s),
            "ground_conc" (kg/m³) or "conc" (kg/m³, needs z)
        grain : None (sum over all classes), a class index or a list of them
        z : output height (m) for "conc" (one of result.altitudes)
        resolution : grid spacing (m); default the finest grid spacing of the
            classes, refined to at least 512 and coarsened to at most 2048
            points across the larger side of the extent
        extent : (xmin, xmax, ymin, ymax), m from the vent (as everywhere
            else; before 0.10.0 it was (xmin, ymin, xmax, ymax)); default the box
            where the field may reach threshold, within the area of interest
            ([solver] interest_extent or interest_radius) if there is one
        threshold : value bounding the default extent; default 1e-4 of the
            peak

        Returns
        -------
        xarray.DataArray, dims (y, x): UTM easting and northing (m) in
        result.crs (set with rioxarray), y increasing; attrs give the units,
        grain classes, resolution and vent position.  Values below threshold
        are kept, not masked.
        """
        return _fields.field(self, quantity, grain, z, resolution, extent, threshold)

    def values_at(
        self,
        latlon,
        quantity: str = "ash_load",
        grain: Grain = None,
        z: float | None = None,
        by_grain: bool = False,
    ):
        """Exact values of a quantity at points.

        latlon is (latitude, longitude) or a list of them.  Returns the sum
        over the selected classes (a float for one point, an array for a
        list), or with by_grain=True one value per class (an array [class],
        or [point, class]).  Points outside a class's domain get 0.
        """
        return _fields.values_at(self, latlon, quantity, grain, z, by_grain)

    # ------------------------------------------------------------------
    # figures (ashdisperse.core.plotting)

    def plot(self, quantity: str = "ash_load", grain: Grain = None, z: float | None = None, **kwargs):
        """Map of a quantity as filled contours: (fig, ax, cbar).

        Keywords: levels (contour levels; default 1-9 per decade from vmin
        to vmax; or a dict of names, {"Disturbing": 1.4, ...}, for a legend
        in place of the colour bar: cbar is then None), vmin (default
        vmax/1000, or vmax/20 linear), vmax (default the peak rounded up),
        logscale (True), cmap ("viridis_r"), alpha (1, or 0.7 over map
        tiles), scalebar and north_arrow (default: with map tiles),
        resolution and extent (as field), ax (draw into these axes),
        colorbar (True), title, show (True: call plt.show), save (file
        name), dpi (200); and, as for ashdisperse.plot_map, background
        ("land"), land, overlays, places, bounds and axes ("km").
        basemap=True is background="topo" (OpenTopoMap; needs a network).
        """
        return _plotting.plot_map(self, quantity, grain, z, **kwargs)

    def plot_heights(self, grain: Grain = None, **kwargs):
        """Concentration maps at the output heights, one panel each, on
        common levels: (fig, axes, cbar).

        Keywords: heights (default every output height, top first), levels,
        vmin, vmax, logscale, cmap, resolution, ncols, show, save, dpi (as
        plot).
        """
        return _plotting.plot_heights(self, grain, **kwargs)

    def plot_isosurface(self, grain: int, conc: float, **kwargs):
        """3-D surface where the concentration of a grain class is conc
        (kg/m³), from its own grid and output heights: (fig, ax).
        Keywords: cmap, show, save, dpi."""
        return _plotting.plot_isosurface(self, grain, conc, **kwargs)

    def plot_spectrum(self, grain: int, **kwargs):
        """|C0| of a grain class over its Fourier modes, relative to the
        mean mode: (fig, ax, cbar).  Keywords: vmin (1e-12), cmap, show,
        save, dpi."""
        return _plotting.plot_spectrum(self, grain, **kwargs)

    # ------------------------------------------------------------------
    # GIS (ashdisperse.core.gis)

    def contours(self, levels: Sequence[float], quantity: str = "ash_load", grain: Grain = None,
                 z: float | None = None, resolution: float | None = None, extent=None, crs=None):
        """Filled contours as a GeoDataFrame: one row per band
        [lower, upper) of levels (the last band unbounded above), with
        (multi)polygons and their holes, in result.crs or crs."""
        return _gis.contours(self, levels, quantity, grain, z, resolution, extent, crs)

    def to_geotiff(self, filename: str, quantity: str = "ash_load", grain: Grain = None,
                   z: float | None = None, resolution: float | None = None, extent=None,
                   threshold: float | None = None, nodata: float = np.nan, crs=None,
                   compress: str = "LZW", levels=None, cmap=None) -> str:
        """Write a quantity to a GeoTIFF (north-up, in result.crs, or
        reprojected bilinearly to crs).  Values below threshold, if given,
        are nodata.  With levels (a list, or a dict of names), their colours
        in plot() are written to a .qml file of the same name, which QGIS
        uses.  Returns filename."""
        return _gis.to_geotiff(self, filename, quantity, grain, z, resolution, extent, threshold,
                               nodata, crs, compress, levels, cmap)

    def to_geopackage(self, filename: str, levels=None, quantity: str = "ash_load", grain: Grain = None,
                      z: float | None = None, resolution: float | None = None, extent=None, crs=None,
                      cmap=None) -> str:
        """Write filled contours, and the vent, to a GeoPackage that QGIS
        opens in the colours of plot(levels=...).  levels: a list, or a dict
        of names; default the decades below the peak.  Returns filename."""
        return _gis.to_geopackage(self, filename, levels, quantity, grain, z, resolution, extent, crs, cmap)

    def webmap(self, filename: str | None = None, quantity: str = "ash_load", grain=None, **kwargs):
        """A folium web map of filled contours: grain None (the total), a
        class index or list (their sum) or "each" (one layer per class).
        Keywords: levels, cmap, opacity, resolution.  Saved as HTML if
        filename is given; returns the folium.Map."""
        return _gis.webmap(self, filename, quantity, grain, **kwargs)

    # ------------------------------------------------------------------
    # files

    @classmethod
    def from_netcdf(cls, filename: str) -> AshDisperseResult:
        """
        Create an :class:`AshDisperseResult` from a NetCDF file.

        This classmethod loads a NetCDF dataset, reconstructs the full set of model
        parameters (solver, grains, source, emission, physical, meteorology, output,
        and model parameters), and returns a new result object populated with the
        spectral fields `C0_FT` and `Cz_FT`.

        The method attempts to handle both scalar and array encodings for several
        parameter groups (e.g., grains, emission, model), choosing between
        ``from_values`` and ``from_lists`` depending on the underlying type.

        Parameters
        ----------
        filename : str
            Path to the NetCDF file containing AshDisperse output. This file is
            expected to include fields such as ``version``, solver domain and grid
            settings, grain properties (diameter, density, proportion), source
            parameters, emission profile parameters, physical constants, meteorology,
            output scheduling, model scaling parameters, and the real/imaginary parts
            of the spectral fields:
            ``C0_FT_r``, ``C0_FT_i``, ``Cz_FT_r``, and ``Cz_FT_i``.

        Returns
        -------
        Self
            A new instance of :class:`AshDisperseResult` initialized from the
            contents of the NetCDF file.

        Raises
        ------
        FileNotFoundError
            If ``filename`` does not exist.
        OSError
            If the file cannot be opened or read as a NetCDF dataset.
        KeyError
            If required variables are missing from the dataset (e.g., grid settings,
            grain properties, spectral components).
        ValueError
            If variable shapes or dtypes are incompatible with the expected parameter
            constructors (e.g., mismatched array lengths across diameter/density/
            proportion or emission profiles).

        Warnings
        --------
        UserWarning
            If the dataset version (``da.version``) differs from the current library
            version (``__version__``). The method continues but warns about possible
            incompatibilities.

        Notes
        -----
        - Grain parameters:
          Switches between ``GrainParameters.from_values`` and
          ``GrainParameters.from_lists`` depending on whether ``da.diameter`` is
          loaded as a scalar (``np.float64``) or an array-like.
        - Emission parameters:
          Similarly selects ``EmissionParameters.from_values`` vs ``from_lists``
          based on the type of ``da.emission_lower``.
        - Model parameters:
          Chooses ``ModelParameters.from_values`` vs ``from_lists`` using the type
          of ``da.SettlingScale``.
        - Spectral fields:
          The complex arrays are reconstructed from their real and imaginary parts as
          ``C0_FT = C0_FT_r + 1j * C0_FT_i`` and ``Cz_FT = Cz_FT_r + 1j * Cz_FT_i``.

        Examples
        --------
        >>> result = AshDisperseResult.from_netcdf("outputs/ashdisperse_run.nc")
        >>> result.params.solver.Nx_log2, result.params.solver.Ny_log2
        (10, 10)
        >>> result.C0_FT.shape, result.Cz_FT.shape
        ((256, 256), (256, 256))
        """
        da = xa.load_dataset(filename)

        # files of the Fortran code have the format of this version
        if da.version != __version__ and not str(da.version).startswith("fortran-"):
            warn(f"Loading AshDisperse results from version {da.version}. Current version is "
                 f"{__version__}: there may be incompatibilities.")

        if da.attrs.get("source_normalisation") != SOURCE_NORMALISATION:
            factors = legacy_normalisation_factors(
                da.emission_lower, da.emission_upper, da.emission_profile, da.PlumeHeight
            )
            if np.any(np.abs(factors - 1.0) > 1e-12):
                warn(
                    f"{filename} was computed before the source profile was "
                    "normalised per unit z/H: for emission profiles with lower > 0, "
                    "upper < PlumeHeight or a uniform profile its concentrations are "
                    "too small.  Multiply grain class j by "
                    f"{np.array2string(factors, precision=6)}[j] to correct "
                    "(legacy_normalisation_factors)."
                )

        p = Parameters()
        if "solver" in da.attrs:
            # files that do not say how they were solved are from before the
            # banded solver: by collocation
            p.solver = solver_from_dict({"banded": False, **json.loads(da.attrs["solver"])})
        else:
            # files written before the full [solver] section was saved: only
            # the domain, resolution and tolerance were recorded
            warn(
                f"{filename} records only the solver's domain, resolution and "
                "epsilon; its other solver settings (fft_tol, met_fit_tol, "
                "element_factor, ...) are unknown and shown as the defaults."
            )
            p.solver = SolverParameters(
                domX=da.domX,
                domY=da.domY,
                minN_log2=da.minN_log2,
                maxN_log2=da.maxN_log2,
                Nx_log2=da.Nx_log2,
                Ny_log2=da.Ny_log2,
                epsilon=da.epsilon,
                banded=False,
            )
        p.grains = GrainParameters()
        # TODO: do this properly
        if isinstance(da.diameter, np.float64):
            p.grains.from_values(da.diameter, da.density, da.proportion)
        else:
            p.grains.from_lists(da.diameter, da.density, da.proportion)
        if "settling_speed" in da.attrs:
            p.grains.set_settling_speed(np.atleast_1d(np.asarray(da.settling_speed, dtype=np.float64)))

        p.source = SourceParameters(
            latitude=da.latitude,
            longitude=da.longitude,
            utmcode=da.utmcode,
            radius=da.radius,
            PlumeHeight=da.PlumeHeight,
            MER=da.MER,
            duration=da.duration,
            name=da.name,
        )

        p.emission = EmissionParameters()
        # TODO: do this properly
        if isinstance(da.emission_lower, np.float64):
            p.emission.from_values(da.emission_lower,
                da.emission_upper,
                da.emission_profile,
                da.Suzuki_k)
        else:
            p.emission.from_lists(
                da.emission_lower,
                da.emission_upper, 
                da.emission_profile, 
                da.Suzuki_k)

        p.physical = PhysicalParameters(Kappa_h=da.Kappa_h, g=da.g, mu=da.mu)
        Kv = np.atleast_1d(np.asarray(da.Kappa_v, dtype=np.float64))
        Kz = (np.atleast_1d(np.asarray(da.Kappa_v_z, dtype=np.float64))
              if "Kappa_v_z" in da.attrs else None)
        set_Kappa_v(p.physical, Kv, Kz)
        model = str(da.attrs.get("Kappa_v_model", "none"))
        if model != "none":
            p.physical.set_Kappa_v_model(
                model, float(da.blh), float(da.u_star),
                float(da.heat_flux), float(da.mixing_length),
            )
            if "Kappa_v_model_z" in da.attrs:
                p.physical.set_Kappa_v_model_table(
                    np.atleast_1d(np.asarray(da.Kappa_v_model_z, dtype=np.float64)),
                    np.atleast_1d(np.asarray(da.Kappa_v_model_values, dtype=np.float64)),
                )

        p.met = MetParameters(da.U_scale, np.atleast_1d(da.Ws_scale))

        # the heights of the file's own fields: in older files they can go
        # past stop, and are the ground for any start = stop
        if "z" in da.coords:
            p.output = OutputParameters(start=float(da.z.values[0]), stop=float(da.z.values[-1]),
                                        step=da.step)
        else:
            p.output = OutputParameters()

        p.model = ModelParameters()
        if isinstance(da.SettlingScale, np.float64):
            p.model.from_values(
                da.SettlingScale,
                da.Velocity_ratio,
                da.xScale,
                da.yScale,
                da.Lx,
                da.Ly,
                da.cScale,
                da.QScale,
                da.Peclet_number,
                da.Diffusion_ratio,
                da.sigma_hat,
                da.sigma_hat_scale,
            )
        else:
            p.model.from_lists(
                da.SettlingScale,
                da.Velocity_ratio,
                da.xScale,
                da.yScale,
                da.Lx,
                da.Ly,
                da.cScale,
                da.QScale,
                da.Peclet_number,
                da.Diffusion_ratio,
                da.sigma_hat,
                da.sigma_hat_scale,
            )
        if "emission_cut" in da.attrs:
            p.model.set_emission_cut(np.atleast_1d(np.asarray(da.emission_cut, dtype=np.float64)))
        if "emission_gaps" in da.attrs:
            # flattened (class, gap, (bottom, top))
            p.model.set_emission_gaps(np.atleast_1d(np.asarray(da.emission_gaps, dtype=np.float64))
                                      .reshape(p.grains.bins, -1, 2))

        C0_FT = da.C0_FT_r.values + 1j*da.C0_FT_i.values
        if "z" in da.coords:
            Cz_FT = da.Cz_FT_r.values + 1j*da.Cz_FT_i.values
        else:
            Cz_FT = np.zeros((*C0_FT.shape[:2], 0, C0_FT.shape[2]), dtype=np.complex128)
        unconverged = None
        if "unconverged" in da:
            unconverged = da.unconverged.values.astype(np.bool_)

        result = cls(p, C0_FT, Cz_FT, unconverged)
        if "resolved_load" in da.attrs:
            result.resolved_load = float(da.resolved_load)
        result.grid_north = float(da.attrs.get("grid_north", 0.0))
        return result

    
    def to_netcdf(
            self, 
            filename: str = "AshDisperse.nc", 
            compress: bool = True, 
            complevel: int = 5) -> None:
        """
        Save the current :class:`AshDisperseResult` to a NetCDF file.

        This method writes the complex spectral fields and all associated model
        parameters to a NetCDF file using the ``h5netcdf`` engine. Complex arrays
        are stored as separate real and imaginary components.

        Parameters
        ----------
        filename : str, optional
            Output file path. If the file exists, it will be overwritten.
            Default is ``"AshDisperse.nc"``.
        compress : bool, optional
            Whether to apply zlib compression to data variables. Default is ``True``.
        complevel : int, optional
            Compression level passed to zlib (typically in the range 0-9).
            Ignored if ``compress=False``. Default is ``5``.

        Returns
        -------
        None

        Raises
        ------
        PermissionError
            If the file cannot be created or overwritten due to insufficient
            permissions or the path is not writable.
        OSError
            If there is a low-level I/O or HDF5/NetCDF issue while writing.
        ValueError
            If an invalid ``complevel`` is provided (e.g., out of the supported
            range for the underlying zlib implementation) or if array shapes are
            inconsistent with the declared dimensions.

        Notes
        -----
        **Data variables** (stored as float arrays):

        - ``C0_FT_r``: Real part of ``C0_FT`` with dims ``("ky", "kx", "grains")``  
        - ``C0_FT_i``: Imag part of ``C0_FT`` with dims ``("ky", "kx", "grains")``  
        - ``Cz_FT_r``: Real part of ``Cz_FT`` with dims ``("ky", "kx", "z", "grains")``  
        - ``Cz_FT_i``: Imag part of ``Cz_FT`` with dims ``("ky", "kx", "z", "grains")``
          (no ``Cz_FT_*`` or ``z`` without output heights)
        - ``unconverged``: 1 where the vertical solve of a mode did not converge,
          with dims ``("ky", "kx", "grains")`` (omitted if not known)

        **Coordinates**:

        - ``grains``: ``range(self.params.grains.bins)``
        - ``kx``: the first Nx // 2 + 1 wavenumbers of ``grid_freq(Nx)`` (the rfft half plane)
        - ``ky``: the wavenumbers of ``grid_freq(Ny)``
        - ``z``: ``self.params.output.altitudes``

        **Global attributes** include the full solver section (``solver``, as JSON,
        read back with ``solver_from_dict``) and the domain configuration, grain parameters
        (``diameter``, ``density``, ``proportion``), source parameters (location,
        plume, MER, duration), emission profile, physical constants, meteorology,
        model scaling, and output schedule. The current package ``version`` is also
        recorded.

        **Compression and encoding**:
        If ``compress=True``, all data variables are written with
        ``zlib=True`` and ``complevel=complevel``. If ``compress=False``,
        the dataset is written without compression.

        **File format and engine**:
        The file is written with ``format="NETCDF4"`` using the
        ``engine="h5netcdf"`` backend.

        Examples
        --------
        >>> result.to_netcdf("outputs/ashdisperse_run.nc")
        >>> result.to_netcdf("outputs/run_compressed.nc", compress=True, complevel=9)
        >>> result.to_netcdf("outputs/run_uncompressed.nc", compress=False)
        """
        Nx = self.params.solver.Nx
        Nz = self.params.output.Nz
        da = xa.Dataset(
            data_vars=dict(
                C0_FT_r=(["ky", "kx", "grains"], np.real(self.C0_FT)),
                C0_FT_i=(["ky", "kx", "grains"], np.imag(self.C0_FT)),
                **({} if Nz == 0 else dict(
                    Cz_FT_r=(["ky", "kx", "z", "grains"], np.real(self.Cz_FT)),
                    Cz_FT_i=(["ky", "kx", "z", "grains"], np.imag(self.Cz_FT)),
                )),
                **({} if self.unconverged is None else dict(
                    unconverged=(["ky", "kx", "grains"], self.unconverged.astype(np.int8)),
                )),
            ),
            coords=dict(
                grains=np.arange(self.params.grains.bins),
                kx=grid_freq(Nx)[1][:Nx // 2 + 1],
                ky=grid_freq(self.params.solver.Ny)[1],
                **({} if Nz == 0 else dict(z=self.params.output.altitudes)),
            ),
            attrs=dict(
                description="AshDisperse results",
                version=__version__,
                source_normalisation=SOURCE_NORMALISATION,
                **({} if self.resolved_load is None else dict(resolved_load=float(self.resolved_load))),
                grid_north=float(self.grid_north),
                solver=json.dumps(_solver_dict(self.params.solver)),
                domX=self.params.solver.domX,
                domY=self.params.solver.domY,
                minN_log2=self.params.solver.minN_log2,
                maxN_log2=self.params.solver.maxN_log2,
                Nx_log2=self.params.solver.Nx_log2,
                Ny_log2=self.params.solver.Ny_log2,
                epsilon=self.params.solver.epsilon,
                meps=self.params.solver.meps,
                bins=self.params.grains.bins,
                diameter=list(self.params.grains.diameter),
                density=list(self.params.grains.density),
                proportion=list(self.params.grains.proportion),
                **({} if self.params.grains.settling_speed.size == 0 else dict(
                    settling_speed=list(self.params.grains.settling_speed))),
                name=self.params.source.name,
                latitude=self.params.source.latitude,
                longitude=self.params.source.longitude,
                utmcode=self.params.source.utmcode,
                radius=self.params.source.radius,
                PlumeHeight=self.params.source.PlumeHeight,
                MER=self.params.source.MER,
                duration=self.params.source.duration,
                emission_lower=list(self.params.emission.lower),
                emission_upper=list(self.params.emission.upper),
                emission_profile=list(self.params.emission.profile),
                Suzuki_k=list(self.params.emission.Suzuki_k),
                Kappa_h=self.params.physical.Kappa_h,
                **(dict(Kappa_v=self.params.physical.Kappa_v)
                   if self.params.physical.Kappa_v_z.size == 0 else dict(
                    Kappa_v=list(self.params.physical.Kappa_v_values),
                    Kappa_v_z=list(self.params.physical.Kappa_v_z),
                )),
                **({} if self.params.physical.Kappa_v_model == "none" else dict(
                    Kappa_v_model=str(self.params.physical.Kappa_v_model),
                    **({} if self.params.physical.Kappa_v_model_z.size == 0 else dict(
                        Kappa_v_model_z=list(self.params.physical.Kappa_v_model_z),
                        Kappa_v_model_values=list(self.params.physical.Kappa_v_model_values),
                    )),
                    blh=self.params.physical.blh,
                    u_star=self.params.physical.u_star,
                    heat_flux=self.params.physical.heat_flux,
                    mixing_length=self.params.physical.mixing_length,
                )),
                g=self.params.physical.g,
                mu=self.params.physical.mu,
                U_scale=self.params.met.U_scale,
                Ws_scale=list(self.params.met.Ws_scale),
                SettlingScale=list(self.params.model.SettlingScale),
                Velocity_ratio=list(self.params.model.Velocity_ratio),
                xScale=list(self.params.model.xScale),
                yScale=list(self.params.model.yScale),
                Lx=list(self.params.model.Lx),
                Ly=list(self.params.model.Ly),
                cScale=list(self.params.model.cScale),
                QScale=list(self.params.model.QScale),
                Peclet_number=self.params.model.Peclet_number,
                Diffusion_ratio=self.params.model.Diffusion_ratio,
                sigma_hat=list(self.params.model.sigma_hat),
                sigma_hat_scale=list(self.params.model.sigma_hat_scale),
                **({} if self.params.model.emission_cut.size == 0 else dict(
                    emission_cut=list(self.params.model.emission_cut))),
                **({} if self.params.model.emission_gaps.size == 0 else dict(
                    emission_gaps=list(self.params.model.emission_gaps.ravel()))),
                **({} if Nz == 0 else dict(
                    start=self.params.output.start,
                    stop=self.params.output.stop,
                    step=self.params.output.step,
                    altitudes=self.params.output.altitudes,
                )),
                Nz=Nz,
            ),
        )

        if compress:
            comp = dict(zlib=True, complevel=complevel)
            #comp = {"compression": "gzip", "compression_opts": complevel}
            encoding = {var: comp for var in da.data_vars}
        else:
            encoding = {}

        da.to_netcdf(
            path=filename,
            mode="w",
            format="NETCDF4",
            engine="h5netcdf",
            encoding=encoding,
        )

        return
